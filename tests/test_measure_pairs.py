import sqlite3
from contextlib import closing

import pandas as pd
import pytest

from oribi import ProfileOptions, inspect


def _declaration(kind, numerator, denominator, first_unit, second_unit, **overrides):
    return {
        "kind": kind,
        "numerator": numerator,
        "denominator": denominator,
        "numerator_unit": first_unit,
        "denominator_unit": second_unit,
        "comparable": True,
        "partition_by": "area_id",
        **overrides,
    }


def _ratios(context):
    return [
        metric for metric in context.metrics
        if any(evidence.code == "declared_count_pair" for evidence in metric.evidence)
    ]


def test_relationship_reports_direction_and_evidence_in_all_exports():
    frame = pd.DataFrame({
        "area_id": [1, 2, 3],
        "occupied": [2, 3, 0],
        "capacity": [4, 5, 0],
    })
    frame.attrs["oribi_measure_pairs"] = [
        _declaration("part_to_whole", "occupied", "capacity", "rooms", "rooms"),
    ]
    context = inspect(frame)
    relation, = [item for item in context.relationships if item.kind == "part_to_whole"]
    assert (relation.source_column, relation.target_column) == ("occupied", "capacity")
    assert relation.paired_row_count == 3
    assert relation.evidence[0].details["grain"] == ("area_id",)
    assert relation.evidence[0].details["numerator_unit"] == "rooms"
    exported, = [item for item in context.to_dict()["relationships"] if item["kind"] == "part_to_whole"]
    assert exported["evidence"][0]["details"]["paired_row_count"] == 3
    assert "part_to_whole" in context.to_markdown()
    assert "declared part-to-whole" in context.to_context(max_chars=20_000)
    assert "its count is within the whole on every row" in context.to_context(max_chars=20_000)
    assert _ratios(context) == []


@pytest.mark.parametrize("case", ["undeclared", "exceeds", "equal", "different_units", "conflict"])
def test_relationship_abstains_on_unsupported_part_whole(case):
    frame = pd.DataFrame({
        "area_id": [1, 2, 3],
        "room_count": [2, 3, 4],
        "total_room_count": [4, 6, 8],
    })
    declaration = _declaration("part_to_whole", "room_count", "total_room_count", "rooms", "rooms")
    frame.attrs["oribi_measure_pairs"] = [declaration]
    if case == "undeclared":
        frame.attrs.clear()
    elif case == "exceeds":
        frame.loc[1, "room_count"] = 7
    elif case == "equal":
        frame["room_count"] = frame["total_room_count"]
    elif case == "different_units":
        declaration["denominator_unit"] = "beds"
    else:
        frame.attrs["oribi_measure_pairs"].append({
            **declaration, "numerator_unit": "beds", "denominator_unit": "beds",
        })
    assert all(relation.kind != "part_to_whole" for relation in inspect(frame).relationships)


@pytest.mark.parametrize(
    ("numerator", "denominator", "unit", "base_unit", "first", "second", "expected"),
    [
        ("total_rooms", "households", "rooms", "household", [2., 30., 0.], [1., 10., 0.], 32 / 11),
        ("defect_quantity", "inspection_quantity", "defects", "item", [2, 5, 0], [4, 20, 0], 7 / 24),
    ],
)
def test_ratio_uses_totals_and_executes_in_sqlite(numerator, denominator, unit, base_unit, first, second, expected):
    frame = pd.DataFrame({"area_id": [1, 2, 3], numerator: first, denominator: second})
    frame.attrs["oribi_measure_pairs"] = [
        _declaration("count_ratio", numerator, denominator, unit, base_unit),
    ]
    context = inspect(frame)
    metric, = _ratios(context)
    assert metric.columns == (numerator, denominator)
    assert metric.label == f"{unit} per {base_unit}"
    assert "area_id" in metric.rationale
    assert "returns NULL" in metric.caveats[0]
    assert metric.evidence[0].details["grain"] == ("area_id",)
    assert any(relation.kind == "count_ratio" for relation in context.relationships)
    with closing(sqlite3.connect(":memory:")) as db:
        frame.to_sql("dataset", db, index=False)
        assert db.execute(f"SELECT {metric.sql} FROM dataset").fetchone()[0] == pytest.approx(expected)
        assert db.execute(f'SELECT {metric.sql} FROM dataset WHERE "{denominator}" = 0').fetchone()[0] is None
    assert expected != pytest.approx((first[0] / second[0] + first[1] / second[1]) / 2)


def test_ratio_accepts_composite_grain_and_quotes_source_column_names():
    numerator = 'rooms "used"'
    denominator = "household count"
    frame = pd.DataFrame({
        "area": ["A", "A", "B", "B"],
        "period": ["day", "night", "day", "night"],
        numerator: [2., 3., 4., 5.],
        denominator: [1., 2., 3., 4.],
    })
    frame.attrs["oribi_measure_pairs"] = [
        _declaration("count_ratio", numerator, denominator, "rooms", "household",
                     partition_by=["area", "period"]),
    ]
    metric, = _ratios(inspect(frame))
    assert metric.evidence[0].details["grain"] == ("area", "period")
    with closing(sqlite3.connect(":memory:")) as db:
        frame.to_sql("dataset", db, index=False)
        assert db.execute(f"SELECT {metric.sql} FROM dataset").fetchone()[0] == pytest.approx(14 / 10)


@pytest.mark.parametrize("reverse", [False, True])
def test_ratio_abstains_on_conflicting_declarations_at_small_budget(reverse):
    frame = pd.DataFrame({
        "area_id": [1, 2, 3],
        "total_rooms": [2., 30., 0.],
        "households": [1., 10., 0.],
    })
    spec = _declaration("count_ratio", "total_rooms", "households", "rooms", "household")
    options = ProfileOptions(max_relationship_columns=2)
    frame.attrs["oribi_measure_pairs"] = [spec]
    assert len(_ratios(inspect(frame, options=options))) == 1

    declarations = [spec, {**spec, "numerator_unit": "beds"}]
    frame.attrs["oribi_measure_pairs"] = declarations[::-1] if reverse else declarations
    context = inspect(frame, options=options)
    assert _ratios(context) == []
    assert all(relation.kind != "count_ratio" for relation in context.relationships)


@pytest.mark.parametrize("reason", [
    "partly_missing", "all_zero", "positive_count_over_zero", "duplicate_key", "null_key",
    "unknown_key", "missing_unit", "incomparable", "fractional", "negative", "infinite",
    "missing_input", "non_additive", "overflow", "row_limit", "relationship_limit", "column_limit",
    "single_row",
])
def test_ratio_abstains_when_rollup_is_unsupported(reason):
    frame = pd.DataFrame({"area_id": [1., 2., 3.], "total_rooms": [2., 30., 6.], "households": [1., 10., 2.]})
    spec = _declaration("count_ratio", "total_rooms", "households", "rooms", "household")
    options = ProfileOptions()
    if reason == "partly_missing":
        frame.loc[0, "households"] = None
    elif reason == "all_zero":
        frame[["total_rooms", "households"]] = 0.
    elif reason == "positive_count_over_zero":
        frame.loc[0, "households"] = 0.
    elif reason == "duplicate_key":
        frame.loc[0, "area_id"] = 2.
    elif reason == "null_key":
        frame.loc[0, "area_id"] = None
    elif reason == "unknown_key":
        spec["partition_by"] = "missing"
    elif reason == "missing_unit":
        spec["numerator_unit"] = ""
    elif reason == "incomparable":
        spec["comparable"] = False
    elif reason == "fractional":
        frame.loc[0, "total_rooms"] = 2.5
    elif reason == "negative":
        frame.loc[0, "total_rooms"] = -2.
    elif reason == "infinite":
        frame.loc[0, "total_rooms"] = float("inf")
    elif reason == "missing_input":
        frame = frame.drop(columns="households")
    elif reason == "non_additive":
        frame = frame.rename(columns={"total_rooms": "rooms_per_floor"})
        spec["numerator"] = "rooms_per_floor"
    elif reason == "overflow":
        frame["total_rooms"] = [float(2**62), float(2**62), 6.]
    elif reason == "row_limit":
        options = ProfileOptions(max_exact_rows=2)
    elif reason == "relationship_limit":
        options = ProfileOptions(max_relationships=0)
    elif reason == "column_limit":
        options = ProfileOptions(max_relationship_columns=1)
    else:
        frame = frame.iloc[:1]
    frame.attrs["oribi_measure_pairs"] = [spec]
    context = inspect(frame, options=options)
    assert _ratios(context) == []
    assert all(relation.kind != "count_ratio" for relation in context.relationships)


@pytest.mark.parametrize(
    ("kind", "numerator", "denominator", "first_unit", "second_unit", "first_vals", "second_vals"),
    [
        pytest.param(
            "count_ratio", "total_rooms", "household_count", "rooms", "household",
            [2, 30, 6], [1, 10, 2], id="count-ratio",
        ),
        pytest.param(
            "part_to_whole", "occupied", "capacity", "rooms", "rooms",
            [2, 3, 0], [4, 5, 0], id="part-to-whole",
        ),
    ],
)
@pytest.mark.parametrize(
    "unhashable_values",
    [
        pytest.param([{"a": 1}, {"b": 2}, {"c": 3}], id="dicts"),
        pytest.param([[1], [2], [3]], id="lists"),
    ],
)
@pytest.mark.parametrize(
    "partition_by",
    [
        pytest.param("meta", id="single"),
        pytest.param(["area_id", "meta"], id="composite"),
    ],
)
def test_measure_pairs_reject_inexact_unhashable_partitions(
    kind, numerator, denominator, first_unit, second_unit, first_vals, second_vals,
    unhashable_values, partition_by,
):
    frame = pd.DataFrame({
        "area_id": [1, 2, 3],
        "meta": pd.Series(unhashable_values, dtype=object),
        numerator: first_vals,
        denominator: second_vals,
    })
    frame.attrs["oribi_measure_pairs"] = [
        _declaration(kind, numerator, denominator, first_unit, second_unit, partition_by=partition_by),
    ]
    context = inspect(frame)

    assert _ratios(context) == []
    assert all(relation.kind != kind for relation in context.relationships)
    assert context.get_column("meta").statistics.distinct_count == 3

    control_frame = frame.copy()
    control_frame.attrs["oribi_measure_pairs"] = [
        _declaration(kind, numerator, denominator, first_unit, second_unit, partition_by="area_id"),
    ]
    control = inspect(control_frame)
    assert any(relation.kind == kind for relation in control.relationships)
    assert len(_ratios(control)) == (1 if kind == "count_ratio" else 0)


@pytest.mark.parametrize(
    "sparse_values",
    [
        pytest.param(pd.arrays.SparseArray([1.0, 2.0, 3.0]), id="float-nan-fill"),
        pytest.param(pd.arrays.SparseArray([0.0, 1.0, 2.0], fill_value=0.0), id="float-zero-fill"),
        pytest.param(pd.arrays.SparseArray([1, 2, 3]), id="int-default-fill"),
        pytest.param(
            pd.arrays.SparseArray(["a", "b", "c"], dtype=pd.SparseDtype(object)),
            id="object-strings",
        ),
    ],
)
@pytest.mark.parametrize(
    ("kind", "numerator", "denominator", "first_unit", "second_unit", "first_vals", "second_vals"),
    [
        pytest.param(
            "count_ratio", "total_rooms", "household_count", "rooms", "household",
            [2, 30, 6], [1, 10, 2], id="count-ratio",
        ),
        pytest.param(
            "part_to_whole", "occupied", "capacity", "rooms", "rooms",
            [2, 3, 0], [4, 5, 0], id="part-to-whole",
        ),
    ],
)
def test_measure_pairs_accept_unique_sparse_single_column_partitions(
    sparse_values, kind, numerator, denominator, first_unit, second_unit, first_vals, second_vals,
):
    declaration = _declaration(
        kind, numerator, denominator, first_unit, second_unit, partition_by="area_id",
    )
    sparse_frame = pd.DataFrame({
        "area_id": pd.Series(sparse_values),
        numerator: first_vals,
        denominator: second_vals,
    })
    sparse_frame.attrs["oribi_measure_pairs"] = [declaration]
    expected_frame = sparse_frame.copy(deep=True)

    dense_frame = pd.DataFrame({
        "area_id": pd.Series(sparse_values.to_dense(), dtype=sparse_values.dtype.subtype),
        numerator: first_vals,
        denominator: second_vals,
    })
    dense_frame.attrs["oribi_measure_pairs"] = [declaration]

    sparse_ctx = inspect(sparse_frame)
    dense_ctx = inspect(dense_frame)

    assert sparse_ctx.get_column("area_id").dtype == str(sparse_values.dtype)
    sparse_relation, = [r for r in sparse_ctx.relationships if r.kind == kind]
    dense_relation, = [r for r in dense_ctx.relationships if r.kind == kind]
    assert sparse_relation == dense_relation
    assert sparse_relation.evidence[0].details["grain"] == ("area_id",)

    if kind == "count_ratio":
        assert _ratios(sparse_ctx) == _ratios(dense_ctx)
        metric, = _ratios(sparse_ctx)
        with closing(sqlite3.connect(":memory:")) as db:
            sparse_frame[[numerator, denominator]].to_sql("dataset", db, index=False)
            assert db.execute(f"SELECT {metric.sql} FROM dataset").fetchone()[0] == pytest.approx(38 / 13)
    else:
        assert _ratios(sparse_ctx) == []

    pd.testing.assert_frame_equal(sparse_frame, expected_frame)


def test_single_column_sparse_partition_does_not_call_dataframe_duplicated(monkeypatch):
    duplicated = pd.DataFrame.duplicated

    def reject_single_sparse(df, *args, **kwargs):
        if df.shape[1] == 1 and isinstance(df.dtypes.iloc[0], pd.SparseDtype):
            raise AttributeError("single-column SparseDtype duplicated is unsupported")
        return duplicated(df, *args, **kwargs)

    monkeypatch.setattr(pd.DataFrame, "duplicated", reject_single_sparse)

    spec = _declaration("count_ratio", "total_rooms", "household_count", "rooms", "household")
    frame = pd.DataFrame({
        "area_id": pd.Series(pd.arrays.SparseArray([1.0, 2.0, 3.0])),
        "total_rooms": [2, 30, 6],
        "household_count": [1, 10, 2],
    })
    frame.attrs["oribi_measure_pairs"] = [spec]
    context = inspect(frame)
    assert any(relation.kind == "count_ratio" for relation in context.relationships)
    metric, = _ratios(context)
    assert metric.evidence[0].details["grain"] == ("area_id",)

    duplicate_frame = pd.DataFrame({
        "area_id": pd.Series(pd.arrays.SparseArray([1.0, 1.0, 3.0])),
        "total_rooms": [2, 30, 6],
        "household_count": [1, 10, 2],
    })
    duplicate_frame.attrs["oribi_measure_pairs"] = [spec]
    duplicate_context = inspect(duplicate_frame)
    assert _ratios(duplicate_context) == []
    assert all(relation.kind != "count_ratio" for relation in duplicate_context.relationships)


@pytest.mark.parametrize(
    "sparse_values",
    [
        pytest.param(pd.arrays.SparseArray([1.0, 1.0, 3.0]), id="duplicate-float"),
        pytest.param(pd.arrays.SparseArray([0.0, 0.0, 1.0], fill_value=0.0), id="duplicate-fill-value"),
        pytest.param(pd.arrays.SparseArray([1.0, None, 3.0]), id="missing-float"),
        pytest.param(
            pd.arrays.SparseArray(["a", "a", "b"], dtype=pd.SparseDtype(object)),
            id="duplicate-object",
        ),
    ],
)
def test_measure_pairs_reject_incomplete_or_duplicate_sparse_partitions(sparse_values):
    frame = pd.DataFrame({
        "area_id": pd.Series(sparse_values),
        "total_rooms": [2, 30, 6],
        "household_count": [1, 10, 2],
    })
    frame.attrs["oribi_measure_pairs"] = [
        _declaration("count_ratio", "total_rooms", "household_count", "rooms", "household"),
    ]
    context = inspect(frame)
    assert _ratios(context) == []
    assert all(relation.kind != "count_ratio" for relation in context.relationships)


def test_measure_pairs_handle_composite_sparse_partitions():
    index = ["r1", "r2", "r3", "r4"]
    sparse_area = pd.Series(
        pd.arrays.SparseArray([0.0, 0.0, 1.0, 1.0], fill_value=0.0), index=index,
    )
    spec = _declaration(
        "count_ratio", "total_rooms", "household_count", "rooms", "household",
        partition_by=["area_id", "period"],
    )
    sparse_frame = pd.DataFrame(
        {
            "area_id": sparse_area,
            "period": ["day", "night", "day", "night"],
            "total_rooms": [2, 3, 4, 5],
            "household_count": [1, 2, 3, 4],
        },
        index=index,
    )
    sparse_frame.attrs["oribi_measure_pairs"] = [spec]
    expected_frame = sparse_frame.copy(deep=True)

    dense_frame = pd.DataFrame(
        {
            "area_id": pd.Series([0.0, 0.0, 1.0, 1.0], index=index),
            "period": ["day", "night", "day", "night"],
            "total_rooms": [2, 3, 4, 5],
            "household_count": [1, 2, 3, 4],
        },
        index=index,
    )
    dense_frame.attrs["oribi_measure_pairs"] = [spec]

    sparse_ctx = inspect(sparse_frame)
    dense_ctx = inspect(dense_frame)
    assert _ratios(sparse_ctx) == _ratios(dense_ctx)
    assert len(_ratios(sparse_ctx)) == 1
    assert _ratios(sparse_ctx)[0].evidence[0].details["grain"] == ("area_id", "period")
    pd.testing.assert_frame_equal(sparse_frame, expected_frame)

    for invalid_period in (["day", "day", "day", "night"], ["day", "night", "day", None]):
        invalid_frame = sparse_frame.assign(period=invalid_period)
        invalid_frame.attrs["oribi_measure_pairs"] = [spec]
        invalid_ctx = inspect(invalid_frame)
        assert _ratios(invalid_ctx) == []
        assert all(relation.kind != "count_ratio" for relation in invalid_ctx.relationships)


@pytest.mark.parametrize("partition_by", [["area_id", "region"], ["region", "area_id"]])
@pytest.mark.parametrize(("area_ids", "is_unique"), [([0, 1, 0, 1], True), ([0, 1, 0, 0], False)])
def test_mixed_sparse_partition_ignores_non_unique_input_index(partition_by, area_ids, is_unique):
    frame = pd.DataFrame(
        {
            "area_id": pd.arrays.SparseArray(area_ids, fill_value=0),
            "region": ["east", "east", "west", "west"],
            "total_rooms": [2, 3, 4, 5],
            "household_count": [1, 2, 3, 4],
        },
        index=[9, 3, 9, 2],
    )
    frame.attrs["oribi_measure_pairs"] = [
        _declaration(
            "count_ratio", "total_rooms", "household_count", "rooms", "household",
            partition_by=partition_by,
        ),
    ]
    assert len(_ratios(inspect(frame))) == int(is_unique)
