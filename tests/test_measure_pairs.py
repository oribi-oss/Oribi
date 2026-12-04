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
