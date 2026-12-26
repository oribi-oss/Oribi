import pandas as pd
import pytest

from oribi import ProfileOptions, inspect


def _districts():
    return pd.DataFrame({
        "district": ["A", "B", "C"],
        "household_count": [10, 100, 1000],
        "mean_income": [10.5, 20.5, 100.5],
        "revenue": [250., 400., 750.],
    })


def _declare_mean(frame, **changes):
    frame.attrs["oribi_summary_statistics"] = {
        "mean_income": {
            "statistic": "mean", "comparable": True,
            "partition_by": "district", "count": "household_count", **changes,
        }
    }


def _operations(context, name):
    return {rec.operation: rec for rec in context.get_column(name).recommendations}


def test_neighboring_count_does_not_establish_a_pooled_mean():
    context = inspect(_districts())
    ops = _operations(context, "mean_income")
    assert ops["SUM"].disposition == "not_applicable"
    assert ops["MEAN"].disposition == "caution"
    assert "each group equally" in ops["MEAN"].rationale
    assert "WEIGHTED MEAN" not in ops
    assert all("mean_income" not in metric.columns for metric in context.metrics)
    assert _operations(context, "revenue")["SUM"].disposition == "recommended"
    assert any(metric.name == "total_revenue" for metric in context.metrics)


def test_numeric_signal_mean_is_evidence_even_with_whole_valued_readings():
    context = inspect(pd.DataFrame({"sensor_signal_mean": [2., 4., 8.]}))
    ops = _operations(context, "sensor_signal_mean")
    assert ops["SUM"].disposition == "not_applicable"
    assert ops["MEAN"].disposition == "caution"
    assert "WEIGHTED MEAN" not in ops


def test_declared_disjoint_groups_and_counts_support_a_pooled_mean():
    households = pd.DataFrame({
        "district": ["A"] * 10 + ["B"] * 100 + ["C"] * 1000 + ["B"],
        "income": [10., 11.] * 5 + [20., 21.] * 50 + [100., 101.] * 500 + [None],
    })
    frame = households.groupby("district", as_index=False).agg(
        mean_income=("income", "mean"), household_count=("income", "count"),
        resident_count=("income", "size"),
    )
    _declare_mean(frame)
    context = inspect(frame)
    ops = _operations(context, "mean_income")
    pooled = ops["WEIGHTED MEAN"]
    assert pooled.disposition == "recommended"
    evidence = next(e for e in pooled.evidence if e.code == "pooled_mean_inputs")
    counts = frame[evidence.details["count_column"]]
    assert evidence.details["partition_by"] == "district"
    assert evidence.details["group_count"] == 3
    income = frame["mean_income"]
    assert income.mean() == pytest.approx(43.8333333)
    assert (income * counts).sum() / counts.sum() == pytest.approx(households.income.mean())
    assert households.income.mean() == pytest.approx(92.48198198)
    assert ops["SUM"].disposition == "not_applicable"
    for report in (context.to_markdown(), context.to_context(max_chars=20000)):
        assert "WEIGHTED MEAN" in report and pooled.rationale in report
        assert "each group equally" in report
    # The district population includes a household with missing income.
    # It cannot replace the missing denominator for the income means.
    assert frame.resident_count.sum() == counts.sum() + 1
    missing_counts = inspect(frame.drop(columns="household_count"))
    assert "WEIGHTED MEAN" not in _operations(missing_counts, "mean_income")


@pytest.mark.parametrize("partition", [["district", "age_band"], ("district", "age_band")])
def test_composite_partition_supports_pooling(partition):
    households = pd.DataFrame({
        "district": ["A", "A", "A", "B", "B", "B", "B"],
        "age_band": ["young", "older", "older", "young", "young", "young", "older"],
        "income": [10.0, 20.0, 30.0, 40.0, 60.0, 80.0, 100.0],
    })
    groups = households.groupby(["district", "age_band"], as_index=False).agg(
        mean_income=("income", "mean"), household_count=("income", "count"),
    )
    _declare_mean(groups, partition_by=partition)
    result = inspect(groups)
    ops = _operations(result, "mean_income")
    pooled = ops["WEIGHTED MEAN"]
    assert pooled.disposition == "recommended"
    assert ops["SUM"].disposition == "not_applicable"
    assert all("mean_income" not in metric.columns for metric in result.metrics)
    evidence = next(e for e in pooled.evidence if e.code == "pooled_mean_inputs")
    assert evidence.details["partition_by"] == ("district", "age_band")
    assert evidence.details["group_count"] == 4
    counts = groups[evidence.details["count_column"]]
    assert (groups.mean_income * counts).sum() / counts.sum() == pytest.approx(households.income.mean())
    assert groups.mean_income.mean() != pytest.approx(households.income.mean())
    for report in (result.to_markdown(), result.to_context(max_chars=20_000)):
        assert pooled.rationale in report
    _declare_mean(groups, partition_by="district")
    assert "WEIGHTED MEAN" not in _operations(inspect(groups), "mean_income")


@pytest.mark.parametrize("partition", [
    [], ["district", "district"], ["district", "missing"], ["district", "household_count"],
    ["district", "mean_income"], ["district", ["age_band"]],
])
def test_malformed_composite_partitions_do_not_enable_pooling(partition):
    frame = _districts().assign(age_band=["young", "older", "young"])
    _declare_mean(frame, partition_by=partition)
    assert "WEIGHTED MEAN" not in _operations(inspect(frame), "mean_income")


@pytest.mark.parametrize(("changes", "options", "can_pool"), [
    ({}, ProfileOptions(), True),
    ({"age_band": ["young", "young", "older"]}, ProfileOptions(), False),
    ({"age_band": ["young", "older", None]}, ProfileOptions(), False),
    ({}, ProfileOptions(max_exact_rows=2), False),
    ({}, ProfileOptions(max_key_columns=2), False),
])
def test_composite_partitions_must_be_complete_unique_and_within_limits(changes, options, can_pool):
    frame = _districts().assign(district=["A", "A", "B"], age_band=["young", "older", "young"], wave=1)
    frame = frame.assign(**changes)
    _declare_mean(frame, partition_by=["district", "age_band", "wave"])
    assert ("WEIGHTED MEAN" in _operations(inspect(frame, options=options), "mean_income")) == can_pool


@pytest.mark.parametrize("changes", [
    {"count": "visitor_count"}, {"count": "mean_income"}, {"count": "district"},
    {"partition_by": None}, {"partition_by": "household_count"}, {"comparable": False},
])
def test_incomplete_or_incompatible_declarations_do_not_enable_pooling(changes):
    frame = _districts()
    _declare_mean(frame, **changes)
    assert "WEIGHTED MEAN" not in _operations(inspect(frame), "mean_income")


@pytest.mark.parametrize("partition", ["district", ["district", "age_band"]])
@pytest.mark.parametrize("declaration", ["cumulative", "snapshot", "non_additive", "unknown"])
def test_pooled_means_respect_source_restrictions_on_contributing_counts(partition, declaration):
    frame = _districts().assign(age_band=["young", "older", "young"])
    _declare_mean(frame, partition_by=partition)
    frame.attrs["oribi_measure_additivity"] = {
        "mean_income": "non_additive", "revenue": declaration, "household_count": [declaration],
    }
    assert "WEIGHTED MEAN" in _operations(inspect(frame), "mean_income")

    frame.attrs["oribi_measure_additivity"]["household_count"] = declaration
    result = inspect(frame)
    operations = _operations(result, "mean_income")
    assert "WEIGHTED MEAN" not in operations
    assert operations["SUM"].disposition == "not_applicable"
    assert "additivity restriction" in operations["MEAN"].rationale
    assert "additivity restriction" in result.to_context(max_chars=20_000)


def test_pooled_means_reject_identifier_columns_as_weights():
    frame = pd.DataFrame({
        "region": ["n", "s", "e"],
        "avg_revenue": [4.0, 10.0, 20.0],
        "user_id": [101, 205, 410],
    })
    frame.attrs["oribi_summary_statistics"] = {
        "avg_revenue": {
            "statistic": "mean",
            "count": "user_id",
            "partition_by": "region",
            "comparable": True,
        },
    }
    result = inspect(frame)
    assert result.get_column("user_id").semantic.role == "identifier"
    operations = _operations(result, "avg_revenue")
    assert "WEIGHTED MEAN" not in operations
    assert operations["SUM"].disposition == "not_applicable"
    assert operations["MEAN"].disposition == "caution"
    assert "identifier" in operations["MEAN"].rationale
    assert "identifier" in result.to_context(max_chars=20_000)


@pytest.mark.parametrize("count_col", ["household_count", "n_obs", "col_x"])
def test_pooled_means_preserve_genuine_and_opaque_positive_whole_counts(count_col):
    frame = pd.DataFrame({
        "region": ["n", "s", "e"],
        "avg_revenue": [4.0, 10.0, 20.0],
        count_col: [10, 25, 40],
    })
    frame.attrs["oribi_summary_statistics"] = {
        "avg_revenue": {
            "statistic": "mean",
            "count": count_col,
            "partition_by": "region",
            "comparable": True,
        },
    }
    result = inspect(frame)
    assert result.get_column(count_col).semantic.role != "identifier"
    operations = _operations(result, "avg_revenue")
    assert operations["WEIGHTED MEAN"].disposition == "recommended"


def test_distinct_labels_can_still_cover_overlapping_populations():
    # The second household belongs to both groups.
    income = pd.Series([0., 30., 60., 90.])
    groups = [income.iloc[:2], income.iloc[1:]]
    frame = pd.DataFrame({
        "district": ["A", "B"], "household_count": [len(g) for g in groups],
        "mean_income": [g.mean() for g in groups],
    })
    _declare_mean(frame, partition_by=None)
    assert (frame.mean_income * frame.household_count).sum() / frame.household_count.sum() == 42
    assert income.mean() == 45
    assert "WEIGHTED MEAN" not in _operations(inspect(frame), "mean_income")


@pytest.mark.parametrize("metadata", [
    ["mean_income"], {"mean_income": "mean"}, {"mean_income": {"statistic": ["mean"]}},
])
def test_unrecognized_metadata_leaves_name_based_guidance(metadata):
    frame = _districts()
    frame.attrs["oribi_summary_statistics"] = metadata
    ops = _operations(inspect(frame), "mean_income")
    assert ops["SUM"].disposition == "not_applicable"
    assert "WEIGHTED MEAN" not in ops


@pytest.mark.parametrize(("column", "values"), [
    ("district", ["A", "A", "C"]), ("district", ["A", None, "C"]),
    ("household_count", [10, None, 1000]), ("household_count", [10, -1, 1000]),
    ("household_count", [10, 0, 1000]), ("household_count", [10, 2.5, 1000]),
    ("household_count", [10, float("inf"), 1000]), ("household_count", [True, False, True]),
    ("mean_income", [10.5, None, 100.5]), ("mean_income", [10.5, float("inf"), 100.5]),
])
def test_observed_groups_and_counts_must_support_the_declaration(column, values):
    frame = _districts()
    frame[column] = values
    _declare_mean(frame)
    assert "WEIGHTED MEAN" not in _operations(inspect(frame), "mean_income")


@pytest.mark.parametrize(("name", "statistic"), [
    ("housing_median_age", "median"), ("median_house_value", "median"),
    ("latency_p95", "percentile"), ("95th_percentile_latency", "percentile"),
])
def test_quantiles_describe_groups_and_do_not_pool_even_with_counts(name, statistic):
    # Each group consists of identical observations. The largest group
    # determines both quantiles in the underlying population.
    frame = _districts().rename(columns={"mean_income": name})
    frame[name] = [10, 20, 100]
    context = inspect(frame)
    column = context.get_column(name)
    assert column.semantic.role == "measure"
    evidence = next(e for e in column.semantic.evidence if e.code == "summary_statistic")
    assert evidence.details["statistic"] == statistic
    assert evidence.details["declared"] is False
    ops = _operations(context, name)
    assert ops["SUM"].disposition == "not_applicable"
    assert all(rec.disposition != "recommended" for rec in ops.values())
    q = .5 if statistic == "median" else .95
    assert frame[name].quantile(q) == pytest.approx(20 if statistic == "median" else 92)
    assert frame[name].repeat(frame["household_count"]).quantile(q) == 100
    for report in (context.to_markdown(), context.to_context(max_chars=20000)):
        assert "underlying observations or their distributions" in report
    frame.attrs["oribi_summary_statistics"] = {
        name: {"statistic": statistic, "comparable": True,
               "partition_by": "district", "count": "household_count"}
    }
    assert all(r.disposition != "recommended" for r in _operations(inspect(frame), name).values())


@pytest.mark.parametrize(("statistic", "operation"), [("min", "MIN"), ("max", "MAX")])
def test_only_the_matching_extremum_pools_for_comparable_groups(statistic, operation):
    source = pd.Series([12, 15, 11])
    frame = pd.DataFrame({"reading": [group.agg(statistic) for group in (source[:2], source[1:])]})
    by_name = inspect(frame.rename(columns={"reading": f"income_{statistic}"}))
    assert _operations(by_name, f"income_{statistic}")["SUM"].disposition == "not_applicable"
    spec = {"statistic": statistic}
    frame.attrs["oribi_summary_statistics"] = {"reading": spec}
    ops = _operations(inspect(frame), "reading")
    assert ops["SUM"].disposition == "not_applicable"
    assert all(r.disposition != "recommended" for r in ops.values())
    # Overlap does not affect the minimum of minima or the maximum of maxima.
    spec["comparable"] = True
    ops = _operations(inspect(frame), "reading")
    assert [op for op, r in ops.items() if r.disposition == "recommended"] == [operation]
    assert frame.reading.agg(operation.lower()) == source.agg(statistic)


def test_ordinal_labels_and_unrelated_words_are_not_summary_statistics():
    frame = pd.DataFrame({
        "amount_percentile": [10, 20, 35], "median_income_band": [1, 1, 2],
        "mean_income_id": [101, 102, 103], "meaningful_revenue": [10.5, 20.5, 30.5],
        "duration_min": [1.5, 2.5, 3.5], "revenue_by_mean_age": [2.5, 4.5, 7.5],
        "revenue_above_mean": [7.5, 9.5, 11.5],
    })
    context = inspect(frame)
    for col in context.columns:
        assert all(e.code != "summary_statistic" for e in col.semantic.evidence)
    for name in ("meaningful_revenue", "revenue_by_mean_age", "revenue_above_mean"):
        assert _operations(context, name)["SUM"].disposition == "recommended"


@pytest.mark.parametrize(
    "values",
    [
        pytest.param([{"a": 1}, {"b": 2}, {"c": 3}], id="dicts"),
        pytest.param([[1], [2], [3]], id="lists"),
    ],
)
@pytest.mark.parametrize(
    "partition_by",
    [
        pytest.param("meta", id="single"),
        pytest.param(["district", "meta"], id="composite"),
    ],
)
def test_unhashable_partitions_do_not_enable_pooling(values, partition_by):
    frame = _districts().assign(meta=pd.Series(values, dtype=object))
    _declare_mean(frame, partition_by=partition_by)
    assert "WEIGHTED MEAN" not in _operations(inspect(frame), "mean_income")

    _declare_mean(frame, partition_by="district")
    assert _operations(inspect(frame), "mean_income")["WEIGHTED MEAN"].disposition == "recommended"


def test_sparse_single_and_composite_partitions_match_dense_pooling():
    sparse_single = _districts().assign(
        district=pd.Series(pd.arrays.SparseArray([0.0, 1.0, 2.0], fill_value=0.0)),
    )
    _declare_mean(sparse_single)
    dense_single = _districts().assign(district=[0.0, 1.0, 2.0])
    _declare_mean(dense_single)
    assert _operations(inspect(sparse_single), "mean_income")["WEIGHTED MEAN"].disposition == "recommended"
    assert _operations(inspect(dense_single), "mean_income")["WEIGHTED MEAN"].disposition == "recommended"

    for invalid_district in (
        pd.Series(pd.arrays.SparseArray([0.0, 0.0, 2.0], fill_value=0.0)),
        pd.Series(pd.arrays.SparseArray([0.0, None, 2.0])),
    ):
        invalid_single = _districts().assign(district=invalid_district)
        _declare_mean(invalid_single)
        assert "WEIGHTED MEAN" not in _operations(inspect(invalid_single), "mean_income")

    index = ["r1", "r2", "r3", "r4"]
    sparse_comp = pd.DataFrame(
        {
            "district": pd.Series(
                pd.arrays.SparseArray([0.0, 0.0, 1.0, 1.0], fill_value=0.0), index=index,
            ),
            "age_band": ["young", "older", "young", "older"],
            "household_count": [10, 20, 30, 40],
            "mean_income": [10.0, 25.0, 60.0, 100.0],
        },
        index=index,
    )
    _declare_mean(sparse_comp, partition_by=["district", "age_band"])
    dense_comp = pd.DataFrame(
        {
            "district": [0.0, 0.0, 1.0, 1.0],
            "age_band": ["young", "older", "young", "older"],
            "household_count": [10, 20, 30, 40],
            "mean_income": [10.0, 25.0, 60.0, 100.0],
        },
        index=index,
    )
    _declare_mean(dense_comp, partition_by=["district", "age_band"])
    assert _operations(inspect(sparse_comp), "mean_income")["WEIGHTED MEAN"].disposition == "recommended"
    assert _operations(inspect(dense_comp), "mean_income")["WEIGHTED MEAN"].disposition == "recommended"

    duplicate_comp = sparse_comp.assign(age_band=["young", "young", "young", "older"])
    _declare_mean(duplicate_comp, partition_by=["district", "age_band"])
    assert "WEIGHTED MEAN" not in _operations(inspect(duplicate_comp), "mean_income")
