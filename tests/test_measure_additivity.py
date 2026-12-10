import sqlite3
from contextlib import closing

import pandas as pd
import pytest

from oribi import ProfileOptions, inspect


def _ops(context, name):
    return {rec.operation: rec for rec in context.get_column(name).recommendations}


def _time_series(name):
    return pd.DataFrame({
        "recorded_at": pd.to_datetime(["2026-05-03", "2026-05-01", "2026-05-04", "2026-05-02"]),
        name: [14.5, 5.5, 20.0, 8.5],
        "quantity": [8.0, 1.0, 9.0, 3.0],
    })


@pytest.mark.parametrize("name", ["cumulative_revenue", "revenue_running_total", "runningTotalRevenue"])
def test_labeled_running_totals_are_corroborated_in_timestamp_order(name):
    frame = _time_series(name)
    result = inspect(frame)
    operations = _ops(result, name)
    assert result.get_column(name).semantic.role == "measure"
    assert operations["SUM"].disposition == operations["MEAN"].disposition == "caution"
    assert operations["SUM"].evidence[-1].code == "observed_running_total"
    assert operations["SUM"].evidence[-1].details["time_column"] == "recorded_at"
    assert all(name not in metric.columns for metric in result.metrics)
    assert _ops(result, "quantity")["SUM"].disposition == "recommended"
    assert any(metric.name == "total_quantity" for metric in result.metrics)
    for report in (result.to_markdown(), result.to_context(max_chars=20_000)):
        assert "running total" in report and "check intervals and resets" in report


def _counter_panel():
    frame = pd.DataFrame({
        "meter_id": ["a", "b"] * 3,
        "recorded_at": pd.to_datetime(["2026-05-01"] * 2 + ["2026-05-02"] * 2 + ["2026-05-03"] * 2),
        "cumulative_revenue": [5.5, 105.5, 8.5, 108.5, 14.5, 114.5],
        "quantity": [1.0, 2.0, 3.0, 5.0, 7.0, 9.0],
    }).iloc[[4, 0, 3, 2, 5, 1]]
    frame.index = [5] * len(frame)
    return frame


def test_running_totals_are_corroborated_per_entity_on_a_verified_time_panel():
    frame = _counter_panel()
    result = inspect(frame)
    assert any(
        key.verified_unique and set(key.columns) == {"meter_id", "recorded_at"}
        for key in result.candidate_keys
    )
    name = "cumulative_revenue"
    operations = _ops(result, name)
    assert operations["SUM"].disposition == operations["MEAN"].disposition == "caution"
    evidence = operations["SUM"].evidence[-1]
    assert evidence.code == "observed_running_total"
    assert evidence.details == {"entity_column": "meter_id", "time_column": "recorded_at"}
    assert "Successive values within each meter_id" in result.to_context(max_chars=20_000)
    assert all(name not in metric.columns for metric in result.metrics)
    assert any(metric.name == "total_quantity" for metric in result.metrics)
    assert inspect(frame.iloc[::-1]).get_column(name).recommendations == result.get_column(name).recommendations


@pytest.mark.parametrize("variation", ["duplicate", "incomplete", "decreasing", "constant", "unlabeled"])
def test_running_total_panel_requires_verified_grain_and_varying_increase_per_entity(variation):
    frame = _counter_panel().reset_index(drop=True)
    name = "cumulative_revenue"
    if variation == "duplicate":
        positions = frame.index[frame["meter_id"] == "a"]
        frame.loc[positions[0], "recorded_at"] = frame.loc[positions[1], "recorded_at"]
    elif variation == "incomplete":
        frame = frame.iloc[:-1]
    elif variation == "decreasing":
        latest = frame["recorded_at"].max()
        frame.loc[(frame["meter_id"] == "a") & (frame["recorded_at"] == latest), name] = 7.5
    elif variation == "constant":
        frame.loc[frame["meter_id"] == "a", name] = 5.5
    else:
        frame = frame.rename(columns={name: "revenue"})
        name = "revenue"
    result = inspect(frame)
    total = _ops(result, name)["SUM"]
    assert total.disposition == ("recommended" if variation == "unlabeled" else "caution")
    if variation != "unlabeled":
        assert result.get_column(name).additivity == "uncertain"
        assert all(name not in metric.columns for metric in result.metrics)
    assert all(e.code != "observed_running_total" for e in total.evidence)


@pytest.mark.parametrize("variation", [
    "unlabeled", "no_time", "duplicate_time", "missing_time", "additional_time", "decreasing", "limit", "source",
])
def test_running_total_inference_requires_usable_time_and_label(variation):
    name = "revenue" if variation == "unlabeled" else "cumulative_revenue"
    frame = _time_series(name)
    options = ProfileOptions(max_exact_rows=3) if variation == "limit" else ProfileOptions()
    if variation == "no_time":
        frame = frame.drop(columns="recorded_at")
    elif variation == "duplicate_time":
        frame.loc[0, "recorded_at"] = frame.loc[1, "recorded_at"]
    elif variation == "missing_time":
        frame.loc[0, "recorded_at"] = pd.NaT
    elif variation == "additional_time":
        frame["other_time"] = frame["recorded_at"]
    elif variation == "decreasing":
        frame.loc[2, name] = 12.5
    elif variation == "source":
        frame.attrs["oribi_measure_additivity"] = {name: "non_additive"}
    result = inspect(frame, options=options)
    total = _ops(result, name)["SUM"]
    assert all(e.code != "observed_running_total" for e in total.evidence)
    assert total.disposition == {
        "source": "not_applicable",
        "unlabeled": "recommended",
    }.get(variation, "caution")
    if variation != "unlabeled":
        assert all(name not in metric.columns for metric in result.metrics)


@pytest.mark.parametrize(("declaration", "disposition", "excerpt"), [
    ("cumulative", "not_applicable", "check intervals and resets"),
    ("snapshot", "caution", "a common as-of time"),
    ("non_additive", "not_applicable", "a mean is meaningful"),
    ("unknown", "caution", "Confirm which dimensions"),
])
def test_declared_additivity_withholds_totals_and_explains_exports(declaration, disposition, excerpt):
    frame = pd.DataFrame({
        "asset_id": [1, 2, 3, 4],
        "opaque_reading": [1.25, 2.5, 3.75, 5.0],
        "quantity": [4, 6, 2, 7],
    })
    frame.attrs["oribi_measure_additivity"] = {"opaque_reading": "additive"}
    baseline = inspect(frame)
    assert _ops(baseline, "opaque_reading")["SUM"].disposition == "recommended"
    assert any(metric.columns == ("opaque_reading",) for metric in baseline.metrics)
    frame.attrs["oribi_measure_additivity"] = {"opaque_reading": declaration}

    result = inspect(frame)
    assert result.get_column("opaque_reading").semantic == baseline.get_column("opaque_reading").semantic
    operations = _ops(result, "opaque_reading")
    assert operations["SUM"].disposition == disposition
    assert operations["MEAN"].disposition == "caution"
    assert operations["SUM"].evidence[-1].details["additivity"] == declaration
    assert all("opaque_reading" not in metric.columns for metric in result.metrics)
    assert any(metric.columns == ("quantity",) for metric in result.metrics)
    col = next(item for item in result.to_dict()["columns"] if item["name"] == "opaque_reading")
    total = next(rec for rec in col["recommendations"] if rec["operation"] == "SUM")
    assert total["disposition"] == disposition
    assert total["evidence"][-1]["code"] == "declared_measure_additivity"
    assert excerpt in result.to_markdown()
    assert excerpt in result.to_context(max_chars=20_000)


@pytest.mark.parametrize("metadata", [None, [], {"amount": ["snapshot"]}, {"amount": "unsupported"}])
def test_malformed_or_unrecognized_declarations_preserve_existing_output(metadata):
    frame = pd.DataFrame({"amount": [1.25, 2.5, 3.75]})
    expected = inspect(frame).to_dict()
    frame.attrs["oribi_measure_additivity"] = metadata
    assert inspect(frame).to_dict() == expected


@pytest.mark.parametrize(("column", "values", "declaration", "domain_mean", "source_mean"), [
    ("longitude", [-70.5, -65.25, -63.0], "snapshot", "antimeridian", "sampling intervals"),
    ("power_factor", [0.86, 0.92, 0.97], "unknown", "appropriate power basis", "measure's meaning"),
])
def test_declarations_preserve_domain_guidance(column, values, declaration, domain_mean, source_mean):
    frame = pd.DataFrame({column: values})
    original = _ops(inspect(frame), column)
    frame.attrs["oribi_measure_additivity"] = {column: declaration}

    result = inspect(frame)
    operations = _ops(result, column)
    assert operations["SUM"].disposition == "not_applicable"
    assert operations["SUM"].rationale == original["SUM"].rationale
    assert operations["MEAN"].disposition == "caution"
    assert original["MEAN"].rationale in operations["MEAN"].rationale
    assert operations["MEAN"].evidence[:-1] == original["MEAN"].evidence
    for report in (result.to_markdown(), result.to_context(max_chars=20_000)):
        assert domain_mean in report
        assert source_mean in report


def test_declaration_preserves_balance_guidance_when_it_strengthens_sum_disposition():
    frame = pd.DataFrame({"account_balance": [125.5, 148.25, 183.0]})
    original = _ops(inspect(frame), "account_balance")
    frame.attrs["oribi_measure_additivity"] = {"account_balance": "cumulative"}

    operations = _ops(inspect(frame), "account_balance")
    assert operations["SUM"].disposition == "not_applicable"
    assert original["SUM"].rationale in operations["SUM"].rationale
    assert "earlier activity" in operations["SUM"].rationale
    assert original["MEAN"].rationale in operations["MEAN"].rationale
    assert "intervals and resets" in operations["MEAN"].rationale


def test_counter_is_excluded_from_heuristic_and_declared_ratios():
    frame = pd.DataFrame({
        "area_id": [1, 2, 3],
        "revenue": [10., 22., 39.],
        "quantity": [2, 4, 6],
    })
    frame.attrs["oribi_measure_pairs"] = [{
        "kind": "count_ratio",
        "numerator": "revenue",
        "denominator": "quantity",
        "numerator_unit": "credits",
        "denominator_unit": "item",
        "partition_by": "area_id",
        "comparable": True,
    }]
    baseline = inspect(frame)
    assert any(metric.kind == "measure_ratio" for metric in baseline.metrics)
    assert any(relation.kind == "count_ratio" for relation in baseline.relationships)
    frame.attrs["oribi_measure_additivity"] = {"revenue": "cumulative"}
    result = inspect(frame)
    assert all("revenue" not in metric.columns for metric in result.metrics)
    assert all(relation.kind != "count_ratio" for relation in result.relationships)


@pytest.mark.parametrize("dtype", ["object", "float64"])
@pytest.mark.parametrize(("name", "additivity", "disposition"), [
    ("sales_price_usd", "non_additive", "not_applicable"),
    ("return_rate", "non_additive", "not_applicable"),
    ("defect_percentage", "non_additive", "not_applicable"),
    ("coverage_ratio", "non_additive", "not_applicable"),
    ("profit_margin", "non_additive", "not_applicable"),
    ("max_latency", "non_additive", "not_applicable"),
    ("inventory_quantity", "semi_additive", "caution"),
    ("ending_balance_usd", "semi_additive", "caution"),
    ("signal", "uncertain", "caution"),
])
def test_numeric_meaning_and_additivity_are_independent_of_storage(name, additivity, disposition, dtype):
    frame = pd.DataFrame({
        "transaction_id": [11, 13, 17, 21],
        "recorded_at": pd.date_range("2026-01-01", periods=4),
        name: pd.Series([0.2, 0.8, 0.4, 0.6], dtype=dtype),
    })
    result = inspect(frame)
    column = result.get_column(name)
    assert column.semantic.role == "measure"
    assert column.additivity == additivity
    assert _ops(result, name)["SUM"].disposition == disposition
    assert _ops(result, name)["MEAN"].disposition == "caution"
    assert all(name not in metric.columns for metric in result.metrics)
    exported, = [col for col in result.to_dict()["columns"] if col["name"] == name]
    assert exported["additivity"] == additivity


@pytest.mark.parametrize("dtype", ["object", "float64"])
def test_transaction_flows_generate_executable_totals_alongside_uncertain_measures(dtype):
    frame = pd.DataFrame({
        "transaction_id": [11, 13, 17, 21],
        "quantity": pd.Series([2., 1., 4., 3.], dtype=dtype),
        "transaction_amount": pd.Series([7.5, None, -1.5, 13.0], dtype=dtype),
        "reading": pd.Series([0.2, None, 0.4, 0.6], dtype=dtype),
    })
    result = inspect(frame)
    assert result.get_column("reading").additivity == "uncertain"
    assert all("reading" not in metric.columns for metric in result.metrics)
    with closing(sqlite3.connect(":memory:")) as db:
        frame.to_sql("dataset", db, index=False)
        for name, expected in (("quantity", 10), ("transaction_amount", 19.0)):
            assert result.get_column(name).additivity == "additive"
            metric, = [metric for metric in result.metrics if metric.name == f"total_{name}"]
            assert db.execute(f"SELECT {metric.sql} FROM dataset").fetchone() == (expected,)

    for report in (result.to_markdown(), result.to_context(max_chars=15_000)):
        assert "Conditional aggregations: SUM" in report
        assert "Confirm additivity across the intended dimensions" in report
        assert "SUM(reading)" not in report


def test_counter_requires_time_order_and_never_defaults_to_a_sum():
    name = "daily_cumulative_amount_usd"
    frame = _time_series(name)
    verified = inspect(frame).get_column(name)
    assert verified.additivity == "non_additive"
    assert any(e.code == "observed_running_total" for rec in verified.recommendations for e in rec.evidence)

    frame.loc[2, name] = 2.0  # A possible reset leaves the counter interpretation unverified.
    result = inspect(frame)
    assert result.get_column(name).additivity == "uncertain"
    assert _ops(result, name)["SUM"].disposition == "caution"
    assert all(name not in m.columns for m in result.metrics)


def test_scoped_count_declaration_preserves_ratio_without_enabling_generic_totals():
    frame = pd.DataFrame({
        "area": ["north", "south", "east"],
        "occupied": [2., 12., 6.],
        "available": [4., 16., 10.],
    })
    frame.attrs["oribi_measure_pairs"] = [{
        "kind": "count_ratio",
        "numerator": "occupied",
        "denominator": "available",
        "numerator_unit": "rooms",
        "denominator_unit": "rooms",
        "partition_by": "area",
        "comparable": True,
    }]
    result = inspect(frame)
    assert result.get_column("occupied").additivity == "uncertain"
    assert result.get_column("available").additivity == "uncertain"
    relationship, = [rel for rel in result.relationships if rel.kind == "count_ratio"]
    metric, = result.metrics
    assert metric.kind == "measure_ratio"
    assert metric.evidence == relationship.evidence
    with closing(sqlite3.connect(":memory:")) as db:
        frame.to_sql("dataset", db, index=False)
        assert db.execute(f"SELECT {metric.sql} FROM dataset").fetchone()[0] == pytest.approx(20 / 30)


def test_count_meaning_alone_does_not_establish_additivity():
    frame = pd.DataFrame({
        "recorded_at": pd.date_range("2026-01-01", periods=4),
        "event_count": [1, 3, 4, 7],
        "active_user_count": [12, 16, 18, 22],
        "unique_event_count": [2, 5, 8, 9],
    })
    result = inspect(frame)
    assert result.get_column("event_count").additivity == "additive"
    for name in ("active_user_count", "unique_event_count"):
        column = result.get_column(name)
        assert column.semantic.semantic_type == "count"
        assert column.additivity == "uncertain"
        assert all(name not in metric.columns for metric in result.metrics)
    assert any(metric.sql == "SUM(event_count)" for metric in result.metrics)
