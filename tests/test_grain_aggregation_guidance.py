import sqlite3

import pandas as pd
import pytest

from oribi import ProfileOptions, inspect


def _orders():
    return pd.DataFrame({
        "order_id": ["a", "a", "a", "b", "b", "c"],
        "line_id": [11, 12, 13, 14, 15, 16],
        "revenue": [12.5, 12.5, 12.5, 20.0, 20.0, 12.5],
        "quantity": [1, 2, 3, 4, 5, 6],
    })


def _aggregations(result, name):
    return {rec.operation: rec for rec in result.get_column(name).recommendations}


def test_entity_grain_guidance_agrees_with_deduplicated_total_sql():
    frame = _orders()
    result = inspect(frame)
    revenue = _aggregations(result, "revenue")
    assert result.get_column("revenue").semantic.role == "measure"
    assert revenue["SUM"].disposition == "caution"
    assert revenue["MEAN"].disposition == "caution"
    assert revenue["SUM"].evidence[-1].details["entity_columns"] == ("order_id",)
    assert "Distinct records can have equal values" in revenue["SUM"].rationale
    assert "weight entities by their row counts" in revenue["MEAN"].rationale
    assert _aggregations(result, "quantity")["SUM"].disposition == "recommended"

    metrics = {metric.name: metric for metric in result.metrics}
    with sqlite3.connect(":memory:") as connection:
        frame.to_sql("dataset", connection, index=False)
        assert connection.execute("SELECT SUM(revenue) FROM dataset").fetchone() == (90.0,)
        assert connection.execute(metrics["total_revenue"].sql).fetchone() == (45.0,)
        assert connection.execute(f'SELECT {metrics["total_quantity"].sql} FROM dataset').fetchone() == (21,)

    for report in (result.to_markdown(), result.to_context(max_chars=20_000)):
        assert "Avoid summing raw rows" in report
        assert "only after confirming the measure's business grain" in report
        assert "weight entities by their row counts" in report


def test_partially_covered_entity_grain_does_not_offer_a_total_or_ratio():
    frame = _orders()
    frame.loc[5, "order_id"] = None
    result = inspect(frame)
    operations = _aggregations(result, "revenue")
    assert operations["SUM"].disposition == "caution"
    assert operations["MEAN"].disposition == "caution"
    assert operations["SUM"].evidence[-1].details["entity_columns"] == ()
    assert "missing entity identifiers" in operations["SUM"].rationale
    assert all("revenue" not in metric.columns for metric in result.metrics)
    assert any(metric.name == "total_quantity" for metric in result.metrics)


def test_missing_measure_on_an_unidentified_row_preserves_observed_entity_total():
    frame = _orders()
    frame.loc[5, ["order_id", "revenue"]] = None
    frame.loc[0, "revenue"] = None
    result = inspect(frame)
    total = _aggregations(result, "revenue")["SUM"]
    assert total.disposition == "caution"
    assert total.evidence[-1].details["entity_columns"] == ("order_id",)
    assert "missing entity identifiers" not in total.rationale
    metric = next(m for m in result.metrics if m.name == "total_revenue")
    assert metric.columns == ("revenue", "order_id")
    with sqlite3.connect(":memory:") as connection:
        frame.to_sql("dataset", connection, index=False)
        assert connection.execute(metric.sql).fetchone() == (32.5,)


def test_multiple_identifiers_are_evidence_for_separate_groupings():
    frame = pd.DataFrame({
        "customer_id": ["a"] * 4 + ["b"] * 4,
        "order_id": [11, 11, 12, 12, 13, 13, 14, 14],
        "line_id": list(range(1, 9)),
        "revenue": [10.5] * 4 + [20.5] * 4,
    })
    result = inspect(frame)
    total = _aggregations(result, "revenue")["SUM"]
    assert total.evidence[-1].details["entity_columns"] == ("customer_id", "order_id")
    assert "grouped separately by customer_id, order_id" in total.rationale
    assert "Distinct records can have equal values" in total.rationale
    metric = next(m for m in result.metrics if m.name == "total_revenue")
    assert metric.columns == ("revenue", "customer_id")
    with sqlite3.connect(":memory:") as connection:
        frame.to_sql("dataset", connection, index=False)
        assert connection.execute(metric.sql).fetchone() == (31.0,)


@pytest.mark.parametrize("missing_order_id", [False, True])
def test_repeated_measures_are_not_linked_to_row_grain(missing_order_id):
    frame = pd.DataFrame({
        "order_id": [f"order-{row // 3}" for row in range(30)],
        "line_id": list(range(1, 31)),
        "revenue": [12.5 + 2 * (row // 3) for row in range(30)],
        "quantity": list(range(2, 32)),
    })
    if missing_order_id:
        frame.loc[29, "order_id"] = None
    result = inspect(frame)
    assert result.grain.columns == ("line_id",)
    assert all(rel.kind != "measure_at_grain" for rel in result.relationships)
    assert all(rel["kind"] != "measure_at_grain" for rel in result.to_dict()["relationships"])
    assert _aggregations(result, "revenue")["SUM"].disposition == "caution"
    assert all(rel.kind != "measure_at_grain" for rel in result.get_column("revenue").relationships)
    row_grain = next(rel for rel in result.get_column("quantity").relationships if rel.kind == "measure_at_grain")
    assert row_grain.related_columns == ("line_id",)
    report = result.to_context(max_chars=20_000)
    assert "revenue is a quantitative measure at line_id" not in report
    assert "quantity is a quantitative measure at line_id" in report


def test_skipped_entity_scan_does_not_claim_repeated_measure_evidence():
    result = inspect(_orders(), options=ProfileOptions(max_exact_rows=5))
    assert _aggregations(result, "revenue")["SUM"].disposition == "recommended"


def test_source_restriction_keeps_precedence_over_entity_grain():
    frame = _orders()
    frame.attrs["oribi_measure_additivity"] = {"revenue": "cumulative"}
    result = inspect(frame)
    revenue = _aggregations(result, "revenue")
    assert revenue["SUM"].disposition == "not_applicable"
    assert revenue["SUM"].evidence[-1].code == "declared_measure_additivity"
    assert all("revenue" not in metric.columns for metric in result.metrics)


def test_repeated_temporal_measure_qualifies_sum_in_all_exports():
    frame = pd.DataFrame({
        "date_time": pd.date_range("2026-01-01", periods=4, freq="h").repeat(2),
        "weather_description": ["clear", "cloudy"] * 4,
        "traffic_volume": [100.0, 100.0, 200.0, 200.0, 300.0, 300.0, 400.0, 400.0],
    })
    context = inspect(frame)
    column = context.get_column("traffic_volume")
    recommendation, = [rec for rec in column.recommendations if rec.operation == "SUM"]
    assert recommendation.disposition == "caution"
    assert "SUM may double-count copied readings" in recommendation.rationale
    evidence = recommendation.evidence[-1]
    assert evidence.code == "temporal_measure_grain_ambiguous"
    assert evidence.details["agreeing_timestamps"] == 4
    assert evidence.details["agreeing_rows"] == 8
    assert all(rel.kind != "measure_at_grain" for rel in column.relationships)
    assert column.additivity == "uncertain"
    assert all("traffic_volume" not in metric.columns for metric in context.metrics)
    assert "SUM may double-count copied readings" in context.to_json()
    assert "SUM may double-count copied readings" in context.to_markdown()
    compact = context.to_context(max_chars=2_000)
    assert "SUM(traffic_volume)" not in compact
    assert "SUM may double-count copied readings" in compact


def test_temporal_measure_distinguishes_conflicts_and_scan_limits():
    frame = pd.DataFrame({
        "date_time": pd.date_range("2026-01-01", periods=4, freq="h").repeat(2),
        "region": ["east", "west"] * 4,
        "sales": [100.0, 100.0, 200.0, 210.0, 300.0, 320.0, 400.0, 420.0],
    })
    context = inspect(frame)
    recommendation, = [rec for rec in context.get_column("sales").recommendations if rec.operation == "SUM"]
    assert recommendation.disposition == "recommended"

    for options in (ProfileOptions(max_relationship_columns=0), ProfileOptions(max_exact_rows=7)):
        context = inspect(frame, options=options)
        recommendation, = [rec for rec in context.get_column("sales").recommendations if rec.operation == "SUM"]
        assert recommendation.disposition == "caution"
        assert recommendation.evidence[-1].code == "temporal_measure_grain_unchecked"
        assert "could not be checked" in context.to_context(max_chars=3_000)


def test_temporal_measure_uses_exact_nullable_integer_equality_with_missing_timestamp():
    base = 2 ** 53
    frame = pd.DataFrame({
        "date_time": list(pd.date_range("2026-01-01", periods=4, freq="h").repeat(2)) + [pd.NaT],
        "region": ["east", "west"] * 4 + ["unknown"],
        "sales": pd.array([base, base + 1, base + 4, base + 5, base + 8, base + 9,
                           base + 12, base + 12, None], dtype="Int64"),
    })
    context = inspect(frame)
    recommendation, = [rec for rec in context.get_column("sales").recommendations if rec.operation == "SUM"]
    assert recommendation.disposition == "recommended"
