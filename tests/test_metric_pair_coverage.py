import json
import sqlite3
from contextlib import closing

import pandas as pd
import pytest

from oribi import ProfileOptions, inspect


def _metric(context, name):
    return next(metric for metric in context.metrics if metric.name == name)


def _evaluate(frame, sql):
    with closing(sqlite3.connect(":memory:")) as db:
        frame.to_sql("dataset", db, index=False)
        query = sql if sql.startswith("WITH ") else f"SELECT {sql} FROM dataset"
        return db.execute(query).fetchone()[0]


@pytest.mark.parametrize("kind", ["revenue_per_unit", "profit_margin"])
@pytest.mark.parametrize("options", [
    ProfileOptions(),
    ProfileOptions(max_exact_rows=4, max_relationship_columns=2),
    ProfileOptions(max_relationships=0),
])
def test_disjoint_row_level_measures_withhold_ratio_but_keep_totals(kind, options):
    names = ("revenue", "quantity") if kind == "revenue_per_unit" else ("profit", "revenue")
    frame = pd.DataFrame({names[0]: [10.0, 20.0, None, None], names[1]: [None, None, 2.0, 4.0]})
    context = inspect(frame, options=options)

    assert not any(metric.name == kind for metric in context.metrics)
    assert _evaluate(frame, _metric(context, f"total_{names[0]}").sql) == 30.0
    assert _evaluate(frame, _metric(context, f"total_{names[1]}").sql) == 6.0
    assert kind not in {metric["name"] for metric in json.loads(context.to_json())["metrics"]}


@pytest.mark.parametrize(
    ("quantity", "paired_count", "expected"),
    [([2.0, 4.0, 6.0, 8.0], 4, 5.0), ([2.0, None, None, 8.0], 2, 10.0)],
    ids=["fully-paired", "partially-paired"],
)
def test_observed_measure_pair_coverage_keeps_aggregate_sql(quantity, paired_count, expected):
    frame = pd.DataFrame({"revenue": [10.0, 20.0, 30.0, 40.0], "quantity": quantity})
    context = inspect(frame)
    ratio = _metric(context, "revenue_per_unit")

    assert ratio.sql == "SUM(revenue) / NULLIF(SUM(quantity), 0)"
    assert _evaluate(frame, ratio.sql) == expected
    coverage = next(e for e in ratio.evidence if e.code == "measure_pair_coverage")
    assert coverage.details["paired_row_count"] == paired_count
    assert coverage.details["row_count"] == 4
    assert not any(e.code == "measure_pair_coverage_unavailable" for e in ratio.evidence)
    assert inspect(frame.iloc[:, ::-1]).metrics == context.metrics


@pytest.mark.parametrize(("revenue", "quantity", "expected_rows", "expected_ratio"), [
    ([10.0, 20.0, 30.0, 40.0], [2.0, None, None, 8.0], (2, 0), 10.0),
    ([10.0, 20.0, None, 40.0], [2.0, None, 6.0, 8.0], (1, 1), 70 / 16),
    ([10.0, None, None, 40.0], [2.0, None, None, 8.0], (0, 0), 5.0),
])
def test_ratio_caveat_identifies_rows_with_only_one_measure(revenue, quantity, expected_rows, expected_ratio):
    frame = pd.DataFrame({"revenue": revenue, "quantity": quantity})
    result = inspect(frame)
    ratio = _metric(result, "revenue_per_unit")
    assert _evaluate(frame, ratio.sql) == expected_ratio
    evidence = next(e for e in ratio.evidence if e.code == "measure_pair_coverage")
    assert (evidence.details["numerator_only_rows"], evidence.details["denominator_only_rows"]) == expected_rows
    caveats = [c for c in ratio.caveats if c.startswith("Paired observation coverage for ")]
    if not any(expected_rows):
        assert not caveats
        return
    caveat, = caveats
    assert "SUMs use different rows" in caveat
    assert caveat in result.to_markdown()
    assert caveat in result.to_json()
    for budget in [*range(100, 1601, 100), 8000]:
        report = result.to_context(max_chars=budget)
        lines = [line for line in report.splitlines() if line.startswith("- revenue_per_unit ")]
        if lines or budget == 8000:
            assert len(lines) == 1 and caveat in lines[0]


@pytest.mark.parametrize("options", [
    ProfileOptions(max_exact_rows=3),
    ProfileOptions(max_relationship_columns=0),
    ProfileOptions(max_relationship_columns=1),
])
def test_skipped_measure_pair_check_is_not_reported_as_zero_overlap(options):
    frame = pd.DataFrame({"revenue": [10.0, 20.0, None, None], "quantity": [None, None, 2.0, 4.0]})
    context = inspect(frame, options=options)
    ratio = _metric(context, "revenue_per_unit")

    assert _evaluate(frame, ratio.sql) == 5.0
    assert any(e.code == "measure_pair_coverage_unavailable" for e in ratio.evidence)
    assert not any(e.code == "measure_pair_coverage" for e in ratio.evidence)
    caveat = next(c for c in ratio.caveats if "Paired observation coverage" in c)
    assert "was not checked" in caveat
    for budget in [*range(100, 1601, 100), 8000]:
        report = context.to_context(max_chars=budget)
        assert len(report) <= budget
        lines = [line for line in report.splitlines() if line.startswith("- revenue_per_unit ")]
        if lines:
            assert caveat in lines[0]
        if budget == 8000:
            assert lines


def test_complementary_rows_at_shared_entity_grain_keep_deduplicated_ratio():
    frame = pd.DataFrame({
        "order_id": [1] * 4 + [2] * 4,
        "revenue": [10.0, 10.0, None, None, 20.0, 20.0, None, None],
        "quantity": [None, None, 2.0, 2.0, None, None, 4.0, 4.0],
    })
    assert not frame[["revenue", "quantity"]].notna().all(axis=1).any()
    ratio = _metric(inspect(frame), "revenue_per_unit")
    assert "GROUP BY order_id" in ratio.sql
    assert _evaluate(frame, ratio.sql) == 5.0
    assert any(e.code == "measure_constant_per_entity" for e in ratio.evidence)
    assert not any(e.code.startswith("measure_pair_coverage") for e in ratio.evidence)
    assert not any(e.code == "measure_entity_coverage_incomplete" for e in ratio.evidence)


@pytest.mark.parametrize(("revenue", "missing", "expected"), [
    ([10.0, 10.0, 20.0, 20.0, 30.0, 30.0], {"quantity": 1}, 10.0),
    ([10.0, 10.0, None, None, 30.0, 30.0], {"revenue": 1, "quantity": 1}, 40 / 6),
])
def test_ratio_caveat_reports_missing_observations_at_shared_entity_grain(revenue, missing, expected):
    frame = pd.DataFrame({
        "order_id": [1, 1, 2, 2, 3, 3],
        "revenue": revenue,
        "quantity": [2.0, 2.0, 4.0, 4.0, None, None],
    })
    result = inspect(frame)
    ratio = _metric(result, "revenue_per_unit")
    assert "GROUP BY order_id" in ratio.sql
    assert _evaluate(frame, ratio.sql) == pytest.approx(expected)
    evidence = next(e for e in ratio.evidence if e.code == "measure_entity_coverage_incomplete")
    assert evidence.details["entity_column"] == "order_id"
    assert evidence.details["entities_without_measure"] == missing
    caveat, = [c for c in ratio.caveats if c.startswith("Paired observation coverage for ")]
    assert "at order_id grain" in caveat
    assert caveat in result.to_markdown()
    for budget in [*range(150, 1501, 150), 8000]:
        report = result.to_context(max_chars=budget)
        lines = [line for line in report.splitlines() if line.startswith("- revenue_per_unit ")]
        if lines or budget == 8000:
            assert len(lines) == 1 and caveat in lines[0]


@pytest.mark.parametrize(("quantity", "paired_entities"), [
    ([None, None, None, None, 2.0, 2.0, 4.0, 4.0], 0),
    ([None, None, 2.0, 2.0, None, None, 4.0, 4.0], 1),
])
def test_ratio_checks_overlap_when_both_inputs_are_missing_entire_entities(quantity, paired_entities):
    frame = pd.DataFrame({
        "order_id": [order for order in range(1, 5) for _ in range(2)],
        "line_id": list(range(10, 18)),
        "revenue": [10.0, 10.0, 20.0, 20.0, None, None, None, None],
        "quantity": quantity,
    })
    result = inspect(frame)
    metrics = {metric.name: metric for metric in result.metrics}
    assert _evaluate(frame, metrics["total_revenue"].sql) == 30.0
    assert _evaluate(frame, metrics["total_quantity"].sql) == 6.0
    if not paired_entities:
        assert "revenue_per_unit" not in metrics
    else:
        ratio = metrics["revenue_per_unit"]
        assert "GROUP BY order_id" in ratio.sql
        assert _evaluate(frame, ratio.sql) == 5.0
        evidence = next(e for e in ratio.evidence if e.code == "measure_entity_coverage_incomplete")
        assert evidence.details["paired_entity_count"] == paired_entities


_HALF_REVENUE = [10.0, 10.0, 20.0, 20.0, None, None, None, None]


@pytest.mark.parametrize(("revenue", "quantity", "expected"), [
    (_HALF_REVENUE, [None, None, None, None, 2.0, 3.0, 4.0, 5.0], None),
    (_HALF_REVENUE, [None, None, 2.0, 3.0, None, None, 4.0, 5.0], 30 / 14),
    ([10.0, 10.0, 20.0, 20.0, 30.0, 30.0, 40.0, 40.0], [1.0, 2.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0], 100 / 30),
], ids=["disjoint", "partial-overlap", "full-overlap"])
def test_mixed_entity_and_row_plan_checks_overlap_on_entity_key(revenue, quantity, expected):
    frame = pd.DataFrame({
        "order_id": [1, 1, 2, 2, 3, 3, 4, 4],
        "line_id": list(range(10, 18)),
        "revenue": revenue,
        "quantity": quantity,
    })
    metrics = {metric.name: metric for metric in inspect(frame).metrics}
    assert _evaluate(frame, metrics["total_quantity"].sql) == sum(q for q in quantity if q is not None)
    if expected is None:
        assert "revenue_per_unit" not in metrics
        return
    ratio = metrics["revenue_per_unit"]
    assert "num_per_order" in ratio.sql and "SUM(quantity) FROM dataset" in ratio.sql
    assert _evaluate(frame, ratio.sql) == pytest.approx(expected)
    coverage = [e for e in ratio.evidence if e.code == "measure_entity_coverage_incomplete"]
    caveats = [c for c in ratio.caveats if "at order_id grain" in c]
    if None not in revenue:
        assert not coverage and not caveats
    else:
        assert coverage[0].details["paired_entity_count"] == 1
        assert len(caveats) == 1
