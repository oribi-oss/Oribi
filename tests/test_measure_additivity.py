import pandas as pd
import pytest

from oribi import inspect


def _ops(context, name):
    return {rec.operation: rec for rec in context.get_column(name).recommendations}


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


@pytest.mark.parametrize("metadata", [None, [], {"amount": ["snapshot"]}, {"amount": "additive"}])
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
