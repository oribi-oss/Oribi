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


def test_declarations_cannot_relax_a_sum_prohibition():
    frame = pd.DataFrame({"longitude": [-70.5, -65.25, -63.0]})
    frame.attrs["oribi_measure_additivity"] = {"longitude": "snapshot"}
    assert _ops(inspect(frame), "longitude")["SUM"].disposition == "not_applicable"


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
