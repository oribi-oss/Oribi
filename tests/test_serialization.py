import json
import sqlite3
from contextlib import closing
from dataclasses import dataclass, field, replace
from numbers import Real

import numpy as np
import pandas as pd
import pytest

from oribi import GrainContext, ProfileOptions, inspect
from oribi.models.evidence import CategoricalContext
from oribi.serialization.context import _format_aggregations, _format_range_value
from oribi.serialization.dict import _normalize


def test_serialization_outputs(sales_frame):
    context = inspect(sales_frame)
    assert json.loads(context.to_json()) == context.to_dict()
    assert "## Columns" in context.to_markdown()
    compact = context.to_context(max_chars=500)
    assert len(compact) <= 500
    assert "DATASET" in compact


@pytest.mark.parametrize("values", [[1.0, 5.0], [1.0, 5.0, None], [1.0, 5.0, 9.0]])
def test_small_sample_variability_redaction_includes_repeated_evidence(values):
    context = inspect(pd.DataFrame({"amount": values}))
    column = context.get_column("amount")
    deviation = column.statistics.standard_deviation
    assert deviation is not None
    opt_in_before = context.to_dict(include_values=True)
    small_sample = column.cardinality.observed_count < 3

    for include_values in (False, True):
        exported = context.to_dict(include_values=include_values)
        assert json.loads(context.to_json(include_values=include_values)) == exported
        projected = exported["columns"][0]
        evidence_groups = [projected["semantic"]["evidence"]]
        evidence_groups.extend(r["evidence"] for r in projected["recommendations"])
        assert len(evidence_groups) > 1
        for evidence in evidence_groups:
            variability = next(e for e in evidence if e["code"] == "numeric_value_variability")
            assert variability["statement"]
            if small_sample and not include_values:
                assert "standard_deviation" not in variability["details"]
            else:
                assert variability["details"]["standard_deviation"] == deviation
        assert projected["statistics"]["standard_deviation"] == (
            None if small_sample and not include_values else deviation
        )

    assert context.to_dict(include_values=True) == opt_in_before
    assert column.statistics.standard_deviation == deviation
    local_evidence = next(e for e in column.semantic.evidence if e.code == "numeric_value_variability")
    assert local_evidence.details["standard_deviation"] == deviation


_INF = float("inf")


@pytest.mark.parametrize(
    ("values", "dtype", "contributors"),
    [
        ([123.456, _INF, -_INF], "float64", 1),
        ([123.456, _INF, -_INF], "Float64", 1),
        ([_INF, -_INF, _INF], "float64", 0),
        ([1.5, 2.5, _INF, None], "float64", 2),
        ([1.5, 2.5, _INF, None], "Float64", 2),
        ([1.5, 2.5, 4.0, _INF, -_INF], "float64", 3),
        ([1.5, 2.5, 4.0, _INF, None], "Float64", 3),
    ],
)
@pytest.mark.parametrize("column_name", ["revenue", "code"])
def test_default_statistics_redaction_uses_finite_contributors(values, dtype, contributors, column_name):
    context = inspect(pd.DataFrame({column_name: pd.Series(values, dtype=dtype)}))
    stats = context.columns[0].statistics
    assert stats.contributor_count == contributors
    local_mean = stats.mean
    redacted = contributors < 3

    for include_values in (False, True):
        exported = context.to_dict(include_values=include_values)
        assert json.loads(context.to_json(include_values=include_values)) == exported
        projected = exported["columns"][0]
        assert "contributor_count" not in projected["statistics"]
        assert exported["schema_version"] == "2"
        assert projected["statistics"]["missing_count"] == stats.missing_count
        hidden = redacted and not include_values
        assert (projected["statistics"]["mean"] is None) == (hidden or local_mean is None)
        if hidden:
            assert projected["statistics"]["median"] is None
            assert projected["statistics"]["quantiles"] == {}
            assert projected["statistics"]["standard_deviation"] is None
            assert projected["statistics"]["skewness"] is None
        elif contributors:
            assert projected["statistics"]["mean"] == local_mean
            assert set(projected["statistics"]["quantiles"]) == {"0.25", "0.5", "0.75"}
        owners = [projected["semantic"], *projected["recommendations"], *projected["warnings"]]
        for owner in owners:
            for evidence in owner["evidence"]:
                if evidence["code"] == "numeric_value_variability" and hidden:
                    assert "standard_deviation" not in evidence["details"]


@pytest.mark.parametrize(
    ("values", "observed_count", "ratio"),
    [
        ([True, True, False, False], 4, 0.5),
        ([True, True, False, None, None], 3, 2 / 3),
    ],
    ids=["repeated-boolean", "masked-rows"],
)
def test_compact_cardinality_describes_distinct_value_ratio(values, observed_count, ratio):
    context = inspect(pd.DataFrame({"active": pd.array(values, dtype="boolean")}))
    card = context.columns[0].cardinality
    assert card is not None
    assert card.unique_count == 2
    assert card.observed_count == observed_count
    assert card.uniqueness_ratio == pytest.approx(ratio)

    prefix = f"- active: 2 unique / {len(values)} rows"
    line = next(line for line in context.to_context().splitlines() if line.startswith(prefix))
    assert line.startswith(
        f"{prefix} ({card.uniqueness_ratio:.0%} distinct values / non-missing rows)"
        f"; {observed_count} non-missing"
    )



@pytest.mark.parametrize(
    ("ratio", "compact", "markdown"),
    [
        (0, "0%", "0.0%"),
        (0.0031, "0.31%", "0.31%"),
        (0.000001, "<0.01%", "<0.01%"),
        (0.0001, "0.01%", "0.01%"),
        (0.67, "67%", "67.0%"),
        (1, "100%", "100.0%"),
    ],
)
def test_cardinality_renderers_keep_small_nonzero_ratios_visible(ratio, compact, markdown):
    context = inspect(pd.DataFrame({"sample": [1, 1, 2, 2]}))
    column = context.columns[0]
    context = replace(
        context,
        columns=(replace(column, cardinality=replace(column.cardinality, uniqueness_ratio=ratio)),),
    )
    assert f"({compact} distinct values / non-missing rows)" in context.to_context()
    assert f"({markdown} uniqueness)" in context.to_markdown()


def test_compact_cardinality_preserves_no_observed_values():
    context = inspect(pd.DataFrame({"active": pd.array([None, None], dtype="boolean")}))
    card = context.columns[0].cardinality
    assert card is not None
    assert card.observed_count == 0
    assert card.uniqueness_ratio is None
    assert "- active: 0 unique / 2 rows; no observed values" in context.to_context().splitlines()
    assert "- Cardinality: no observed values across 2 rows" in context.to_markdown()


def test_context_renderers_use_scannable_hierarchy_and_compact_columns(sales_frame):
    context = inspect(sales_frame)
    compact = context.to_context()
    assert compact.index("DATASET\n") < compact.index("GRAIN") < compact.index("COLUMNS")
    assert "Missing " in compact
    assert "Unique " in compact
    assert "Aggregations:" in compact
    assert "→" in context.to_context(include_values=True)
    assert "Evidence:" not in compact
    assert "confidence" in compact
    assert "DATASET SUMMARY" not in compact
    assert "- order_date: temporal dimension" in compact
    assert " · " in compact
    assert "Missing 25.0%" not in compact

    markdown = context.to_markdown()
    assert markdown.index("## Dataset summary") < markdown.index("## Grain") < markdown.index("## Columns")
    assert "Recommended aggregations:" in markdown
    assert "<details>" in markdown
    assert "<summary>Inference evidence</summary>" in markdown


def test_compact_context_formats_column_warnings_concisely():
    import pandas as pd

    context = inspect(pd.DataFrame({"region": ["East", "West", "East", None]}))
    rendered = context.to_context()
    assert "⚠ region · 25% missing" in rendered
    assert "[medium]" not in rendered


def test_text_renderers_surface_warning_and_aggregation_evidence(sales_frame):
    context = inspect(sales_frame)
    before = context.to_dict()
    warning = next(w for w in context.warnings if w.code == "negative_measure_values")
    warning_basis = warning.evidence[0].statement
    revenue = next(column for column in context.columns if column.name == "revenue")
    recommendation_basis = revenue.recommendations[0].evidence[0].statement

    markdown = context.to_markdown()
    assert f"Basis: {warning_basis}" in markdown
    assert markdown.count(warning_basis) == 1

    compact = context.to_context()
    assert compact.count(warning_basis) == 1
    revenue_section = compact.split("\nrevenue\n", 1)[1]
    assert "Aggregations: SUM · MEAN" in revenue_section
    assert "Aggregation basis: " + recommendation_basis in revenue_section
    assert revenue_section.count(recommendation_basis) == 1

    truncated = context.to_context(max_chars=700)
    assert len(truncated) <= 700
    assert "[Context truncated.]" in truncated
    assert warning.message in truncated
    assert context.to_dict() == before


def test_context_preserves_aggregations_when_only_evidence_exceeds_budget():
    import pandas as pd

    context = inspect(pd.DataFrame({"amount": [1.0, 2.0, 3.0]}))
    full = context.to_context()
    report = "\n".join(line for line in full.splitlines() if not line.startswith("Aggregation basis:"))

    constrained = context.to_context(max_chars=len(report))

    assert "Aggregations: SUM · MEAN" in constrained
    assert constrained == report


def test_truncated_context_keeps_qualified_operations_and_warnings():
    import pandas as pd

    frame = pd.DataFrame({
        "account_id": ["a", "a", "b", None],
        **{f"measure_{i:02}": [10.0, 20.0, 40.0, 90.0] for i in range(17)},
    })
    frame.attrs["oribi_measure_additivity"] = {f"measure_{i:02}": "additive" for i in range(17)}
    context = inspect(frame)
    rendered = context.to_context()
    assert len(rendered) <= 8000
    assert rendered.endswith("[Context truncated.]")
    assert rendered.count("SUM only for additive quantities") == 17
    assert "account_id: Aggregations: COUNT DISTINCT | Inappropriate aggregations: SUM · MEAN" in rendered
    for code in ("high_missingness", "non_unique_identifier"):
        warning = next(w for w in context.warnings if w.code == code)
        assert warning.message in rendered

    guidance = next(line for line in rendered.splitlines() if "Aggregations: COUNT DISTINCT" in line)
    for budget in (100, 501, 1500, 2500):
        compact = context.to_context(max_chars=budget)
        assert len(compact) <= budget
        assert compact.endswith("[Context truncated.]")
        if "Aggregations: COUNT DISTINCT" in compact:
            assert guidance in compact.splitlines()
        if "Aggregations: SUM · MEAN" in compact:
            assert all("SUM only for additive quantities" in line for line in compact.splitlines()
                       if "Aggregations: SUM · MEAN" in line)


def test_aggregation_formatter_preserves_names_as_complete_values():
    assert _format_aggregations(["COUNT DISTINCT"]) == "COUNT DISTINCT"
    assert _format_aggregations(["SUM", "MEAN"]) == "SUM · MEAN"
    assert _format_aggregations([]) == "—"
    assert _format_aggregations(["SUM, MEAN", "COUNT DISTINCT"]) == "SUM, MEAN · COUNT DISTINCT"
    assert _format_aggregations("COUNT DISTINCT") == "COUNT DISTINCT"


def test_range_formatter_removes_unnecessary_time_and_decimal_parts():
    import pandas as pd

    assert _format_range_value(pd.Timestamp("2026-01-01 00:00:00")) == "2026-01-01"
    assert _format_range_value(pd.Timestamp("2026-01-01 12:30:00")) == "2026-01-01 12:30:00"
    assert _format_range_value(85.0) == "85"
    assert _format_range_value(85.5) == "85.5"


def test_compact_context_formats_date_and_whole_number_ranges():
    import pandas as pd

    context = inspect(pd.DataFrame({
        "event_date": pd.to_datetime(["2026-01-01", "2026-01-02"]),
        "amount": [85.0, 210.0],
    }))
    rendered = context.to_context(include_values=True)
    assert "Range 2026-01-01 → 2026-01-02" in rendered
    assert "Range 85 → 210" in rendered
    safe_rendered = context.to_context()
    assert "Range 2026-01-01" not in safe_rendered
    assert "Range 85" not in safe_rendered


def test_result_mappings_cannot_be_mutated_through_the_snapshot(sales_frame):
    context = inspect(sales_frame)
    revenue = next(c for c in context.columns if c.name == "revenue")
    try:
        revenue.statistics.quantiles["0.5"] = -100
    except TypeError:
        pass
    else:
        raise AssertionError("quantiles should be read-only")
    assert context.to_dict()["columns"][2]["statistics"]["quantiles"]["0.5"] == 6.25


@pytest.mark.parametrize(
    "new_value,mutate",
    [
        pytest.param(lambda: ["a"], lambda value: value.append("later"), id="list"),
        pytest.param(lambda: {"label": "a"}, lambda value: value.update(label="later"), id="dictionary"),
        pytest.param(
            lambda: {"labels": ["a"]},
            lambda value: value["labels"].append("later"),
            id="nested-list",
        ),
    ],
)
def test_inspect_snapshots_mutable_top_values(new_value, mutate):
    import pandas as pd

    frame = pd.DataFrame({"value": [new_value(), new_value()], "region": ["East", "East"]})
    context = inspect(frame)
    expected = new_value()
    statistics = context.columns[0].statistics
    assert statistics.top_values == ((expected, 2),)
    before = context.to_dict(include_values=True)
    assert before["columns"][0]["statistics"]["top_values"] == [[expected, 2]]
    json_before = context.to_json(include_values=True)
    markdown_before = context.to_markdown(include_values=True)
    compact_before = context.to_context(include_values=True)

    mutate(frame.at[0, "value"])

    assert statistics.top_values == ((expected, 2),)
    assert context.columns[1].statistics.top_values == (("East", 2),)
    assert context.to_dict(include_values=True) == before
    assert context.to_json(include_values=True) == json_before
    assert context.to_markdown(include_values=True) == markdown_before
    assert context.to_context(include_values=True) == compact_before


@pytest.mark.parametrize("container", ["direct", "list", "tuple"])
@pytest.mark.parametrize("dtype", ["int64", "float64", "bool"])
def test_numeric_array_samples_are_detached_from_source_cells(container, dtype):
    vector = np.array([1, 0], dtype=dtype)
    value = vector if container == "direct" else [vector, 7] if container == "list" else (vector, 7)
    frame = pd.DataFrame({"signal": [value, value], "count": [7, 7]})
    context = inspect(frame)
    sampled, frequency = context.get_column("signal").statistics.top_values[0]
    local_vector = sampled if container == "direct" else sampled[0]
    before = context.to_dict(include_values=True)
    json_before = context.to_json(include_values=True)

    vector[0] = 0

    np.testing.assert_array_equal(local_vector, np.array([1, 0], dtype=dtype))
    assert local_vector.dtype == vector.dtype
    assert not np.shares_memory(local_vector, vector)
    assert frequency == 2
    assert context.get_column("count").statistics.top_values == ((7, 2),)
    assert context.to_dict(include_values=True) == before
    assert context.to_json(include_values=True) == json_before


def test_snapshot_preserves_shared_numeric_vector_identity():
    vector = np.array([1, 2])
    context = inspect(pd.DataFrame({"signal": [[vector, vector]]}))
    sampled, _ = context.get_column("signal").statistics.top_values[0]
    assert sampled[0] is sampled[1]
    assert sampled[0] is not vector


def test_snapshot_detaches_mutable_values_inside_tuple_samples():
    from oribi.profiling.columns import _snapshot_top_value

    inner = [10]
    snapshot = _snapshot_top_value((inner,), {})
    inner.append(20)
    # A tuple is immutable but can carry a mutable list; the snapshot must hold
    # a detached copy, so the later edit does not reach into it.
    assert snapshot == ([10],)

    # A list reused inside the same tuple keeps its shared identity in the copy.
    shared = [0]
    reused = _snapshot_top_value((shared, shared), {})
    assert reused[0] == [0]
    assert reused[0] is reused[1]


def test_inspect_preserves_cycles_and_shared_items_in_a_snapshot():
    import pandas as pd

    shared = ["a"]
    value = {"first": shared, "second": shared}
    value["cycle"] = value
    context = inspect(pd.DataFrame({"value": [value]}))
    snapshot, count = context.columns[0].statistics.top_values[0]

    assert count == 1
    assert snapshot is not value
    assert snapshot["cycle"] is snapshot
    assert snapshot["first"] is snapshot["second"]
    assert snapshot["first"] is not shared


def test_opt_in_exports_raise_clear_error_for_circular_list_sample():
    import pandas as pd

    sample = []
    sample.append(sample)
    context = inspect(pd.DataFrame({"items": [sample]}))

    with pytest.raises(ValueError, match="circular reference") as dict_error:
        context.to_dict(include_values=True)
    assert "top_values" in str(dict_error.value)
    assert "include_values" in str(dict_error.value)
    with pytest.raises(ValueError, match="circular reference"):
        context.to_json(include_values=True)


def test_opt_in_exports_raise_clear_error_for_circular_dict_sample():
    import pandas as pd

    sample = {"label": "x"}
    sample["self"] = sample
    context = inspect(pd.DataFrame({"value": [sample]}))

    with pytest.raises(ValueError, match="circular reference"):
        context.to_dict(include_values=True)
    with pytest.raises(ValueError, match="circular reference"):
        context.to_json(include_values=True)


def test_opt_in_export_serializes_sample_reusing_the_same_child_twice():
    import pandas as pd

    shared = ["a"]
    sample = {"first": shared, "second": shared}
    context = inspect(pd.DataFrame({"value": [sample]}))

    exported = context.to_dict(include_values=True)
    assert exported["columns"][0]["statistics"]["top_values"] == [
        [{"first": ["a"], "second": ["a"]}, 1]
    ]
    assert json.loads(context.to_json(include_values=True)) == exported


def test_default_exports_succeed_for_circular_samples_and_omit_values():
    import pandas as pd

    sample = []
    sample.append(sample)
    context = inspect(pd.DataFrame({"items": [sample]}))

    exported = context.to_dict()
    assert exported["columns"][0]["statistics"]["top_values"] == []
    assert json.loads(context.to_json()) == exported


@pytest.mark.parametrize(
    ("sample", "expected"),
    [
        ([pd.NA, pd.NaT, "<NA>", "NaT"], [None, None, "<NA>", "NaT"]),
        (
            {"missing": pd.NA, "missing_time": pd.NaT, "labels": ["<NA>", "NaT"]},
            {"missing": None, "missing_time": None, "labels": ["<NA>", "NaT"]},
        ),
    ],
    ids=["list", "mapping"],
)
def test_structured_samples_export_pandas_missing_scalars_as_null(sample, expected):
    context = inspect(pd.DataFrame({"payload": [sample]}))

    exported = context.to_dict(include_values=True)
    assert exported["columns"][0]["statistics"]["top_values"] == [[expected, 1]]
    assert json.loads(context.to_json(include_values=True)) == exported

    default_export = context.to_dict()
    assert default_export["columns"][0]["statistics"]["top_values"] == []
    assert json.loads(context.to_json()) == default_export


def test_context_limit_keeps_an_explicit_marker_for_long_labels():
    import pandas as pd

    context = inspect(pd.DataFrame({"x" * 1_000: [1, 2, 3]}))
    rendered = context.to_context(max_chars=100)
    assert len(rendered) <= 100
    assert "[Context truncated.]" in rendered


def test_markdown_prints_each_warning_message_once():
    import pandas as pd

    frame = pd.DataFrame({"amount": [1.0, -2.0, 3.0, 3.0]}).iloc[[0, 1, 2, 3, 3]]
    context = inspect(frame)
    markdown = context.to_markdown()
    column_warning = next(w for w in context.warnings if w.code == "negative_measure_values")
    dataset_warning = next(w for w in context.warnings if w.code == "duplicate_rows")
    assert markdown.count(column_warning.message) == 1
    assert markdown.count("negative values were observed") == 1
    assert markdown.count(dataset_warning.message) == 1
    column_section = markdown[markdown.index("### amount"):markdown.index("## Analytical warnings")]
    assert f"Warning [{column_warning.severity}]: {column_warning.title}" in column_section
    assert column_warning.message not in column_section
    warnings_section = markdown[markdown.index("## Analytical warnings"):]
    assert column_warning.message in warnings_section
    assert column_warning.implication in warnings_section
    assert dataset_warning.title in warnings_section


def test_markdown_warning_change_leaves_structured_output_alone():
    import pandas as pd

    context = inspect(pd.DataFrame({"amount": [1.0, -2.0, 3.0]}))
    column = next(c for c in context.columns if c.name == "amount")
    assert [w.code for w in column.warnings] == ["negative_measure_values"]
    assert "negative_measure_values" in [w.code for w in context.warnings]
    exported = context.to_dict()
    assert any(w["code"] == "negative_measure_values" for w in exported["warnings"])
    assert json.loads(context.to_json()) == exported


def _without_metric_sql(markdown: str) -> str:
    """Drop the SQL code spans and fenced blocks from the metric lines of a Markdown report."""
    kept = []
    in_fence = False
    for line in markdown.splitlines():
        if line.startswith("  ```"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        kept.append(line.split("confidence): ", 1)[0] if line.startswith("- **") else line)
    return "\n".join(kept)


def test_markdown_preserves_literal_character_references_in_column_names():
    context = inspect(pd.DataFrame({"R&amp;D": [1, 2, 3], "Line&#10;items": [4, 5, 6]}))

    report = context.to_markdown()
    assert r"### R\&amp;D" in report
    assert r"### Line\&#10;items" in report


def test_markdown_renders_column_names_as_literal_text():
    import pandas as pd

    frame = pd.DataFrame(
        {
            "a*b": [-1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 100.0],
            "`code`": list("abababab"),
            "line\nbreak": range(8),
            "# head": [1] * 8,
            "order_id": list("aabbccdd"),
        }
    )
    frame.attrs["oribi_measure_additivity"] = {"a*b": "additive"}
    full_markdown = inspect(frame).to_markdown()
    # Metric SQL is code and is shown verbatim (#236); the rules below are for display text.
    markdown = _without_metric_sql(full_markdown)
    assert 'SUM("a*b")' in full_markdown

    # Markdown characters are escaped and a newline never splits a line.
    assert r"### a\*b" in markdown
    assert r"### \`code\`" in markdown
    assert r"### \# head" in markdown
    assert "### line break" in markdown
    assert r"- **a\*b**: numeric measure" in markdown
    assert r"Negative values in a\*b" in markdown
    assert "a*b" not in markdown.replace(r"a\*b", "")
    assert "line\nbreak" not in markdown
    # Underscores inside a word are left readable.
    assert "### order_id" in markdown
    assert r"order\_id" not in markdown


def test_markdown_preserves_trailing_hashes_in_column_headings():
    frame = pd.DataFrame({"Order": [1, 2], "Order\n#": [3, 4], "Batch ##": [5, 6], "C#": [7, 8]})
    context = inspect(frame)
    markdown = context.to_markdown()

    headings = [line for line in markdown.splitlines() if line.startswith("### ")]
    assert headings == ["### Order", r"### Order \#", r"### Batch \##", "### C#"]
    assert "- **Order #**:" in markdown
    assert context.get_column("Order\n#").name == "Order\n#"


def test_compact_context_keeps_multiline_column_labels_on_one_line():
    name = "Delivery\nWarehouse"
    frame = pd.DataFrame({name: range(8), "region": list("aabbccdd")})
    context = inspect(frame)
    for budget in (8000, 200):
        report = context.to_context(max_chars=budget)
        assert "Delivery\nWarehouse" not in report
        assert "Delivery Warehouse" in report
        assert "region" in report
        assert len(report) <= budget
    assert context.get_column(name).name == name
    exported = context.to_dict()
    column_names = [column["name"] for column in exported["columns"]]
    assert name in column_names
    assert json.loads(context.to_json()) == exported


@pytest.mark.parametrize("tz", [None, "UTC"])
def test_compact_context_preserves_nanosecond_ranges_near_midnight(tz):
    stamps = pd.date_range("2026-01-01 00:00:00.000000001", periods=2, freq="ns", tz=tz)
    context = inspect(pd.DataFrame({"stamp": stamps}))
    offset = "+00:00" if tz else ""
    bounds = (
        f"Range 2026-01-01 00:00:00.000000001{offset} → "
        f"2026-01-01 00:00:00.000000002{offset}"
    )

    assert bounds in context.to_context(include_values=True)
    assert "Range " not in context.to_context()


def test_compact_context_preserves_timezone_offset_on_midnight_ranges():
    """Timezone-aware midnight bounds keep time and offset; naive still date-only."""
    from datetime import datetime, timedelta, timezone

    import pandas as pd

    offset = timezone(timedelta(hours=5, minutes=30))  # +05:30
    aware = [
        datetime(2026, 1, 1, 0, 0, tzinfo=offset),
        datetime(2026, 1, 2, 0, 0, tzinfo=offset),
        datetime(2026, 1, 3, 0, 0, tzinfo=offset),
    ]
    naive = [
        datetime(2026, 1, 1, 0, 0),
        datetime(2026, 1, 2, 0, 0),
        datetime(2026, 1, 3, 0, 0),
    ]

    aware_df = pd.DataFrame({"event": aware})
    naive_df = pd.DataFrame({"event": naive})

    aware_rendered = inspect(aware_df).to_context(include_values=True)
    naive_rendered = inspect(naive_df).to_context(include_values=True)

    # Aware midnight range must retain times and offsets
    assert "Range 2026-01-01 00:00:00+05:30 → 2026-01-03 00:00:00+05:30" in aware_rendered
    # Naive midnight still uses date-only
    assert "Range 2026-01-01 → 2026-01-03" in naive_rendered
    # Default compact output omits exact range
    assert "Range 2026-01-01" not in inspect(aware_df).to_context()
    assert "Range 2026-01-01" not in inspect(naive_df).to_context()


def test_categorical_serialization_respects_include_values():
    frame = pd.DataFrame({
        "tier": ["free", "pro", "free", "pro"],
        "plan": ["a", "b", "c", "a"],
    })
    context = inspect(frame, options=ProfileOptions(top_k=2))

    default_dict = context.to_dict()
    cols_default = {c["name"]: c for c in default_dict["columns"]}
    assert cols_default["tier"]["categories"] == {"values": [], "is_complete": True}
    assert cols_default["plan"]["categories"] == {"values": [], "is_complete": False}

    default_md = context.to_markdown()
    assert "Categories (" not in default_md
    assert "Top categories (" not in default_md
    assert "free" not in default_md

    default_ctx = context.to_context()
    assert "Categories (" not in default_ctx
    assert "Top categories (" not in default_ctx
    assert "free" not in default_ctx

    opt_in_dict = context.to_dict(include_values=True)
    cols_opt_in = {c["name"]: c for c in opt_in_dict["columns"]}
    assert cols_opt_in["tier"]["categories"] == {
        "values": [["free", 2], ["pro", 2]],
        "is_complete": True,
    }

    opt_in_md = context.to_markdown(include_values=True)
    assert '- Categories (all 2): "free" (2), "pro" (2)' in opt_in_md
    assert "- Top categories (top 2 of 3):" in opt_in_md

    opt_in_ctx = context.to_context(include_values=True)
    assert 'Categories (all 2): "free" (2), "pro" (2)' in opt_in_ctx
    assert "Top categories (top 2 of 3):" in opt_in_ctx


def test_redaction_applies_to_categorical_context_subclasses():
    class CustomCategories(CategoricalContext):
        pass

    context = inspect(pd.DataFrame({"tier": ["hidden-plan-a", "hidden-plan-b"] * 2}))
    column = context.columns[0]
    custom = CustomCategories(column.categories.values, column.categories.is_complete)
    context = replace(context, columns=(replace(column, categories=custom),))

    assert context.to_dict()["columns"][0]["categories"]["values"] == []
    assert "hidden-plan-a" not in context.to_json()
    assert "hidden-plan-a" in context.to_json(include_values=True)


def test_structured_exports_redact_evidence_subclass_details_by_default():
    from oribi import Evidence, Warning

    class CustomEvidence(Evidence):
        pass

    details = {"sample": "sample-label", "count": 2}
    evidence = CustomEvidence("frequency", "Observed frequency", details)
    warning = Warning("example", "low", "Example", "Repeated value", evidence=(evidence,))
    context = replace(inspect(pd.DataFrame({"value": [1, 1]})), warnings=(warning,))

    default = context.to_dict()
    assert default["warnings"][0]["evidence"][0]["details"] == {"count": 2}
    assert _strict_json_loads(context.to_json()) == default

    local = context.to_dict(include_values=True)
    assert local["warnings"][0]["evidence"][0]["details"] == details
    assert _strict_json_loads(context.to_json(include_values=True)) == local


def test_text_category_values_distinguish_types_and_render_once():
    labels = pd.Categorical([1, "1", " a, b ", "north\nwest"] * 2)
    context = inspect(pd.DataFrame({"category": labels}))
    for rendered in (context.to_markdown(include_values=True), context.to_context(include_values=True)):
        categories = next(line for line in rendered.splitlines() if "Categories (all 4):" in line)
        assert ': 1 (2), " a, b " (2), "1" (2)' in categories
        assert "north" in categories and "west" in categories
        assert "Local value samples:" not in rendered


def test_compact_context_omits_oversized_local_samples_before_truncating():
    ids = [f"id-{i}-" + "x" * 3000 for i in range(10)]
    context = inspect(pd.DataFrame({"customer_id": ids}))

    default_ctx = context.to_context(max_chars=1600)
    opt_in_ctx = context.to_context(max_chars=1600, include_values=True)

    assert len(default_ctx) <= 1600
    assert len(opt_in_ctx) <= 1600
    assert "[Context truncated.]" not in default_ctx
    assert "[Context truncated.]" not in opt_in_ctx
    assert "Local value samples:" not in default_ctx
    assert "Local value samples:" not in opt_in_ctx
    assert opt_in_ctx == default_ctx
    assert "RELATIONSHIPS" in opt_in_ctx
    assert "CARDINALITY" in opt_in_ctx

    over_budget = context.to_context(max_chars=250, include_values=True)
    assert len(over_budget) <= 250
    assert over_budget.endswith("[Context truncated.]")


def test_compact_context_includes_short_local_samples_when_budget_allows():
    ids = [f"id-{i}" for i in range(5)]
    context = inspect(pd.DataFrame({"customer_id": ids}))

    default_ctx = context.to_context(max_chars=1600)
    assert "Local value samples:" not in default_ctx

    with_samples = context.to_context(max_chars=1600, include_values=True)
    assert "[Context truncated.]" not in with_samples
    assert "Local value samples: " in with_samples
    assert "id-0 (1)" in with_samples

    exact_fit = context.to_context(max_chars=len(with_samples), include_values=True)
    assert exact_fit == with_samples
    assert len(exact_fit) <= len(with_samples)

    one_char_short = context.to_context(max_chars=len(with_samples) - 1, include_values=True)
    assert len(one_char_short) <= len(with_samples) - 1
    assert "[Context truncated.]" not in one_char_short
    assert "Local value samples:" not in one_char_short
    assert one_char_short == default_ctx


def test_compact_context_omits_oversized_sample_while_keeping_short_sample():
    context = inspect(
        pd.DataFrame(
            {
                "long_id": [f"long-{i}-" + "x" * 2000 for i in range(5)],
                "short_id": [f"s-{i}" for i in range(5)],
            }
        )
    )

    rendered = context.to_context(max_chars=2400, include_values=True)
    assert len(rendered) <= 2400
    assert "[Context truncated.]" not in rendered
    assert "long-0-" not in rendered
    assert "Local value samples: s-0 (1)" in rendered


@pytest.mark.parametrize(
    "invalid_max_chars",
    [
        "100",
        "200",
        True,
        False,
        np.bool_(True),
        100.5,
        100.0,
        float("nan"),
        float("inf"),
        float("-inf"),
        None,
    ],
)
def test_to_context_rejects_non_integer_max_chars(invalid_max_chars):
    context = inspect(pd.DataFrame({"region": ["east", "west", "east"]}))
    with pytest.raises(ValueError, match="max_chars must be an integer"):
        context.to_context(max_chars=invalid_max_chars)


@pytest.mark.parametrize("too_small", [99, 0, -1, np.int64(99)])
def test_to_context_rejects_max_chars_below_minimum(too_small):
    context = inspect(pd.DataFrame({"region": ["east", "west", "east"]}))
    with pytest.raises(ValueError, match="max_chars must be at least 100"):
        context.to_context(max_chars=too_small)


def test_to_context_accepts_minimum_and_numpy_integer_budgets():
    context = inspect(pd.DataFrame({"region": ["east", "west", "east"]}))

    at_minimum = context.to_context(max_chars=100)
    assert len(at_minimum) <= 100
    assert "DATASET" in at_minimum

    for numpy_budget, python_budget in (
        (np.int64(100), 100),
        (np.uint8(100), 100),
        (np.int32(500), 500),
        (np.int64(8000), 8000),
    ):
        assert context.to_context(max_chars=numpy_budget) == context.to_context(max_chars=python_budget)

def test_markdown_renders_empty_column_names_explicitly():
    context = inspect(pd.DataFrame({"": [1, 2, 3]}))
    markdown = context.to_markdown()

    # Empty names should have a readable Markdown-only representation.
    assert "### (empty)" in markdown
    assert "- **(empty)**: categorical dimension" in markdown

    # Original column names must remain unchanged.
    assert context.columns[0].name == ""
    assert context.get_column("") is not None

    # Structured exports must preserve the original empty name.
    exported = context.to_dict()
    assert exported["columns"][0]["name"] == ""
    assert json.loads(context.to_json())["columns"][0]["name"] == ""


def test_markdown_renders_empty_column_names_in_grain():
    frame = pd.DataFrame({
        "": ["A", "B", "C"],
        "region": ["East", "West", "North"],
    })
    context = inspect(frame)

    estimated_grain = replace(
        context.grain,
        status="estimated",
        columns=("",),
        confidence=0.9,
    )
    context = replace(context, grain=estimated_grain)

    markdown = context.to_markdown()

    assert "**(empty)** · candidate observation grain" in markdown


def test_summary_reports_estimated_grain_for_empty_column_name():
    context = inspect(pd.DataFrame({"": [1, 2, 3, 4]}))

    assert context.grain is not None
    assert context.grain.status == "estimated"
    assert context.grain.columns == ("",)
    assert context.get_column("").name == ""
    assert context.to_dict()["grain"]["columns"] == [""]
    assert f"Likely grain: (empty) (confidence {context.grain.confidence:.2f})." in context.summary()


def test_summary_preserves_custom_grain_label_for_named_columns():
    context = inspect(pd.DataFrame({
        "order_id": [1, 1, 2, 2],
        "line_id": [1, 2, 1, 2],
    }))
    grain = GrainContext(
        status="estimated",
        label="Order line",
        columns=("order_id", "line_id"),
        confidence=0.85,
    )

    summary = replace(context, grain=grain).summary()

    assert "Likely grain: Order line (confidence 0.85)." in summary
    assert "Likely grain: order_id + line_id" not in summary


@pytest.mark.parametrize("data", [
    {"": ["a", "b", "c", "d"]},
    {"": ["a", "a", "b", "b"], "region": ["e", "w", "e", "w"]},
], ids=["single", "composite"])
def test_summary_preserves_custom_grain_label_for_empty_column_names(data):
    context = inspect(pd.DataFrame(data))
    assert context.grain is not None
    assert "" in context.grain.columns

    summary = replace(context, grain=replace(context.grain, label="Order line")).summary()

    assert f"Likely grain: Order line (confidence {context.grain.confidence:.2f})." in summary
    assert "(empty)" not in summary


def test_summary_distinguishes_named_and_undetermined_grain():
    named = inspect(pd.DataFrame({"row_id": [10, 20, 30, 40]}))
    undetermined = inspect(pd.DataFrame({"region": ["east", "east", "west", "west"]}))

    assert "Likely grain: row_id (confidence " in named.summary()
    assert "Likely grain could not be determined confidently." in undetermined.summary()


def test_summary_reports_undetermined_grain_when_estimated_label_is_missing():
    context = inspect(pd.DataFrame({"row_id": [10, 20, 30, 40]}))
    assert context.grain is not None
    assert context.grain.status == "estimated"
    assert context.grain.columns == ("row_id",)
    context = replace(context, grain=replace(context.grain, label=None))

    summary = context.summary()
    assert "Likely grain could not be determined confidently." in summary
    assert "Likely grain:" not in summary


def test_markdown_renders_empty_column_names_in_relationships():
    frame = pd.DataFrame({
        "": ["A", "A", "B", "B"],
        "region": ["East", "East", "West", "West"],
        "amount": [10, 20, 30, 40],
    })
    context = inspect(frame)

    markdown = context.to_markdown()

    assert "- **(empty)** groups observations" in markdown
    assert "- **(empty) → region: one_to_one**" in markdown


def test_compact_context_renders_empty_column_name_in_single_grain():
    context = inspect(pd.DataFrame({"": [1, 2, 3, 4]}))

    assert context.grain is not None
    assert context.grain.status == "estimated"
    assert context.grain.columns == ("",)
    assert context.grain.label == ""

    rendered = context.to_context()
    lines = rendered.splitlines()
    grain_index = lines.index("GRAIN")
    assert lines[grain_index + 1] == (
        f"(empty) · candidate observation grain · {context.grain.confidence:.0%} confidence"
    )
    assert "Unknown · candidate observation grain" not in rendered
    assert "Unknown · insufficient evidence" not in rendered
    assert "- (empty): " in rendered
    assert "- (empty) appears to uniquely identify observations" in rendered
    assert "\n(empty)\n" in rendered
    assert "- :" not in rendered

    truncated = context.to_context(max_chars=180)
    assert len(truncated) <= 180
    assert truncated.endswith("[Context truncated.]")
    assert f"(empty) · candidate observation grain · {context.grain.confidence:.0%} confidence" in truncated
    col = context.get_column("")
    assert f"- (empty): {col.dtype}/{col.semantic.role}" in truncated

    assert col.name == ""
    exported = context.to_dict()
    assert exported["grain"]["columns"] == [""]
    assert exported["grain"]["label"] == ""
    assert exported["columns"][0]["name"] == ""
    assert json.loads(context.to_json()) == exported


@pytest.mark.parametrize("name", ["", " \t\n "], ids=["empty", "whitespace"])
def test_compact_context_preserves_custom_grain_label_for_blank_column_name(name):
    context = inspect(pd.DataFrame({name: ["a", "b", "c", "d"]}))
    assert context.grain is not None
    assert context.grain.columns == (name,)

    grain = replace(context.grain, label="  Order\nline\t ")
    rendered = replace(context, grain=grain).to_context()

    assert f"GRAIN\nOrder line · candidate observation grain · {grain.confidence:.0%} confidence" in rendered


def test_composite_empty_column_grain_renders_consistently_across_text_outputs():
    context = inspect(pd.DataFrame({
        "": ["a", "a", "b", "b"],
        "region": ["e", "w", "e", "w"],
    }))

    assert context.grain is not None
    assert context.grain.status == "estimated"
    assert context.grain.columns == ("", "region")
    assert context.grain.label == " + region"

    summary = context.summary()
    assert f"Likely grain: (empty) + region (confidence {context.grain.confidence:.2f})." in summary
    assert "Likely grain:  + region" not in summary

    rendered = context.to_context()
    lines = rendered.splitlines()
    grain_index = lines.index("GRAIN")
    assert lines[grain_index + 1] == (
        f"(empty) + region · candidate composite observation grain · {context.grain.confidence:.0%} confidence"
    )
    assert "- (empty): categorical dimension" in rendered
    assert "- (empty) + region jointly identify an observation" in rendered
    assert "- (empty) groups observations" in rendered
    assert "- (empty): 2 unique / 4 rows" in rendered
    assert "\n(empty)\n" in rendered
    assert "- :" not in rendered

    markdown = context.to_markdown()
    assert "**(empty) + region** · candidate observation grain" in markdown

    exported = context.to_dict()
    assert exported["grain"]["columns"] == ["", "region"]
    assert exported["grain"]["label"] == " + region"
    assert exported["columns"][0]["name"] == ""
    assert json.loads(context.to_json()) == exported


def test_compact_context_and_summary_distinguish_unnamed_grain_from_no_grain():
    unnamed_grain = inspect(pd.DataFrame({"": [1, 2, 3, 4]}))
    no_grain_empty_col = inspect(pd.DataFrame({"": ["a", "a", "b", "b"]}))
    no_grain_named_col = inspect(pd.DataFrame({"region": ["east", "east", "west", "west"]}))
    named_single = inspect(pd.DataFrame({"row_id": [10, 20, 30, 40]}))
    named_composite = inspect(pd.DataFrame({
        "store": ["a", "a", "b", "b"],
        "region": ["e", "w", "e", "w"],
    }))

    assert "GRAIN\n(empty) · candidate observation grain · 50% confidence" in unnamed_grain.to_context()
    assert "Likely grain: (empty) (confidence 0.50)." in unnamed_grain.summary()

    for undetermined in (no_grain_empty_col, no_grain_named_col):
        assert undetermined.grain is not None
        assert undetermined.grain.status == "undetermined"
        assert "GRAIN\nUnknown · insufficient evidence" in undetermined.to_context()
        assert "Likely grain could not be determined confidently." in undetermined.summary()
        assert "Likely grain:" not in undetermined.summary()
    assert "- (empty): categorical dimension" in no_grain_empty_col.to_context()
    assert "- :" not in no_grain_empty_col.to_context()

    assert "GRAIN\nrow_id · candidate observation grain · 50% confidence" in named_single.to_context()
    assert "Likely grain: row_id (confidence 0.50)." in named_single.summary()

    assert "GRAIN\nregion + store · candidate composite observation grain · 50% confidence" in named_composite.to_context()
    assert "Likely grain: region + store (confidence 0.50)." in named_composite.summary()


def test_compact_context_and_summary_handle_empty_and_whitespace_grain_edge_cases():
    base = inspect(pd.DataFrame({"": [1, 2, 3, 4], "region": ["e", "w", "e", "w"]}))
    assert base.grain is not None

    # Empty component in trailing position of a composite grain.
    trailing_empty = replace(
        base,
        grain=replace(base.grain, status="estimated", columns=("region", ""), label="region + "),
    )
    assert f"Likely grain: region + (empty) (confidence {base.grain.confidence:.2f})." in trailing_empty.summary()
    assert (
        f"GRAIN\nregion + (empty) · candidate composite observation grain · {base.grain.confidence:.0%} confidence"
        in trailing_empty.to_context()
    )

    # Estimated grain with no columns tuple still renders empty or missing labels cleanly.
    label_only_empty = replace(
        base,
        grain=replace(base.grain, status="estimated", columns=(), label=""),
    )
    assert f"Likely grain: (empty) (confidence {base.grain.confidence:.2f})." in label_only_empty.summary()
    assert (
        f"GRAIN\n(empty) · candidate observation grain · {base.grain.confidence:.0%} confidence"
        in label_only_empty.to_context()
    )

    label_only_missing = replace(
        base,
        grain=replace(base.grain, status="estimated", columns=(), label=None),
    )
    assert "Likely grain could not be determined confidently." in label_only_missing.summary()
    assert (
        f"GRAIN\nUnknown · candidate observation grain · {base.grain.confidence:.0%} confidence"
        in label_only_missing.to_context()
    )

    # Whitespace-only column names collapse to (empty) in compact context without losing raw names.
    whitespace = inspect(pd.DataFrame({"   ": [1, 2, 3, 4]}))
    assert whitespace.grain is not None
    assert whitespace.grain.status == "estimated"
    assert whitespace.grain.columns == ("   ",)
    whitespace_ctx = whitespace.to_context()
    assert (
        f"GRAIN\n(empty) · candidate observation grain · {whitespace.grain.confidence:.0%} confidence"
        in whitespace_ctx
    )
    assert "- :" not in whitespace_ctx
    assert whitespace.get_column("   ").name == "   "
    assert whitespace.to_dict()["grain"]["columns"] == ["   "]

    # High-missingness warnings on an empty column name also render visibly in compact context.
    missing_empty = inspect(pd.DataFrame({"": ["a", "b", "c", None]}))
    assert "⚠ (empty) · 25% missing" in missing_empty.to_context()


def _frame_with_two_temporal_gaps(extra=None):
    import pandas as pd

    dates = pd.date_range("2026-01-01", periods=12, freq="D")
    observed = dates[[i for i in range(12) if i not in (3, 7)]]
    data = {"observed_at": observed}
    if extra:
        data.update(extra)
    return pd.DataFrame(data)


def test_compact_context_keeps_separate_temporal_gaps_visible():
    context = inspect(_frame_with_two_temporal_gaps())

    assert len([w for w in context.warnings if w.code == "potential_temporal_gap"]) == 2
    assert context.to_context().count("has a possible temporal gap") == 2


def test_compact_context_still_shows_an_ordinary_warning_once():
    amount = [-1.0, 2, 3, -4, 5, 6, 7, 8, 9, 10]
    context = inspect(_frame_with_two_temporal_gaps({"amount": amount}))
    warning = next(w for w in context.warnings if w.code == "negative_measure_values")

    assert context.to_context().count(warning.message) == 1


def test_compact_context_does_not_expose_temporal_gap_dates():
    rendered = inspect(_frame_with_two_temporal_gaps()).to_context()

    assert "2026-01-04" not in rendered
    assert "2026-01-08" not in rendered


def test_truncated_context_keeps_separate_temporal_gaps_visible():
    context = inspect(_frame_with_two_temporal_gaps())

    rendered = context.to_context(max_chars=700)

    assert len(rendered) <= 700
    assert rendered.count("has a possible temporal gap") == 2


def test_summary_lists_each_separate_temporal_gap():
    summary = inspect(_frame_with_two_temporal_gaps()).summary()

    assert "2 analytical warning(s) detected." in summary
    assert summary.count("has a possible temporal gap") == 2


def _strict_json_loads(payload: str):
    def reject_constant(constant: str):
        raise AssertionError(f"Nonstandard JSON constant emitted: {constant}")

    return json.loads(payload, parse_constant=reject_constant)


@pytest.mark.parametrize(
    ("sample", "expected"),
    [
        ([np.array([42, 43]), np.array([42])], [[42, 43], [42]]),
        (np.array([], dtype=float), []),
        (np.array([np.nan, np.inf, -np.inf, 1.5]), [None, None, None, 1.5]),
        (np.array([2**64 - 1], dtype=np.uint64), [2**64 - 1]),
        (np.array([1.25], dtype=np.longdouble), [1.25]),
        ([np.int64(42), np.float64(1.5), np.array(7)], [42, 1.5, 7]),
    ],
    ids=["nested-vectors", "empty", "non-finite", "uint64", "longdouble", "scalars"],
)
def test_structured_samples_preserve_numeric_vector_shape(sample, expected):
    context = inspect(pd.DataFrame({"payload": [sample]}))

    exported = context.to_dict(include_values=True)
    assert exported["columns"][0]["statistics"]["top_values"] == [[expected, 1]]
    assert _strict_json_loads(context.to_json(include_values=True)) == exported
    assert context.to_dict()["columns"][0]["statistics"]["top_values"] == []
    assert _strict_json_loads(context.to_json()) == context.to_dict()


@pytest.mark.parametrize("sample,expected", [
    ([np.array([[1, 2], [3, 4]]), np.array([[7]])], [[[1, 2], [3, 4]], [[7]]]),
    (np.array([[np.nan, np.inf], [-np.inf, 1.5]]), [[None, None], [None, 1.5]]),
    (np.empty((2, 0), dtype=float), [[], []]),
    (np.array([[2**64 - 1]], dtype=np.uint64), [[2**64 - 1]]),
])
def test_structured_samples_preserve_numeric_matrix_shape(sample, expected):
    context = inspect(pd.DataFrame({"payload": [sample]}))
    exported = context.to_dict(include_values=True)
    assert exported["columns"][0]["statistics"]["top_values"] == [[expected, 1]]
    assert _strict_json_loads(context.to_json(include_values=True)) == exported
    assert context.to_dict()["columns"][0]["statistics"]["top_values"] == []
    assert _strict_json_loads(context.to_json()) == context.to_dict()


def test_structured_exports_handle_numpy_longdouble_index_name():
    index = pd.Index(["a", "b", "c"], name=np.longdouble("1.25"))
    context = inspect(pd.DataFrame({"amount": [1, 2, 3]}, index=index))

    exported = context.to_dict()
    encoded = context.to_json()

    assert exported["profile"]["index"]["names"] == [1.25]
    assert type(exported["profile"]["index"]["names"][0]) is float
    assert _strict_json_loads(encoded) == exported


@pytest.mark.parametrize(
    "raw_value",
    [
        np.longdouble("nan"),
        np.longdouble("inf"),
        np.longdouble("-inf"),
    ],
)
def test_structured_exports_normalize_non_finite_longdouble_to_none(raw_value):
    index = pd.Index(["a", "b", "c"], name=raw_value)
    context = inspect(pd.DataFrame({"amount": [1, 2, 3]}, index=index))

    exported = context.to_dict()
    encoded = context.to_json()

    assert exported["profile"]["index"]["names"] == [None]
    assert _strict_json_loads(encoded) == exported


def test_normalize_maps_out_of_range_extended_floats_to_none():
    class OverflowingExtendedFloat(Real):
        def item(self):
            return self

        def __float__(self):
            raise OverflowError("extended float outside float64 range")

        def __abs__(self): return self
        def __add__(self, other): return NotImplemented
        def __ceil__(self): return 0
        def __eq__(self, other): return self is other
        def __floor__(self): return 0
        def __floordiv__(self, other): return NotImplemented
        def __le__(self, other): return NotImplemented
        def __lt__(self, other): return NotImplemented
        def __mod__(self, other): return NotImplemented
        def __mul__(self, other): return NotImplemented
        def __neg__(self): return self
        def __pos__(self): return self
        def __pow__(self, other): return NotImplemented
        def __radd__(self, other): return NotImplemented
        def __rfloordiv__(self, other): return NotImplemented
        def __rmod__(self, other): return NotImplemented
        def __rmul__(self, other): return NotImplemented
        def __round__(self, ndigits=None): return 0
        def __rpow__(self, other): return NotImplemented
        def __rtruediv__(self, other): return NotImplemented
        def __truediv__(self, other): return NotImplemented
        def __trunc__(self): return 0

    assert _normalize(OverflowingExtendedFloat()) is None
    if np.finfo(np.longdouble).maxexp > 1024:
        assert _normalize(np.longdouble("1e400")) is None
        assert _normalize(np.longdouble("-1e400")) is None


def test_normalize_preserves_standard_numpy_scalars_and_handles_clongdouble():
    assert _normalize(np.int64(7)) == 7
    assert type(_normalize(np.int64(7))) is int
    assert _normalize(np.uint8(3)) == 3
    assert type(_normalize(np.uint8(3))) is int
    assert _normalize(np.float32(1.5)) == 1.5
    assert type(_normalize(np.float32(1.5))) is float
    assert _normalize(np.float64(2.5)) == 2.5
    assert type(_normalize(np.float64(2.5))) is float
    assert _normalize(np.float64("nan")) is None
    assert _normalize(np.float64("inf")) is None
    assert _normalize(np.bool_(True)) is True
    assert type(_normalize(np.bool_(True))) is bool
    assert _normalize(np.clongdouble(1 + 2j)) == str(np.clongdouble(1 + 2j))


def test_numpy_datetime_samples_keep_nanosecond_precision():
    from datetime import datetime

    import pandas as pd

    samples = [
        np.datetime64("2025-01-02T03:04:05.123456789", "ns"),
        np.datetime64("2025-01-02T03:04:05", "us"),
    ]
    context = inspect(pd.DataFrame({"samples": [[value] for value in samples]}))
    exported = context.to_dict(include_values=True)
    top_values = exported["columns"][0]["statistics"]["top_values"]
    values = [sample[0][0] for sample in top_values]
    assert values == [
        "2025-01-02T03:04:05.123456789",
        "2025-01-02T03:04:05",
    ]
    assert json.loads(context.to_json(include_values=True)) == exported
    assert _normalize(datetime(2025, 1, 2, 3, 4, 5)) == "2025-01-02T03:04:05"
    assert _normalize(pd.Timestamp("2025-01-02T03:04:05.123456789")) == "2025-01-02T03:04:05.123456789"
    assert _normalize(np.int64(7)) == 7
    for default in (context.to_dict(), json.loads(context.to_json())):
        assert default["columns"][0]["statistics"]["top_values"] == []


def test_numpy_datetime_nat_serializes_as_none():
    assert _normalize(np.datetime64("NaT", "ns")) is None

def test_numpy_timedelta_samples_keep_nanosecond_precision():
    samples = [
        np.timedelta64(1251, "ns"),
        np.timedelta64(1251, "us"),
    ]
    context = inspect(pd.DataFrame({"samples": [[value] for value in samples]}))
    exported = context.to_dict(include_values=True)
    top_values = exported["columns"][0]["statistics"]["top_values"]
    values = [sample[0][0] for sample in top_values]
    assert values == ["PT0.000001251S", "PT0.001251S"]
    assert json.loads(context.to_json(include_values=True)) == exported
    assert _normalize(np.timedelta64("NaT", "ns")) is None
    assert _normalize(np.int64(7)) == 7
    for default in (context.to_dict(), json.loads(context.to_json())):
        assert default["columns"][0]["statistics"]["top_values"] == []


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (np.timedelta64(1_000_000, "D"), "PT86400000000S"),
        (np.timedelta64(-10_000_000_000_001, "ms"), "-PT10000000000.001S"),
        (np.timedelta64(1_000_000, "3D"), "PT259200000000S"),
    ],
    ids=["days", "negative-fraction", "multiple-day-unit"],
)
def test_numpy_timedelta_samples_outside_nanosecond_range(value, expected):
    context = inspect(pd.DataFrame({"samples": [[value]]}))

    exported = context.to_dict(include_values=True)
    assert exported["columns"][0]["statistics"]["top_values"] == [[[expected], 1]]
    assert json.loads(context.to_json(include_values=True)) == exported


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (np.timedelta64(1, "Y"), "P1Y"),
        (np.timedelta64(-2, "M"), "-P2M"),
        (np.timedelta64(3, "2M"), "P6M"),
        (np.timedelta64(0, "M"), "P0M"),
    ],
    ids=["years", "negative-months", "compound-months", "zero-months"],
)
def test_numpy_timedelta_samples_keep_calendar_units(value, expected):
    context = inspect(pd.DataFrame({"samples": [[value]]}))

    exported = context.to_dict(include_values=True)
    assert exported["columns"][0]["statistics"]["top_values"] == [[[expected], 1]]
    assert json.loads(context.to_json(include_values=True)) == exported
    assert context.to_dict()["columns"][0]["statistics"]["top_values"] == []


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (np.timedelta64(1, "ps"), "PT0.000000000001S"),
        (np.timedelta64(-1001, "fs"), "-PT0.000000000001001S"),
        (np.timedelta64(3, "as"), "PT0.000000000000000003S"),
        (np.timedelta64(2, "125ps"), "PT0.00000000025S"),
        (np.timedelta64(1_000_000_000_001, "ps"), "PT1.000000000001S"),
    ],
    ids=["picoseconds", "negative-femtoseconds", "attoseconds", "compound-unit", "whole-seconds"],
)
def test_numpy_timedelta_samples_keep_subnanosecond_precision(value, expected):
    context = inspect(pd.DataFrame({"samples": [[value]]}))

    exported = context.to_dict(include_values=True)
    assert exported["columns"][0]["statistics"]["top_values"] == [[[expected], 1]]
    assert json.loads(context.to_json(include_values=True)) == exported
    assert context.to_dict()["columns"][0]["statistics"]["top_values"] == []


def test_structured_samples_preserve_temporal_array_scalars():
    frame = pd.DataFrame({
        "ts": [[np.array([np.datetime64("2025-01-02T03:04:05.123456789", "ns")])]],
        "nat": [[np.array([np.datetime64("NaT", "ns")])]],
        "dur": [[np.array([np.timedelta64(1251, "ns")])]],
        "dur_nat": [[np.array([np.timedelta64("NaT", "ns")])]],
    })
    context = inspect(frame)

    expected_by_column = {
        "ts": [["2025-01-02T03:04:05.123456789"]],
        "nat": [[None]],
        "dur": [["PT0.000001251S"]],
        "dur_nat": [[None]],
    }
    exported = context.to_dict(include_values=True)
    by_name = {column["name"]: column for column in exported["columns"]}
    for name, expected in expected_by_column.items():
        assert by_name[name]["statistics"]["top_values"] == [[expected, 1]]
        if by_name[name]["categories"] is not None:
            assert by_name[name]["categories"]["values"] == [[expected, 1]]
    assert _strict_json_loads(context.to_json(include_values=True)) == exported

    default_dict = context.to_dict()
    for column in default_dict["columns"]:
        assert column["statistics"]["top_values"] == []
        if column["categories"] is not None:
            assert column["categories"]["values"] == []
    assert _strict_json_loads(context.to_json()) == default_dict
    assert "2025-01-02T03:04:05.123456789" not in context.to_markdown()
    assert "2025-01-02T03:04:05.123456789" not in context.to_context()
    assert context.to_markdown(include_values=True)
    assert context.to_context(include_values=True)
    assert context.summary()


def _temporal_array_string_case(array, case_id):
    # Match NumPy's own formatting, including spacing and empty dimensions.
    return pytest.param([array], [str(array)], id=case_id)


@pytest.mark.parametrize(
    ("sample", "expected"),
    [
        pytest.param(
            [np.array(np.datetime64("2025-01-02T03:04:05.123456789", "ns"))],
            ["2025-01-02T03:04:05.123456789"],
            id="0d-datetime-ns",
        ),
        pytest.param(
            [np.array(np.datetime64("2025-01-02T03:04:05", "us"))],
            ["2025-01-02T03:04:05"],
            id="0d-datetime-us",
        ),
        pytest.param(
            [np.array(np.datetime64("NaT", "ns"))],
            [None],
            id="0d-datetime-nat",
        ),
        pytest.param(
            [np.array(np.datetime64("NaT", "us"))],
            [None],
            id="0d-datetime-nat-us",
        ),
        pytest.param(
            [np.array(np.timedelta64(1251, "ns"))],
            ["PT0.000001251S"],
            id="0d-timedelta-ns",
        ),
        pytest.param(
            [np.array(np.timedelta64(1251, "us"))],
            ["PT0.001251S"],
            id="0d-timedelta-us",
        ),
        pytest.param(
            [np.array(np.timedelta64("NaT", "ns"))],
            [None],
            id="0d-timedelta-nat",
        ),
        pytest.param(
            [np.array(np.timedelta64("NaT", "ps"))],
            [None],
            id="0d-timedelta-nat-ps",
        ),
        pytest.param(
            [np.array(np.timedelta64(1, "ps"))],
            ["PT0.000000000001S"],
            id="0d-timedelta-ps",
        ),
        pytest.param(
            [np.array(np.timedelta64(1_000_000, "D"))],
            ["PT86400000000S"],
            id="0d-timedelta-days",
        ),
        pytest.param(
            np.array([np.datetime64("2025-01-02T03:04:05.123456789", "ns")]),
            ["2025-01-02T03:04:05.123456789"],
            id="direct-1d-size1-datetime-ns",
        ),
        pytest.param(
            np.array([np.timedelta64(1251, "ns")]),
            ["PT0.000001251S"],
            id="direct-1d-size1-timedelta-ns",
        ),
        _temporal_array_string_case(
            np.array(["2025-01-02T03:04:05.123456789", "NaT"], dtype="datetime64[ns]"),
            "1d-multi-datetime",
        ),
        _temporal_array_string_case(
            np.array([], dtype="datetime64[ns]"),
            "1d-empty-datetime",
        ),
        pytest.param(
            [np.array([[np.datetime64("2025-01-02T03:04:05.123456789", "ns")]])],
            [[["2025-01-02T03:04:05.123456789"]]],
            id="2d-size1-datetime-ns",
        ),
        _temporal_array_string_case(
            np.array([[np.timedelta64(1251, "ns"), np.timedelta64("NaT", "ns")]]),
            "2d-multi-timedelta-ns",
        ),
        _temporal_array_string_case(
            np.empty((2, 0), dtype="timedelta64[ns]"),
            "2d-empty-timedelta",
        ),
        pytest.param(
            [np.array([[[np.datetime64("2025-01-02T03:04:05.123456789", "ns")]]])],
            ["2025-01-02T03:04:05.123456789"],
            id="3d-size1-datetime-ns",
        ),
        pytest.param(
            [np.array([[[np.timedelta64("NaT", "ns")]]])],
            [None],
            id="3d-size1-timedelta-nat",
        ),
    ],
)
def test_structured_samples_preserve_temporal_array_shapes_and_precision(sample, expected):
    context = inspect(pd.DataFrame({"payload": [sample]}))

    exported = context.to_dict(include_values=True)
    assert exported["columns"][0]["statistics"]["top_values"] == [[expected, 1]]
    assert _strict_json_loads(context.to_json(include_values=True)) == exported
    assert context.to_dict()["columns"][0]["statistics"]["top_values"] == []
    assert _strict_json_loads(context.to_json()) == context.to_dict()


def test_normalize_keeps_other_array_types_unchanged():
    three_d_multi = np.array([[[1, 2]]])
    three_d_temporal_multi = np.array(
        [[[np.datetime64("2025-01-02", "D"), np.datetime64("2025-01-03", "D")]]]
    )
    str_multi = np.array(["a", "b"])
    obj_multi = np.array([{"a": 1}, {"b": 2}], dtype=object)

    assert _normalize(np.array(7)) == 7
    assert _normalize(np.array([42])) == [42]
    assert _normalize(np.array([42, 43])) == [42, 43]
    assert _normalize(np.array([[7]])) == [[7]]
    assert _normalize(np.array([[[42]]])) == 42
    assert _normalize(three_d_multi) == str(three_d_multi)
    assert _normalize(three_d_temporal_multi) == str(three_d_temporal_multi)
    assert _normalize(np.array(["a"])) == "a"
    assert _normalize(str_multi) == str(str_multi)
    assert _normalize(np.array([b"a"])) == str(b"a")
    assert _normalize(np.array([{"a": 1}], dtype=object)) == {"a": 1}
    assert _normalize(obj_multi) == str(obj_multi)
    assert (
        _normalize(
            np.array([np.datetime64("2025-01-02T03:04:05.123456789", "ns")], dtype=object)
        )
        == "2025-01-02T03:04:05.123456789"
    )


def test_truncated_context_preserves_warnings_for_wide_schema():
    df = pd.DataFrame({f"feature_{i:02d}": [1, 1, 1, 1] for i in range(20)})
    df["revenue"] = [10.0, None, None, None]
    context = inspect(df)
    before_dict = context.to_dict()
    before_json = context.to_json()
    before_summary = context.summary()

    compact = context.to_context(max_chars=350)
    assert len(compact) <= 350
    assert compact.startswith("DATASET\n4 rows × 21 columns")
    assert compact.endswith("[Context truncated.]")
    assert "WARNINGS" in compact
    assert "revenue is missing 75.0% of its values." in compact
    assert "2 fully duplicated rows were observed." in compact

    at_minimum = context.to_context(max_chars=100)
    assert len(at_minimum) <= 100
    assert at_minimum.startswith("DATASET\n4 rows × 21 columns")
    assert at_minimum.endswith("[Context truncated.]")

    full = context.to_context(max_chars=20000)
    assert "[Context truncated.]" not in full
    assert "WARNINGS" in full
    assert "feature_19" in full
    assert "revenue" in full

    assert context.to_dict() == before_dict
    assert context.to_json() == before_json
    assert context.summary() == before_summary


def test_truncated_context_reserves_highest_priority_warnings_and_respects_no_warning_wide_schema():
    from oribi.models.evidence import Warning

    wide_no_warnings = inspect(pd.DataFrame({f"feature_{i:02d}": [1, 2, 3, 4] for i in range(20)}))
    assert not wide_no_warnings.warnings
    no_warning_compact = wide_no_warnings.to_context(max_chars=350)
    assert len(no_warning_compact) <= 350
    assert no_warning_compact.endswith("[Context truncated.]")
    assert "WARNINGS" not in no_warning_compact
    assert "COLUMNS" in no_warning_compact

    low_warning = Warning(
        "z_low",
        "low",
        "Low note",
        "low priority note with extra diagnostic context that also overflows tight budgets.",
    )
    medium_warning = Warning(
        "m_med",
        "medium",
        "Medium note",
        "medium priority note with extra diagnostic context that overflows tight budgets.",
    )
    high_warning = Warning("a_high", "high", "High note", "high priority note.")
    critical_warning = Warning("c_crit", "critical", "Critical note", "critical priority note.")
    prioritized_context = replace(
        wide_no_warnings,
        warnings=(low_warning, medium_warning, high_warning, critical_warning),
    )

    # At 165 chars only the top warning fits after header, marker, and grain;
    # optional schema rows must not crowd it out.
    one_warning_only = prioritized_context.to_context(max_chars=165)
    assert len(one_warning_only) <= 165
    assert "critical priority note." in one_warning_only
    assert "high priority note." not in one_warning_only
    assert "low priority note" not in one_warning_only
    assert "COLUMNS" not in one_warning_only

    # Exact-fit boundary checks that `<=` budgets allow the fitting warning and
    # the next schema row without exceeding max_chars.
    exact_warning_budget = len(one_warning_only)
    exact_warning_fit = prioritized_context.to_context(max_chars=exact_warning_budget)
    assert exact_warning_fit == one_warning_only
    assert len(exact_warning_fit) == exact_warning_budget

    # At 235 chars, critical + high warnings and a schema row fit while the
    # larger medium and low warnings overflow.
    two_warnings_and_cols = prioritized_context.to_context(max_chars=235)
    assert len(two_warnings_and_cols) <= 235
    assert "critical priority note." in two_warnings_and_cols
    assert "high priority note." in two_warnings_and_cols
    assert "medium priority note" not in two_warnings_and_cols
    assert "low priority note" not in two_warnings_and_cols
    assert "COLUMNS" in two_warnings_and_cols

    exact_mixed_fit = prioritized_context.to_context(max_chars=len(two_warnings_and_cols))
    assert exact_mixed_fit == two_warnings_and_cols
    assert len(exact_mixed_fit) == len(two_warnings_and_cols)

    # Non-warning sections still retain a shorter later row when an earlier row overflows.
    mixed_width_cols = inspect(pd.DataFrame({"a_" + "x" * 100: [1, 2, 3], "z_short": [1, 2, 3]}))
    mixed_width_compact = mixed_width_cols.to_context(max_chars=160)
    assert len(mixed_width_compact) <= 160
    assert "- z_short:" in mixed_width_compact


def test_truncated_context_skips_oversized_warning_and_keeps_fitting_warnings():
    from oribi.models.evidence import Warning

    wide_no_warnings = inspect(pd.DataFrame({f"feature_{i:02d}": [1, 2, 3, 4] for i in range(20)}))

    oversized_critical = Warning("z_crit", "critical", "Oversized", "C" * 1000)
    short_high = Warning("b_high", "high", "Short high", "short high warning.")
    short_medium = Warning("a_med", "medium", "Short medium", "short medium warning.")
    context = replace(
        wide_no_warnings,
        warnings=(short_medium, oversized_critical, short_high),
    )

    # Even when the 1000-character critical warning overflows at 160 chars, the
    # short high-priority warning still fits and is not crowded out by columns.
    tight = context.to_context(max_chars=160)
    assert len(tight) <= 160
    assert tight.startswith("DATASET\n4 rows × 20 columns")
    assert tight.endswith("[Context truncated.]")
    assert "WARNINGS" in tight
    assert "short high warning." in tight
    assert "short medium warning." not in tight
    assert "COLUMNS" not in tight

    # At 350 chars both fitting warnings survive in priority order after skipping
    # the oversized critical warning.
    wider = context.to_context(max_chars=350)
    assert len(wider) <= 350
    assert wider.startswith("DATASET\n4 rows × 20 columns")
    assert wider.endswith("[Context truncated.]")
    assert "WARNINGS" in wider
    assert wider.index("short high warning.") < wider.index("short medium warning.")
    assert "C" * 50 not in wider
    assert "COLUMNS" in wider


def _markdown_metric_sql(markdown: str, metric_name: str) -> str:
    """Read back the SQL that the Markdown report shows for one metric (#236)."""
    lines = markdown.splitlines()
    index = next(i for i, line in enumerate(lines) if f"({metric_name} · " in line)
    head = lines[index].split("confidence): ", 1)[1] if "confidence): " in lines[index] else ""
    if head.startswith("`"):
        fence = head[: len(head) - len(head.lstrip("`"))]
        assert head.endswith(fence)
        code = head[len(fence) : -len(fence)]
        if code.startswith(" ") and code.endswith(" ") and code.strip():
            code = code[1:-1]
        return code
    assert lines[index].endswith("confidence):"), lines[index]
    opening = lines[index + 1]
    assert opening.startswith("  ```") and opening.endswith("sql")
    fence = opening.strip()[: -len("sql")]
    body = []
    for line in lines[index + 2 :]:
        if line == f"  {fence}":
            return "\n".join(body)
        assert line.startswith("  ")
        body.append(line[2:])
    raise AssertionError("unterminated SQL fence")


def _run_metric_sql(frame: pd.DataFrame, sql: str) -> float:
    with closing(sqlite3.connect(":memory:")) as db:
        frame.to_sql("dataset", db, index=False)
        return float(db.execute(f"SELECT {sql} FROM dataset").fetchone()[0])


def test_markdown_keeps_a_newline_inside_a_quoted_sql_identifier():
    name = "net\namount"
    frame = pd.DataFrame({name: [1.5, 2.5, 3.5], "net amount": [10.5, 20.5, 30.5]})
    context = inspect(frame)
    markdown = context.to_markdown()
    newline_metric = next(m for m in context.metrics if m.columns == (name,))
    spaced_metric = next(m for m in context.metrics if m.columns == ("net amount",))

    shown = _markdown_metric_sql(markdown, newline_metric.name)
    assert shown == newline_metric.sql == 'SUM("net\namount")'
    assert _run_metric_sql(frame, shown) == pytest.approx(7.5)
    metric_line = next(line for line in markdown.splitlines() if f"({newline_metric.name} · " in line)
    assert 'SUM("net amount")' not in metric_line

    shown_spaced = _markdown_metric_sql(markdown, spaced_metric.name)
    assert shown_spaced == 'SUM("net amount")'
    assert _run_metric_sql(frame, shown_spaced) == pytest.approx(61.5)


@pytest.mark.parametrize(
    ("name", "expected_sql"),
    [
        ("amount", "SUM(amount)"),
        ('say "hi"', 'SUM("say ""hi""")'),
        ("a`b", 'SUM("a`b")'),
        ("`tick", 'SUM("`tick")'),
        ("blank\n\nline", 'SUM("blank\n\nline")'),
        ("  lead\n``` x", 'SUM("  lead\n``` x")'),
    ],
    ids=["ordinary", "embedded-quote", "backtick", "leading-backtick", "blank-line", "fence-like-line"],
)
def test_markdown_shows_metric_sql_verbatim(name, expected_sql):
    frame = pd.DataFrame({name: [1.5, 2.5, 3.5], "other": [1, 2, 3]})
    frame.attrs["oribi_measure_additivity"] = {name: "additive"}
    context = inspect(frame)
    metric = next(m for m in context.metrics if m.columns == (name,))
    assert metric.sql == expected_sql

    shown = _markdown_metric_sql(context.to_markdown(), metric.name)
    assert shown == expected_sql
    assert _run_metric_sql(frame, shown) == pytest.approx(7.5)


def test_markdown_ordinary_metric_formula_stays_on_one_line():
    frame = pd.DataFrame({"order_id": [1, 2, 3], "amount": [1.5, 2.5, 3.5]})
    markdown = inspect(frame).to_markdown()
    assert "confidence): `SUM(amount)`" in markdown
    assert "confidence): `COUNT(DISTINCT order_id)`" in markdown


def test_markdown_points_to_canonical_sql_when_it_cannot_show_it_verbatim():
    # Markdown turns a carriage return into an ordinary line break, which would change the identifier.
    name = "net\ramount"
    frame = pd.DataFrame({name: [1.5, 2.5, 3.5], "net amount": [10.5, 20.5, 30.5]})
    context = inspect(frame)
    metric = next(m for m in context.metrics if m.columns == (name,))
    metric_line = next(line for line in context.to_markdown().splitlines() if f"({metric.name} · " in line)
    assert "SQL not shown" in metric_line and "DatasetContext.metrics" in metric_line
    assert "SUM(" not in metric_line


@dataclass(frozen=True)
class _RequiredTag:
    key: int


@dataclass
class _DefaultTag:
    key: int = 1


@dataclass
class _ItemFieldTag:
    item: type = int


@dataclass
class _ItemMethodTag:
    @staticmethod
    def item():
        raise AssertionError("Exporting a dataclass type must not call item()")


@dataclass
class _FactoryTag:
    items: list[int] = field(default_factory=list)


@dataclass
class _EmptyTag:
    pass


@dataclass(slots=True)
class _SlottedTag:
    key: int


class _PlainTag:
    key: int


@dataclass(frozen=True)
class _TagEnvelope:
    label: str
    tag_type: type


@pytest.mark.parametrize(
    "tag_type",
    [
        pytest.param(_RequiredTag, id="required-field"),
        pytest.param(_DefaultTag, id="defaulted-field"),
        pytest.param(_ItemFieldTag, id="callable-item-field"),
        pytest.param(_ItemMethodTag, id="item-method-must-not-run"),
        pytest.param(_FactoryTag, id="default-factory"),
        pytest.param(_EmptyTag, id="empty-dataclass"),
        pytest.param(_SlottedTag, id="slotted-dataclass"),
        pytest.param(_PlainTag, id="plain-class-control"),
    ],
)
def test_structured_exports_stringify_dataclass_types_in_index_names(tag_type):
    index = pd.Index(["a", "b", "c"], name=tag_type)
    context = inspect(pd.DataFrame({"amount": [1, 2, 3]}, index=index))

    exported = context.to_dict()
    assert exported["profile"]["index"]["names"] == [str(tag_type)]
    assert type(exported["profile"]["index"]["names"][0]) is str
    assert json.loads(context.to_json()) == exported
    assert context.profile.index is not None
    assert context.profile.index.names == (tag_type,)


def test_structured_exports_stringify_dataclass_types_in_multiindex_names():
    index = pd.MultiIndex.from_tuples([("a", 1), ("b", 2)], names=[_RequiredTag, _DefaultTag])
    context = inspect(pd.DataFrame({"amount": [1, 2]}, index=index))

    exported = context.to_dict()
    assert exported["profile"]["index"]["names"] == [str(_RequiredTag), str(_DefaultTag)]
    assert json.loads(context.to_json()) == exported
    assert context.profile.index is not None
    assert context.profile.index.names == (_RequiredTag, _DefaultTag)


@pytest.mark.parametrize(
    ("sample", "expected"),
    [
        pytest.param(_RequiredTag, str(_RequiredTag), id="required-field"),
        pytest.param(_DefaultTag, str(_DefaultTag), id="defaulted-field"),
        pytest.param(_SlottedTag, str(_SlottedTag), id="slotted-dataclass"),
        pytest.param(
            [_RequiredTag, _DefaultTag],
            [str(_RequiredTag), str(_DefaultTag)],
            id="nested-list",
        ),
        pytest.param(
            {"required": _RequiredTag, "defaulted": _DefaultTag},
            {"required": str(_RequiredTag), "defaulted": str(_DefaultTag)},
            id="nested-mapping",
        ),
        pytest.param(_PlainTag, str(_PlainTag), id="plain-class-control"),
    ],
)
def test_structured_exports_stringify_dataclass_types_in_object_cells(sample, expected):
    context = inspect(pd.DataFrame({"kind": [sample]}))

    default_export = context.to_dict()
    default_json = context.to_json()
    assert default_export["columns"][0]["statistics"]["top_values"] == []
    # Arbitrary Python objects have unknown semantics and no category context.
    assert default_export["columns"][0]["categories"] is None
    assert json.loads(default_json) == default_export
    assert "_RequiredTag" not in default_json
    assert "_DefaultTag" not in default_json
    assert "_SlottedTag" not in default_json
    assert "_PlainTag" not in default_json

    opt_in_export = context.to_dict(include_values=True)
    assert opt_in_export["columns"][0]["statistics"]["top_values"] == [[expected, 1]]
    assert opt_in_export["columns"][0]["categories"] is None
    assert json.loads(context.to_json(include_values=True)) == opt_in_export


def test_structured_exports_still_expand_dataclass_instances():
    instance = _RequiredTag(key=7)
    index_context = inspect(
        pd.DataFrame({"amount": [1, 2, 3]}, index=pd.Index(["a", "b", "c"], name=instance))
    )
    index_exported = index_context.to_dict()
    assert index_exported["profile"]["index"]["names"] == [{"key": 7}]
    assert json.loads(index_context.to_json()) == index_exported

    cell_context = inspect(pd.DataFrame({"kind": [instance]}))
    assert cell_context.to_dict()["columns"][0]["statistics"]["top_values"] == []
    cell_opt_in = cell_context.to_dict(include_values=True)
    assert cell_opt_in["columns"][0]["statistics"]["top_values"] == [[{"key": 7}, 1]]
    assert cell_opt_in["columns"][0]["categories"] is None
    assert json.loads(cell_context.to_json(include_values=True)) == cell_opt_in

    categorical = inspect(pd.DataFrame({"kind": pd.Categorical([instance])}))
    assert categorical.to_dict()["columns"][0]["categories"]["values"] == []
    categorical_export = categorical.to_dict(include_values=True)
    assert categorical_export["columns"][0]["categories"]["values"] == [[{"key": 7}, 1]]
    assert json.loads(categorical.to_json(include_values=True)) == categorical_export

    envelope = _TagEnvelope(label="self", tag_type=_TagEnvelope)
    envelope_context = inspect(pd.DataFrame({"kind": [envelope]}))
    envelope_opt_in = envelope_context.to_dict(include_values=True)
    assert envelope_opt_in["columns"][0]["statistics"]["top_values"] == [
        [{"label": "self", "tag_type": str(_TagEnvelope)}, 1]
    ]
    assert json.loads(envelope_context.to_json(include_values=True)) == envelope_opt_in

    assert _normalize(_RequiredTag) == str(_RequiredTag)
    assert _normalize(instance) == {"key": 7}
