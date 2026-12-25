"""Keep display fields on one line without rewriting SQL or structured data."""

import json
from dataclasses import replace

import pandas as pd
import pytest

from oribi import Evidence, Warning, inspect

BREAKS = [
    pytest.param("\n", id="lf"),
    pytest.param("\r", id="cr"),
    pytest.param("\r\n", id="crlf"),
    pytest.param("\v", id="vertical-tab"),
    pytest.param("\f", id="form-feed"),
    pytest.param("\x1c", id="file-separator"),
    pytest.param("\x1d", id="group-separator"),
    pytest.param("\x1e", id="record-separator"),
    pytest.param("\x85", id="next-line"),
    pytest.param("\u2028", id="line-separator"),
    pytest.param("\u2029", id="paragraph-separator"),
]


@pytest.mark.parametrize("separator", BREAKS)
def test_index_name_cannot_start_a_new_section(separator):
    name = f"source{separator}WARNINGS"
    frame = pd.DataFrame({"x": [1, 2, 3]}, index=pd.Index([10, 11, 12], name=name))
    context = inspect(frame)

    compact = context.to_context()
    assert "Index (source WARNINGS): 3 unique" in compact
    assert name not in compact
    assert "source WARNINGS" in context.to_markdown()
    assert context.profile.index.names == (name,)
    assert context.to_dict()["profile"]["index"]["names"] == [name]
    assert json.loads(context.to_json())["profile"]["index"]["names"] == [name]


def test_multiindex_retains_unnamed_and_non_string_levels():
    index = pd.MultiIndex.from_tuples(
        [("e", 1, 2023), ("e", 2, 2024), ("w", 1, 2025)],
        names=["store\narea", None, 7],
    )
    context = inspect(pd.DataFrame({"units": [1, 2, 3]}, index=index))
    assert "Index (store area, level 1, 7):" in context.to_context()
    assert context.profile.index.names == ("store\narea", None, 7)


@pytest.mark.parametrize("separator", BREAKS)
def test_grain_label_cannot_split_summary(separator):
    name = f"order{separator}id"
    context = inspect(pd.DataFrame({name: ["o1", "o2", "o3", "o4"]}))
    summary = context.summary()
    assert len(summary.splitlines()) == 1
    assert "Likely grain: order id " in summary
    assert context.grain.label == name
    assert context.to_dict()["grain"]["label"] == name


def test_custom_label_preserves_spacing_away_from_line_breaks():
    context = inspect(pd.DataFrame({"order_id": [1, 2, 3]}))
    custom = "Order  line   \r\n    per  day"
    context = replace(context, grain=replace(context.grain, label=custom))
    assert "Likely grain: Order  line per  day " in context.summary()
    assert context.grain.label == custom


def test_unverified_key_evidence_does_not_add_a_grain_line():
    context = inspect(pd.DataFrame({"order_id": [1, 2, 3]}))
    evidence = Evidence("unverified_named_key", "Review order\nkey")
    context = replace(context, grain=replace(context.grain, evidence=(evidence,)))
    for budget in (300, 8000):
        compact = context.to_context(max_chars=budget)
        assert "Review order key" in compact.splitlines()
        assert len(compact) <= budget
    assert context.to_dict()["grain"]["evidence"][0]["statement"] == "Review order\nkey"


@pytest.mark.parametrize("budget", [300, 8000])
def test_column_warning_uses_the_same_display_label_in_both_budget_paths(budget):
    name = "net\namount"
    context = inspect(pd.DataFrame({name: [-1.0, 2.5, 3.4, 5.0]}))
    compact = context.to_context(max_chars=budget)
    warnings = [line for line in compact.splitlines() if line.startswith("⚠")]
    assert len(warnings) == 1
    assert "net amount" in warnings[0]
    assert len(compact) <= budget
    assert ("[Context truncated.]" in compact) == (budget == 300)
    assert name in context.warnings[0].message


def test_multiline_warning_with_shorter_display_fits_at_the_same_boundary():
    context = inspect(pd.DataFrame({"x": [1, 2, 3]}))
    warning = Warning("check", "medium", "Review", "Confirm order id")
    plain = replace(context, warnings=(warning,))
    wrapped = replace(context, warnings=(replace(warning, message="Confirm order  \r\n  id"),))
    for budget in range(100, 200):
        assert wrapped.to_context(max_chars=budget) == plain.to_context(max_chars=budget)


def test_wrapped_constancy_evidence_stays_with_its_cardinality():
    context = inspect(pd.DataFrame({"region": ["east"] * 4}))
    column = context.get_column("region")
    evidence = replace(column.cardinality.constancy, statement="Constant across\nall rows")
    card = replace(column.cardinality, constancy=evidence)
    context = replace(context, columns=(replace(column, cardinality=card),))

    report = context.to_context()
    cardinality = report.split("CARDINALITY\n", 1)[1].split("\n\n", 1)[0]
    assert len(cardinality.splitlines()) == 1
    assert "Constant across all rows" in cardinality
    local = context.to_dict()["columns"][0]["cardinality"]["constancy"]
    assert local["statement"] == evidence.statement


def test_relationship_evidence_stays_in_its_own_entry():
    context = inspect(pd.DataFrame({"revenue": [1.25, 4.5, 8.75, 12.5]}))
    column = context.columns[0]
    relation = next(r for r in column.relationships if r.kind == "measure_at_grain")
    detail = Evidence("detail", "Measured across\nall orders")
    relation = replace(relation, evidence=(detail,))
    context = replace(context, columns=(replace(column, relationships=(relation,)),))

    report = context.to_context()
    line = next(line for line in report.splitlines() if "quantitative measure" in line)
    assert "Measured across all orders" in line
    assert context.columns[0].relationships[0].evidence[0].statement == detail.statement


@pytest.mark.parametrize(
    ("separator", "escaped"),
    [
        ("\n", r"\n"),
        ("\r\n", r"\r\n"),
        ("\x85", r"\x85"),
        ("\u2028", r"\u2028"),
        ("\u2029", r"\u2029"),
    ],
)
def test_local_samples_show_line_breaks_without_creating_new_fields(separator, escaped):
    values = [f"first{separator}last{i}" for i in range(20)]
    context = inspect(pd.DataFrame({"note": values}))
    assert context.columns[0].categories is None
    compact = context.to_context(include_values=True)
    samples = next(line for line in compact.splitlines() if line.startswith("Local value samples:"))
    assert f"first{escaped}last0 (1)" in samples
    assert f"first{separator}last" not in compact
    assert "first" not in context.to_context()
    local = context.to_dict(include_values=True)["columns"][0]["statistics"]["top_values"]
    assert [values[0], 1] in local


def test_local_samples_use_the_escaped_length_for_budgeting():
    values = [f"first\u2028last{i}" for i in range(20)]
    context = inspect(pd.DataFrame({"note": values}))
    full = context.to_context(include_values=True)
    assert r"first\u2028last0" in full
    assert context.to_context(max_chars=len(full), include_values=True) == full
    limited = context.to_context(max_chars=len(full) - 1, include_values=True)
    assert len(limited) < len(full)
    assert "Local value samples:" not in limited


@pytest.mark.parametrize("separator", ["\x85", "\u2028", "\u2029"])
def test_category_labels_are_still_quoted_and_reversible(separator):
    value = f"east{separator}coast"
    context = inspect(pd.DataFrame({"region": [value, value, "west"]}))
    compact = context.to_context(include_values=True)
    line = next(line for line in compact.splitlines() if line.startswith("Categories (all"))
    encoded = line.split(": ", 1)[1]
    decoded, _ = json.JSONDecoder().raw_decode(encoded)
    assert decoded == value
    assert value not in compact
    assert "east" not in context.to_context()


def test_sql_identifiers_are_not_display_labels():
    name = "net\namount"
    frame = pd.DataFrame({name: [-1.0, 2.5, 3.4, 5.0], "net amount": [0.5, 2.0, 4.0, 8.0]})
    context = inspect(frame)
    sql = next(metric.sql for metric in context.metrics if metric.columns == (name,))
    assert sql == 'SUM("net\namount")'
    compact = context.to_context(max_chars=10_000)
    assert sql in compact
    assert name not in compact.split("METRICS\n", 1)[0]
    assert context.get_column(name).name == name
    assert name in json.loads(context.to_json())["warnings"][0]["message"]


def test_short_context_only_keeps_complete_sql_identifiers():
    name = "net\namount"
    context = inspect(pd.DataFrame({name: [-1.0, 2.5, 3.4, 5.0]}))
    sql = next(metric.sql for metric in context.metrics if metric.columns == (name,))
    full = context.to_context()
    for budget in (100, 160, 300, 600, 900, len(full) - 1, len(full)):
        compact = context.to_context(max_chars=budget)
        assert len(compact) <= budget
        if 'SUM("net' in compact:
            assert sql in compact
        assert name not in compact.replace(sql, "")


def test_literal_escape_sequences_are_distinct_from_real_breaks_in_samples():
    values = ["first\nlast", r"first\nlast", "east\u2028west", r"east\u2028west"]
    context = inspect(pd.DataFrame({"order_id": values}))
    compact = context.to_context(include_values=True)
    samples = next(line for line in compact.splitlines() if line.startswith("Local value samples:"))
    assert r"first\nlast (1)" in samples
    assert r"first\\nlast (1)" in samples
    assert r"east\u2028west (1)" in samples
    assert r"east\\u2028west (1)" in samples
    exported = context.to_dict(include_values=True)
    local = exported["columns"][0]["statistics"]["top_values"]
    assert {entry for entry, _ in local} == set(values)


def test_wrapped_temporal_basis_does_not_create_an_extra_role():
    context = inspect(pd.DataFrame({"timestamp": pd.date_range("2026-01-01", periods=4)}))
    column = context.columns[0]
    basis = Evidence("temporal_object_values", "Observed dates\nacross rows")
    semantic = replace(column.semantic, evidence=(basis,))
    context = replace(context, columns=(replace(column, semantic=semantic),))
    compact = context.to_context()
    roles = compact.split("COLUMN ROLES\n", 1)[1].split("\n\n", 1)[0]
    assert len(roles.splitlines()) == 1
    assert "Observed dates across rows" in roles
    assert context.columns[0].semantic.evidence[0].statement == basis.statement


def test_metric_display_name_and_sql_use_separate_whitespace_rules():
    context = inspect(pd.DataFrame({"net\namount": [1.0, 2.0, 4.5]}))
    metric = next(metric for metric in context.metrics if metric.columns == ("net\namount",))
    custom = replace(metric, name="total\namount")
    context = replace(context, metrics=(custom,))

    report = context.to_context()
    assert "- total amount (" in report
    assert 'SUM("net\namount")' in report
    exported = context.to_dict()["metrics"][0]
    assert exported["name"] == "total\namount"
    assert exported["sql"] == metric.sql


def test_embedded_array_breaks_cannot_create_another_sample_line():
    import numpy as np

    sample = np.array([[1, 2], [3, 4]])
    context = inspect(pd.DataFrame({"embedding": [sample]}))
    compact = context.to_context(include_values=True)
    samples = next(line for line in compact.splitlines() if line.startswith("Local value samples:"))
    assert r"[[1 2]\n [3 4]] (1)" in samples
    assert str(sample) not in compact
    exported = context.to_dict(include_values=True)
    assert exported["columns"][0]["statistics"]["top_values"] == [[sample.tolist(), 1]]


@pytest.mark.parametrize("name", ["A  B", "東京  市", "café  region", "field\tname"])
def test_unwrapped_index_name_keeps_horizontal_whitespace(name):
    frame = pd.DataFrame({"x": [1, 2, 3]}, index=pd.Index([7, 8, 9], name=name))
    context = inspect(frame)
    assert f"Index ({name}):" in context.to_context()
    assert f"DataFrame index ({name}):" in context.to_markdown()
    assert context.to_dict()["profile"]["index"]["names"] == [name]


def test_wrapped_index_is_counted_before_optional_sections_are_budgeted():
    frame = pd.DataFrame({"x": [1, 2, 3]}, index=pd.Index([7, 8, 9], name="area code"))
    plain = inspect(frame)
    wrapped = inspect(frame.rename_axis("area  \r\n  code"))
    full = plain.to_context()
    assert wrapped.to_context(max_chars=len(full)) == full
    for budget in (100, 250, 400, len(full) - 1):
        assert wrapped.to_context(max_chars=budget) == plain.to_context(max_chars=budget)
