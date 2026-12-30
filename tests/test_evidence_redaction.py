"""Exercise evidence redaction across the public structured export boundary."""

import json
from dataclasses import dataclass, replace
from datetime import date

import numpy as np
import pandas as pd
import pytest

from oribi import Evidence, Warning, inspect


def _with_evidence(details, *, kind=Evidence):
    evidence = kind("custom", "Summary", details)
    warning = Warning("example", "low", "Example", "No raw values", evidence=(evidence,))
    return replace(inspect(pd.DataFrame({"x": [1, 2, 3]})), warnings=(warning,))


def _details(report):
    return report["warnings"][0]["evidence"][0]["details"]


def _assert_details(context, default, local):
    # Changing export policy between calls must not modify the source evidence.
    for opt_in, expected in [(False, default), (True, local), (False, default)]:
        report = context.to_dict(include_values=opt_in)
        assert _details(report) == expected
        assert json.loads(context.to_json(include_values=opt_in)) == report


@pytest.mark.parametrize(
    "nested",
    [
        [["private"]],
        [[1, 2], [3, "private"]],
        (((1, "private"),),),
        [None, (1, [False, ["private"]])],
        [("private",), {"count": 7}],
    ],
)
def test_nested_text_removes_whole_sequence_without_shifting_positions(nested):
    context = _with_evidence({"pairs": nested, "total": 8})
    _assert_details(context, {"total": 8}, {"pairs": json.loads(json.dumps(nested)), "total": 8})


def test_mapping_is_a_redaction_boundary_inside_a_sequence():
    context = _with_evidence({
        "groups": [
            {"key": "private", "counts": [[1, 3], [2, 4]]},
            {"key": "private", "labels": [["private"]], "count": 8},
        ]
    })
    _assert_details(
        context,
        {"groups": [{"counts": [[1, 3], [2, 4]]}, {"count": 8}]},
        {"groups": [
            {"key": "private", "counts": [[1, 3], [2, 4]]},
            {"key": "private", "labels": [["private"]], "count": 8},
        ]},
    )


def test_nested_mapping_loses_only_its_own_text_entries():
    context = _with_evidence({
        "metadata": {
            "pairs": [["private", 1], ["private", 2]],
            "coverage": [[1, 2], [2, 3]],
            "extra": {"labels": [[["private"]]], "observations": 4},
        },
    })
    _assert_details(
        context,
        {"metadata": {"coverage": [[1, 2], [2, 3]], "extra": {"observations": 4}}},
        {"metadata": {
            "pairs": [["private", 1], ["private", 2]],
            "coverage": [[1, 2], [2, 3]],
            "extra": {"labels": [[["private"]]], "observations": 4},
        }},
    )


@pytest.mark.parametrize(
    ("value", "serialized"),
    [
        (np.array("private"), "private"),
        (np.array(["private"]), "private"),
        (np.str_("private"), "private"),
        (np.array([["private", "another"]]), str(np.array([["private", "another"]]))),
        (date(2020, 1, 2), "2020-01-02"),
        (np.datetime64("2020-01-02"), "2020-01-02"),
        (np.timedelta64(7, "s"), "PT7S"),
        (b"private", "b'private'"),
    ],
)
def test_string_values_created_during_normalization_are_redacted(value, serialized):
    context = _with_evidence({"label": value, "mixed": [[1, value]], "count": 2})
    _assert_details(context, {"count": 2}, {"label": serialized, "mixed": [[1, serialized]], "count": 2})


@pytest.mark.parametrize(
    ("value", "serialized"),
    [
        (np.array([[1, 2], [3, 4]]), [[1, 2], [3, 4]]),
        ([(1, True), (2, False)], [[1, True], [2, False]]),
        ([[], [], [None]], [[], [], [None]]),
        ((np.float64(0.5), np.nan, pd.NA, pd.NaT), [0.5, None, None, None]),
        ({1: 2, 3: 4}, {"1": 2, "3": 4}),
    ],
)
def test_numeric_and_missing_evidence_keeps_structure(value, serialized):
    context = _with_evidence({"values": value})
    _assert_details(context, {"values": serialized}, {"values": serialized})


def test_nested_dataclass_fields_cannot_reset_redaction():
    @dataclass(frozen=True)
    class Group:
        name: str
        count: int
        observations: tuple

    group = Group("private", 2, ({"label": "private", "weight": 0.75},))
    context = _with_evidence({"group": group})
    _assert_details(
        context,
        {"group": {"count": 2, "observations": [{"weight": 0.75}]}},
        {"group": {"name": "private", "count": 2, "observations": [
            {"label": "private", "weight": 0.75},
        ]}},
    )


def test_subclass_details_are_redacted_in_multiple_locations():
    class ExtraEvidence(Evidence):
        pass

    context = _with_evidence({"labels": [[["private"]]], "count": 2}, kind=ExtraEvidence)
    evidence = context.warnings[0].evidence
    column = context.columns[0]
    semantic = replace(column.semantic, evidence=evidence, semantic_type_evidence=evidence)
    context = replace(context, columns=(replace(column, semantic=semantic),))

    default = context.to_dict()
    assert "private" not in context.to_json()
    assert _details(default) == {"count": 2}
    for key in ("evidence", "semantic_type_evidence"):
        details = default["columns"][0]["semantic"][key][0]["details"]
        assert details == {"count": 2}
    assert context.to_json(include_values=True).count("private") == 3


def test_redaction_does_not_affect_normal_samples_or_warning_text():
    context = _with_evidence({"groups": [[["private"]]]})
    report = context.to_dict()
    warning = report["warnings"][0]
    assert warning["message"] == "No raw values"
    assert warning["evidence"][0]["statement"] == "Summary"
    assert warning["evidence"][0]["code"] == "custom"
    assert _details(report) == {}
    assert "private" not in context.to_json()
    assert _details(context.to_dict(include_values=True)) == {"groups": [[["private"]]]}
