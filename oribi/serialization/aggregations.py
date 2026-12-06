"""Concise qualifications shared by the text exporters."""

from collections.abc import Iterable

from ..models.evidence import Recommendation

_UNCHECKED_TEMPORAL_NOTES = {
    "max_exact_rows": "repeated timestamps unchecked (max_exact_rows)—verify grain",
    "zero_relationship_columns": "repeated timestamps unchecked (max_relationship_columns=0)—verify grain",
    "max_relationship_columns": "repeated timestamps unchecked (max_relationship_columns)—verify grain",
    "unsupported": "repeated timestamps unchecked (unsupported)—verify grain",
}


def _append_unchecked_temporal_notes(conditions: list[str], rec: Recommendation) -> None:
    if rec.operation != "SUM":
        return
    for ev in rec.evidence:
        if ev.code == "temporal_grain_unchecked":
            note = _UNCHECKED_TEMPORAL_NOTES.get(
                str(ev.details.get("reason", "")),
                "repeated timestamps unchecked—verify grain",
            )
            if note not in conditions:
                conditions.append(note)


def aggregation_conditions(recommendations: Iterable[Recommendation], role: str) -> str:
    conditions: list[str] = []
    for rec in recommendations:
        if any(e.code in {
            "summary_statistic",
            "declared_measure_additivity",
            "observed_repeated_measure_grain",
            "measure_constant_per_temporal",
            "measure_partially_constant_per_temporal",
        } for e in rec.evidence):
            conditions.append(rec.rationale)
            _append_unchecked_temporal_notes(conditions, rec)
            continue
        balance_snapshot = any(e.code == "name_balance_snapshot_hint" for e in rec.evidence)
        if any(e.code == "observed_running_total" for e in rec.evidence):
            conditions.append(rec.rationale)
        elif rec.operation == "SUM" and role == "measure":
            conditions.append("SUM across entities only at a common as-of time" if balance_snapshot else "SUM only for additive quantities")
            _append_unchecked_temporal_notes(conditions, rec)
        elif rec.operation == "MEAN" and role == "measure":
            if balance_snapshot:
                conditions.append("check snapshot intervals and time weighting before averaging")
            elif any(e.code == "name_power_factor_hint" for e in rec.evidence):
                conditions.append("descriptive interval mean. Use an appropriate power basis for a combined power factor")
            elif any(e.code == "name_coordinate_hint" for e in rec.evidence):
                conditions.append("component-wise mean is a rough centroid; unreliable across the antimeridian")
            elif rec.disposition == "caution":
                conditions.append("check weighting and denominators before averaging")
            else:
                conditions.append("MEAN for roughly symmetric values")
        elif rec.operation == "GROUP BY" and rec.disposition == "caution":
            conditions.append("group only if many small groups are useful")
    return " (" + " / ".join(conditions) + ")" if conditions else ""
