"""Concise qualifications shared by the text exporters."""

from collections.abc import Iterable

from ..models.evidence import Recommendation


def aggregation_conditions(recommendations: Iterable[Recommendation], role: str) -> str:
    conditions = []
    for rec in recommendations:
        if any(e.code in {
            "summary_statistic", "declared_measure_additivity", "observed_repeated_measure_grain",
            "temporal_measure_grain_ambiguous", "temporal_measure_grain_unchecked",
            "uncertain_measure_additivity",
        } for e in rec.evidence):
            conditions.append(rec.rationale)
            continue
        balance_snapshot = any(e.code == "name_balance_snapshot_hint" for e in rec.evidence)
        if any(e.code == "observed_running_total" for e in rec.evidence):
            conditions.append(rec.rationale)
        elif rec.operation == "SUM" and role == "measure":
            conditions.append("SUM across entities only at a common as-of time" if balance_snapshot else "SUM only for additive quantities")
        elif rec.operation == "MEAN" and role == "measure":
            if balance_snapshot:
                conditions.append("check snapshot intervals and time weighting before averaging")
            elif any(e.code == "name_power_factor_hint" for e in rec.evidence):
                conditions.append("descriptive interval mean. Use an appropriate power basis for a combined power factor")
            elif any(e.code in {"name_coordinate_hint", "semantic_type_axis_range"} for e in rec.evidence):
                conditions.append("component-wise mean is a rough centroid; unreliable across the antimeridian")
            elif rec.disposition == "caution":
                conditions.append("check weighting and denominators before averaging")
            else:
                conditions.append("MEAN for roughly symmetric values")
        elif rec.operation == "GROUP BY" and rec.disposition == "caution":
            conditions.append("group only if many small groups are useful")
    return " (" + " / ".join(conditions) + ")" if conditions else ""
