"""Concise qualifications shared by the text exporters."""

from collections.abc import Iterable

from ..models.evidence import Evidence, Recommendation

_UNCHECKED_REASON_NOTES = {
    "max_exact_rows": "repeated timestamps unchecked (max_exact_rows)—verify grain",
    "zero_relationship_columns": "repeated timestamps unchecked (max_relationship_columns=0)—verify grain",
    "max_relationship_columns": "repeated timestamps unchecked (max_relationship_columns)—verify grain",
    "unsupported": "repeated timestamps unchecked (unsupported)—verify grain",
}


def format_temporal_evidence_condition(ev: Evidence) -> str | None:
    """Format a compact, accurate temporal-grain condition from an Evidence record."""
    if ev.code in {"measure_constant_per_temporal", "measure_partially_constant_per_temporal"}:
        t_col = ev.details.get("temporal_column", "timestamp")
        note = (
            f"equal values on some repeated {t_col}"
            if ev.code == "measure_partially_constant_per_temporal"
            else f"equal values per repeated {t_col}"
        )
        if ev.details.get("missing_timestamp_count", 0) > 0:
            note += f" ({ev.details['paired_count']:,}/{ev.details['observed_count']:,} rows)"
        col_details = ev.details.get("temporal_column_details", ())
        if len(col_details) > 1:
            sec_parts: list[str] = []
            for sec in col_details[1:]:
                sec_bits: list[str] = []
                if sec.get("conflicting_timestamp_count", 0) > 0:
                    sec_bits.append(
                        f"{sec['constant_timestamp_count']:,}/{sec['repeated_timestamp_count']:,} repeated"
                    )
                if sec.get("missing_timestamp_count", 0) > 0:
                    sec_bits.append(f"{sec['paired_count']:,}/{sec['observed_count']:,} rows")
                elif not sec_bits:
                    sec_bits.append("observed rows")
                sec_parts.append(f"{sec['temporal_column']} ({', '.join(sec_bits)})")
            note += f"; also {', '.join(sec_parts)}"
        return f"{note}—confirm grain"
    if ev.code == "temporal_grain_unchecked":
        reason = ev.details.get("reason")
        if isinstance(reason, str) and reason in _UNCHECKED_REASON_NOTES:
            return _UNCHECKED_REASON_NOTES[reason]
        return "repeated timestamps unchecked—verify grain"
    return None


def aggregation_conditions(recommendations: Iterable[Recommendation], role: str) -> str:
    conditions = []
    for rec in recommendations:
        if any(e.code in {
            "summary_statistic", "declared_measure_additivity", "observed_repeated_measure_grain",
        } for e in rec.evidence):
            conditions.append(rec.rationale)
            continue
        balance_snapshot = any(e.code == "name_balance_snapshot_hint" for e in rec.evidence)
        if any(e.code == "observed_running_total" for e in rec.evidence):
            conditions.append(rec.rationale)
        elif rec.operation == "SUM" and role == "measure":
            conditions.append("SUM across entities only at a common as-of time" if balance_snapshot else "SUM only for additive quantities")
            for ev in rec.evidence:
                note = format_temporal_evidence_condition(ev)
                if note is not None and note not in conditions:
                    conditions.append(note)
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
