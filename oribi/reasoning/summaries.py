"""Aggregation of statistics already summarized at the source grain."""

from collections.abc import Mapping

from ..models.evidence import Evidence, Recommendation, SemanticContext
from ..profiling.observations import AnalysisSession, ColumnObservation
from .rules import has_additivity_restriction


def _pooled_recommendation(
    statistic: str, evidence: tuple[Evidence, ...], spec: Mapping[str, object],
    column: ColumnObservation, session: AnalysisSession,
) -> Recommendation | None:
    # A column-level declaration covers the measure definition and units.
    # A partial set of summaries cannot establish a result for all groups.
    rows = len(column.series)
    if spec.get("comparable") is not True or column.finite_count != rows:
        return None
    if statistic in {"min", "max"}:
        bound, extrema = ("minimum", "minima") if statistic == "min" else ("maximum", "maxima")
        basis = Evidence("comparable_extrema",
                         "The source declares comparable extrema and every row has a finite value.",
                         {"summary_count": rows})
        return Recommendation(
            statistic.upper(), "recommended",
            f"The {bound} of comparable group {extrema} gives the {bound} across those groups.",
            (*evidence, basis),
        )
    if statistic != "mean":
        return None

    partition, count = spec.get("partition_by"), spec.get("count")
    if not isinstance(count, str):
        return None
    grain = (partition,) if isinstance(partition, str) else partition
    if not isinstance(grain, (list, tuple)) or not 0 < len(grain) <= session.options.max_key_columns:
        return None
    observations = session.observations
    if not all(isinstance(name, str) and name in observations for name in grain):
        return None
    if count == column.name or len(set(grain)) != len(grain) or {column.name, count}.intersection(grain):
        return None
    if len(grain) > 1 and rows > session.options.max_exact_rows:
        return None
    weights = observations.get(count)
    if weights is None or not weights.positive_whole_counts:
        return None
    if len(grain) == 1:
        groups = observations[grain[0]]
        if not groups.distinct_count_exact or groups.distinct_count != rows:
            return None
    elif not session.has_unique_partition(tuple(grain)):
        return None
    basis = Evidence(
        "pooled_mean_inputs",
        "The source declares disjoint groups and their contributing counts. Each group "
        "occurs once with a finite mean and a positive whole count.",
        {"partition_by": partition if isinstance(partition, str) else tuple(grain),
         "count_column": count, "group_count": rows},
    )
    return Recommendation(
        "WEIGHTED MEAN", "recommended",
        f"Compute sum(mean × count) / sum(count) using the contributing counts in {count}. "
        "The result inherits any rounding in the group means.",
        (*evidence, basis),
    )


def summary_recommendations(
    semantic: SemanticContext, spec: Mapping[str, object], column: ColumnObservation,
    session: AnalysisSession, additivity: Mapping[str, object],
    semantics: Mapping[str, SemanticContext] | None = None,
) -> tuple[Recommendation, ...]:
    summary = next((e for e in semantic.evidence if e.code == "summary_statistic"), None)
    if summary is None:
        return ()
    statistic = summary.details["statistic"]
    evidence = semantic.evidence
    count = spec.get("count")
    restricted_weight = (
        statistic == "mean" and summary.details["declared"] and isinstance(count, str)
        and count in session.observations
        and has_additivity_restriction(additivity.get(count))
    )
    weight_semantic = semantics.get(count) if semantics and isinstance(count, str) else None
    identifier_weight = (
        statistic == "mean" and summary.details["declared"] and isinstance(count, str)
        and count in session.observations
        and weight_semantic is not None
        and weight_semantic.role == "identifier"
    )
    if statistic == "mean":
        interpretation = (
            "A simple mean weights each group equally. A pooled mean requires comparable "
            "measurements, disjoint groups and the contributing count for each mean."
        )
        if restricted_weight:
            interpretation += " The source declares an additivity restriction on the contributing count."
        if identifier_weight:
            interpretation += " The declared count column is classified as an identifier rather than a contributing count."
    elif statistic in {"median", "percentile"}:
        interpretation = (
            f"Averages and medians of group {statistic}s describe the groups. Recovering the pooled "
            f"{statistic} requires the underlying observations or their distributions."
        )
    else:
        interpretation = "Averages describe the reported group extrema. A pooled bound requires comparable extrema."

    pooled = (
        _pooled_recommendation(statistic, evidence, spec, column, session)
        if summary.details["declared"] and not restricted_weight and not identifier_weight else None
    )
    recommendations = [
        Recommendation("SUM", "not_applicable", "Adding group summaries cannot recover an additive total.", evidence),
        Recommendation("MEAN", "caution", interpretation, evidence),
        Recommendation("MEDIAN", "useful", "The median describes the middle reported group summary.", evidence),
    ]
    for op in ("MIN", "MAX"):
        if pooled and pooled.operation == op:
            recommendations.append(pooled)
        else:
            recommendations.append(Recommendation(op, "valid", "Bounds describe the reported group summaries.", evidence))
    if pooled and pooled.operation == "WEIGHTED MEAN":
        recommendations.append(pooled)
    return tuple(recommendations)
