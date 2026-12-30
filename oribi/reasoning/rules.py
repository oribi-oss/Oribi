"""Structured warnings and aggregation recommendations."""

from typing import TypeGuard

from ..models.evidence import Evidence, MeasureAdditivity, Recommendation, SemanticContext, Warning
from ..models.profile import StatisticsContext
from .numeric_semantic import has_coordinate_position_name
from .semantic import column_name_words, has_running_total_name

_FLOW_TOKENS = {
    "amount", "charge", "cost", "discount", "fee", "freight", "payment", "profit",
    "qty", "quantity", "refund", "refunds", "revenue", "sales", "spend", "subtotal", "surcharge",
    "tax", "deposit",
}
_QUANTITY_FLOW_TOKENS = {"sold", "shipped", "produced", "consumed", "delivered", "purchased"}
_EVENT_COUNT_TOKENS = {"event", "occurrence", "transaction", "shipment", "arrival", "departure"}
_SNAPSHOT_TOKENS = {"balance", "balances", "headcount", "inventory", "stock", "population"}
_SNAPSHOT_CHANGE_TOKENS = _QUANTITY_FLOW_TOKENS | {
    "adjustment", "change", "delta", "movement", "revenue", "sales",
}

_NON_ADDITIVE_TOKENS = {
    "average", "avg", "cagr", "ctr", "median", "per", "pct", "percent", "percentage", "percentages",
    "proportion", "proportions", "rate", "rates", "ratio", "ratios", "roi", "share", "shares",
}
_NON_ADDITIVE_TOKEN_PAIRS = {("unit", "price"), ("unit", "cost")}
# "temp" is left out because it often means temporary.
_TEMPERATURE_TOKENS = {"temperature", "temperatures"}
_TEMPERATURE_UNIT_TOKENS = {
    "c", "celsius", "deg", "degree", "degrees", "f", "fahrenheit", "k", "kelvin",
}

_DECLARED_ADDITIVITY = {
    "non_additive": (
        "not_applicable",
        "The source declares this measure non-additive.",
        "Check whether a mean is meaningful for this non-additive measure and which weights it needs.",
    ),
    "snapshot": (
        "caution",
        "SUM snapshots only across distinct entities at a common as-of time and after checking the grain.",
        "A mean of snapshots depends on the sampling intervals and the population.",
    ),
    "cumulative": (
        "not_applicable",
        "Successive cumulative readings include earlier activity.",
        "For cumulative readings, check intervals and resets before computing changes.",
    ),
    "unknown": (
        "caution",
        "Confirm which dimensions support SUM before aggregating this measure.",
        "Confirm the measure's meaning and weighting before averaging.",
    ),
}


def has_additivity_restriction(declaration: object) -> TypeGuard[str]:
    return isinstance(declaration, str) and declaration in _DECLARED_ADDITIVITY


def _restrict_additivity(
    recommendations: list[Recommendation], declaration: object,
    *, preserve_rationale: bool,
) -> list[Recommendation]:
    if not has_additivity_restriction(declaration):
        return recommendations
    sum_disposition, sum_reason, mean_reason = _DECLARED_ADDITIVITY[declaration]
    source = Evidence(
        "declared_measure_additivity",
        f"The source declares the measure's additivity as {declaration}.",
        {"additivity": declaration},
    )
    revised = []
    for rec in recommendations:
        if rec.operation not in {"SUM", "MEAN"} or rec.disposition not in {"caution", "recommended"}:
            revised.append(rec)
            continue
        disposition, rationale = (sum_disposition, sum_reason) if rec.operation == "SUM" else ("caution", mean_reason)
        if preserve_rationale:
            rationale = f"{rec.rationale} {rationale}"
        revised.append(Recommendation(rec.operation, disposition, rationale, (*rec.evidence, source)))
    return revised


def _is_temperature_reading(words: list[str]) -> bool:
    """Match names ending in "temperature", optionally followed by its unit."""
    end = len(words)
    while end and words[end - 1] in _TEMPERATURE_UNIT_TOKENS:
        end -= 1
    return end > 0 and words[end - 1] in _TEMPERATURE_TOKENS


def reason_column(
    name: str, logical_type: str, semantic: SemanticContext, stats: StatisticsContext, row_count: int,
    *, summary_guidance: tuple[Recommendation, ...] = (), non_finite_count: int = 0,
    declared_additivity: object = None,
    running_total_grain: tuple[str, str | None] | None = None,
) -> tuple[tuple[Recommendation, ...], tuple[Warning, ...], MeasureAdditivity | None]:
    """Classify aggregation separately from the broad column role."""
    additivity: MeasureAdditivity | None = None
    recommendations: list[Recommendation] = []
    warnings: list[Warning] = []
    high_cardinality_text = logical_type == "text" and semantic.role not in {"identifier", "temporal"} and stats.distinct_count > 100
    high_cardinality_category = logical_type == "categorical" and stats.distinct_count > 100
    if stats.missing_rate >= .2:
        warnings.append(Warning("high_missingness", "medium", "High missingness", f"{name} is missing {stats.missing_rate:.1%} of its values.", (Evidence("missing_rate", f"{stats.missing_count} of values are missing", {"missing_count": stats.missing_count, "missing_rate": stats.missing_rate}),), "Analyses using this column may exclude many rows.", "Check whether missing values have a meaningful interpretation."))
    if stats.distinct_count == 0:
        return (), tuple(warnings), additivity
    if semantic.role == "identifier":
        is_repeated = stats.distinct_count < row_count - stats.missing_count
        if is_repeated:
            cd_rationale = "Distinct counting is recommended to count unique entities because repeated identifier values cause row counts to exceed entity counts."
        else:
            cd_rationale = "Distinct counting is recommended for counting unique entities rather than summing or averaging identifier values."
        recommendations.append(Recommendation("COUNT DISTINCT", "recommended", cd_rationale, semantic.evidence))
        recommendations.append(Recommendation("SUM", "not_applicable", "Summing identifier values is inappropriate because identifiers represent entity labels rather than additive quantities.", semantic.evidence))
        recommendations.append(Recommendation("MEAN", "not_applicable", "Averaging identifier values is inappropriate because identifiers represent entity labels rather than measurable quantities.", semantic.evidence))
        if is_repeated:
            warnings.append(Warning("non_unique_identifier", "medium", "Identifier-like column is not unique", f"{name} has {stats.distinct_count} distinct values across rows and may identify repeated entities.", semantic.evidence, "Row counts measure record occurrences rather than unique entities; when identifiers repeat across rows, counting rows overcounts entities.", "Use COUNT DISTINCT when counting unique entities, as row counts and entity counts represent different measurements."))
    elif semantic.role == "measure":
        words = column_name_words(name)
        subject = words[:words.index("by")] if "by" in words else words
        tokens = set(subject)
        pairs = tuple(zip(words, words[1:], strict=False))
        power_factor_hint = ("power", "factor") in pairs
        coordinate_axis_hint = has_coordinate_position_name(name)
        coordinate_semantic_type = semantic.semantic_type in {"latitude", "longitude"}
        declared_coordinate = coordinate_semantic_type and any(
            e.code == "semantic_type_declared" for e in semantic.semantic_type_evidence
        )
        temperature_hint = _is_temperature_reading(words)
        source_additive = isinstance(declared_additivity, str) and declared_additivity == "additive"
        price_hint = "price" in tokens and not source_additive
        margin_hint = "margin" in tokens and "amount" not in tokens
        snapshot_subject = not tokens.isdisjoint(_SNAPSHOT_TOKENS)
        snapshot_hint = snapshot_subject and tokens.isdisjoint(_SNAPSHOT_CHANGE_TOKENS)
        cumulative_hint = has_running_total_name(subject)
        has_domain_guidance = True
        if summary_guidance:
            additivity = "non_additive"
            recommendations.extend(summary_guidance)
        elif not declared_coordinate and (
            power_factor_hint
            or price_hint
            or margin_hint
            or words == ["mean"]
            or "%" in name
            or not _NON_ADDITIVE_TOKENS.isdisjoint(subject)
            or not _NON_ADDITIVE_TOKEN_PAIRS.isdisjoint(pairs)
        ):
            additivity = "non_additive"
            evidence = (*semantic.evidence, Evidence("name_non_additive_hint", "The name suggests a rate, ratio, or other derived measure"))
            mean_rationale = (
                "Check weighting and denominators before combining derived values. "
                "Recompute a combined rate or ratio from its underlying totals when available."
            )
            if power_factor_hint:
                evidence += (Evidence("name_power_factor_hint", "Adjacent words in the name suggest an electrical power factor"),)
                mean_rationale = (
                    "A simple mean describes the observed interval power factors. "
                    "Use an appropriate power basis to compute a combined power factor."
                )
            recommendations.append(Recommendation("SUM", "not_applicable", "Summing rates, ratios, prices, or pre-aggregated measures across observations generally does not produce a meaningful total.", evidence))
            recommendations.append(Recommendation("MEAN", "caution", mean_rationale, evidence))
        elif coordinate_axis_hint or coordinate_semantic_type:
            additivity = "non_additive"
            evidence = (
                (*semantic.evidence, Evidence("name_coordinate_hint", "The name refers to a geographic coordinate axis"))
                if coordinate_axis_hint else (*semantic.evidence, *semantic.semantic_type_evidence)
            )
            recommendations.append(Recommendation("SUM", "not_applicable", "Coordinate axes are positions rather than additive quantities, so a summed latitude or longitude has no spatial meaning.", evidence))
            recommendations.append(Recommendation("MEAN", "caution", "A component-wise mean is only a rough centroid for compact areas and is unreliable across the antimeridian; compute centroids with proper geospatial methods when one is needed.", evidence))
        elif semantic.semantic_type in {"identifier", "summary_statistic"}:
            additivity = "non_additive"
            evidence = (*semantic.evidence, *semantic.semantic_type_evidence)
            recommendations.append(Recommendation("SUM", "not_applicable", "The inferred numeric meaning does not support SUM.", evidence))
            recommendations.append(Recommendation("MEAN", "caution", "Confirm the meaning and required weighting before averaging.", evidence))
        elif temperature_hint:
            additivity = "non_additive"
            evidence = (*semantic.evidence, Evidence("name_temperature_hint", "The name refers to a temperature reading"))
            recommendations.append(Recommendation("SUM", "not_applicable", "Temperature readings are intensive measurements, so adding them does not produce a meaningful temperature.", evidence))
            recommendations.append(Recommendation("MEAN", "recommended", "MEAN is a reasonable starting point for a typical reading. Check the sampling intervals before treating it as an average over time.", evidence))
        elif snapshot_hint:
            additivity = "semi_additive"
            evidence = (*semantic.evidence, Evidence("name_balance_snapshot_hint", "The name suggests a snapshot rather than an additive flow"))
            recommendations.append(Recommendation("SUM", "caution", "Snapshots should not be summed across time. Summing across entities can be valid at a common as-of time after checking the entity grain.", evidence))
            recommendations.append(Recommendation("MEAN", "caution", "For an average snapshot value over time, check snapshot intervals and use time weighting when intervals are unequal.", evidence))
        elif running_total_grain is not None and not has_additivity_restriction(declared_additivity):
            additivity = "non_additive"
            time, entity = running_total_grain
            details = {"time_column": time}
            entity_scope = f" within each {entity}" if entity is not None else ""
            if entity is not None:
                details["entity_column"] = entity
            evidence = (*semantic.evidence, Evidence(
                "observed_running_total",
                f"The name suggests a running total and the values never decrease in {time} order{entity_scope}.",
                details,
            ))
            recommendations.append(Recommendation(
                "SUM", "caution",
                f"Successive values{entity_scope} may already include "
                "earlier activity. Confirm the running total before summing.",
                evidence,
            ))
            recommendations.append(Recommendation(
                "MEAN", "caution",
                "For a running total, check intervals and resets before computing changes.", evidence,
            ))
        else:
            has_domain_guidance = False
            event_count_hint = (
                semantic.semantic_type == "count"
                and not _EVENT_COUNT_TOKENS.isdisjoint(tokens)
                and {"distinct", "unique"}.isdisjoint(tokens)
            )
            flow_hint = (
                not _FLOW_TOKENS.isdisjoint(tokens)
                or not _QUANTITY_FLOW_TOKENS.isdisjoint(tokens)
                or ("volume" in tokens and not tokens.isdisjoint({"traffic", "trade", "production", "shipment"}))
                or (snapshot_subject and not tokens.isdisjoint(_SNAPSHOT_CHANGE_TOKENS))
                or event_count_hint
            )
            if (source_additive or flow_hint) and not cumulative_hint:
                additivity = "additive"
                evidence = (*semantic.evidence, Evidence(
                    "source_additive_flow" if source_additive else "additive_flow_hint",
                    "The source declares additive observations." if source_additive
                    else "The measure's meaning suggests a flow or count per observation.",
                ))
                recommendations.append(Recommendation("SUM", "recommended", "SUM is a starting point for totaling disjoint observations with comparable units.", evidence))
                recommendations.append(Recommendation("MEAN", "recommended", "MEAN is a reasonable starting point for estimating typical values across observations when the distribution is relatively symmetric.", evidence))
            else:
                additivity = "uncertain"
                rationale = (
                    "The name suggests cumulative values, but the time order and measure grain do not establish how to combine them."
                    if cumulative_hint
                    else "Confirm additivity across the intended dimensions and observation grain before summing."
                )
                evidence = (*semantic.evidence, Evidence("uncertain_measure_additivity", rationale))
                recommendations.append(Recommendation("SUM", "caution", rationale, evidence))
                recommendations.append(Recommendation("MEAN", "caution", "Confirm what each observation represents and whether weighting is needed before averaging.", evidence))
        if not summary_guidance:
            recommendations = _restrict_additivity(
                recommendations, declared_additivity, preserve_rationale=has_domain_guidance,
            )
            if has_additivity_restriction(declared_additivity) and additivity != "non_additive":
                if declared_additivity in {"non_additive", "cumulative"}:
                    additivity = "non_additive"
                elif declared_additivity == "snapshot" or additivity == "semi_additive":
                    additivity = "semi_additive"
                else:
                    additivity = "uncertain"
            recommendations.append(Recommendation("MEDIAN", "useful", "MEDIAN is useful for central tendency, especially when the distribution may be skewed or contain extreme values.", semantic.evidence))
            recommendations.append(Recommendation("MIN", "valid", "MIN is valid for observing lower bounds across observations.", semantic.evidence))
            recommendations.append(Recommendation("MAX", "valid", "MAX is valid for observing upper bounds across observations.", semantic.evidence))
        if non_finite_count:
            warnings.append(Warning("non_finite_measure_values", "medium", f"Non-finite values in {name}", f"{non_finite_count} non-finite values were observed in likely measure {name}.", (Evidence("non_finite_count", f"{non_finite_count} values are infinite or exceed the finite float range", {"non_finite_count": non_finite_count}),), "Finite summaries exclude these values, but they may still affect inferred SQL totals and other aggregates.", "Check the upstream calculation and decide how to handle these values before aggregating."))
        if stats.skewness is not None and abs(stats.skewness) >= 2:
            tail = "small values" if stats.skewness < 0 else "large values"
            warnings.append(Warning(
                "high_skew",
                "low",
                "Highly skewed measure",
                f"{name} has skewness {stats.skewness:.2f}.",
                (Evidence("skewness", "Observed distribution is strongly skewed", {"skewness": stats.skewness}),),
                f"The mean may be sensitive to a small number of {tail}.",
                "Describe the skew across the reported groups." if summary_guidance
                else "Consider reporting the median alongside the mean.",
            ))
        if stats.negative_count and not (coordinate_axis_hint or coordinate_semantic_type or temperature_hint):
            warnings.append(Warning("negative_measure_values", "low", f"Negative values in {name}", f"{stats.negative_count} negative values were observed in likely measure {name}.", (Evidence("negative_count", f"{stats.negative_count} values are below zero", {"negative_count": stats.negative_count}),), "Negative values may represent refunds, reversals, or data issues.", "Check domain meaning before filtering negative values."))
    elif semantic.role == "dimension" and not high_cardinality_text:
        recommendations.append(Recommendation(
            "GROUP BY",
            "recommended",
            "Grouping by this dimension is useful for segmenting aggregations across categories, and counting distinct values is useful for assessing category cardinality.",
            semantic.evidence,
        ))
    elif semantic.role == "categorical":
        recommendations.append(Recommendation(
            "GROUP BY",
            "caution" if high_cardinality_category else "recommended",
            "Group only if many small groups are useful for the analysis."
            if high_cardinality_category else "Grouping is useful for segmenting aggregations across categories.",
            semantic.evidence,
        ))
        recommendations.append(Recommendation(
            "COUNT DISTINCT",
            "useful",
            "Counting distinct values is useful for measuring category cardinality or diversity.",
            semantic.evidence,
        ))
    if high_cardinality_category:
        warnings.append(Warning("high_cardinality_category", "low", "High-cardinality category", f"{name} has {stats.distinct_count} distinct categories.", (), "Grouping by this column may produce many small groups."))
    if high_cardinality_text:
        # Identifier-like text is expected to be near-unique; it has its own
        # non_unique_identifier handling instead.
        observed = row_count - stats.missing_count
        ratio = stats.distinct_count / observed if observed else 0.0
        warnings.append(Warning("high_cardinality_text", "low", "High-cardinality text", f"{name} has {stats.distinct_count} distinct text values across {observed} non-missing rows.", (Evidence("distinct_count", f"{stats.distinct_count} distinct values ({ratio:.1%} of non-missing rows)", {"distinct_count": stats.distinct_count, "non_missing_count": observed, "uniqueness_ratio": ratio}),), "Grouping or aggregating by this column may produce many small groups.", "Use it as a label or free text rather than as a grouping dimension, or bucket it before grouping."))
    return tuple(recommendations), tuple(warnings), additivity


def qualify_repeated_measure_aggregations(
    recommendations: tuple[Recommendation, ...], entity_columns: tuple[str, ...],
) -> tuple[Recommendation, ...]:
    """Qualify row-level aggregations using observed entity-grain repetition."""
    if entity_columns:
        entities = ", ".join(entity_columns)
        finding = (
            f"Observed values are constant within groups when grouped separately by {entities}. "
            "Distinct records can have equal values."
        )
        sum_guidance = (
            "Avoid summing raw rows. Total one observation per entity only after confirming "
            "the measure's business grain and that it can be summed across those entities."
        )
    else:
        finding = "Values repeat in the observed groups. Some measure values have missing entity identifiers."
        sum_guidance = (
            "Avoid summing raw rows. Resolve the missing identifiers and confirm the measure's business grain "
            "and additivity before totaling."
        )
    evidence = Evidence("observed_repeated_measure_grain", finding, {"entity_columns": entity_columns})
    guidance = {
        "SUM": f"{finding} {sum_guidance}",
        "MEAN": "A mean across raw rows can weight entities by their row counts. Confirm the measure and grain before averaging.",
    }
    return tuple(
        Recommendation(rec.operation, "caution", guidance[rec.operation], (*rec.evidence, evidence))
        if rec.operation in guidance and rec.disposition == "recommended" else rec
        for rec in recommendations
    )


def dataset_warnings(duplicate_count: int | None, row_count: int) -> tuple[Warning, ...]:
    if duplicate_count:
        return (Warning("duplicate_rows", "medium", "Duplicate rows detected", f"{duplicate_count} fully duplicated rows were observed.", (Evidence("duplicate_count", f"{duplicate_count} duplicate rows across {row_count} total rows", {"duplicate_row_count": duplicate_count, "row_count": row_count}),), "Row counts and entity counts are different measurements; duplicates can inflate aggregations, though repeated rows may be valid depending on data grain.", "Confirm whether repeated rows reflect valid repeated events or redundant data before aggregation."),)
    return ()
