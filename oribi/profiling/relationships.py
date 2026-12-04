"""Conservative column dependency detection, independent of DataFrame index names."""

import math
from collections.abc import Sequence
from functools import cache
from itertools import combinations
from typing import NamedTuple

import numpy as np
import pandas as pd

from ..models.context import ColumnContext
from ..models.evidence import (
    CardinalityContext,
    ColumnRelationshipContext,
    Evidence,
    GrainContext,
    KeyCandidate,
    RelationshipContext,
    SemanticContext,
)


def _nunique(series: pd.Series) -> int:
    try:
        return int(series.nunique(dropna=True))
    except (TypeError, ValueError):
        return int(series.dropna().astype(str).nunique())


def _generalization_support(observed_count: int) -> float:
    """A modest sample-size factor; direct observed evidence remains intact."""
    if observed_count <= 0:
        return 0.0
    return 0.7 + 0.3 * observed_count / (observed_count + 12)


def _score(components: dict[str, float], weights: dict[str, float]) -> tuple[float, dict[str, float]]:
    """Return a transparent weighted score and its inputs/contributions."""
    breakdown = dict(components)
    for name, weight in weights.items():
        breakdown[f"{name}_weight"] = weight
        breakdown[f"{name}_contribution"] = components[name] * weight
    return round(min(1.0, sum(components[name] * weight for name, weight in weights.items())), 2), breakdown


def infer_column_relationships(
    cardinalities: dict[str, CardinalityContext],
    semantics: dict[str, SemanticContext],
    logical_types: dict[str, str],
    key_candidates: tuple[KeyCandidate, ...],
    grain: GrainContext,
    relationships: tuple[RelationshipContext, ...],
) -> dict[str, tuple[ColumnRelationshipContext, ...]]:
    """Relate columns to observed rows, grain, and repeated groups."""
    inferred: dict[str, list[ColumnRelationshipContext]] = {name: [] for name in cardinalities}

    def add(name: str, relation: ColumnRelationshipContext) -> None:
        if not any(
            existing.kind == relation.kind and existing.related_columns == relation.related_columns
            for existing in inferred[name]
        ):
            inferred[name].append(relation)

    candidates_by_columns = {candidate.columns: candidate for candidate in key_candidates}

    for name, card in cardinalities.items():
        # Relationship candidates can be useful below the stricter grain
        # threshold, but temporal and measure semantics take precedence over
        # coincidental uniqueness.
        candidate = next((
            item for item in key_candidates
            if item.columns == (name,)
        ), None)
        uniqueness_ratio = card.uniqueness_ratio or 0.0
        if candidate is None and (
            uniqueness_ratio < 0.80
            or semantics[name].role in {"measure", "temporal", "boolean"}
        ):
            continue
        if candidate is not None or uniqueness_ratio >= 0.80:
            card = cardinalities[name]
            uniqueness = card.uniqueness_ratio or 0.0
            coverage = card.observed_count / card.row_count if card.row_count else 0.0
            generalization = _generalization_support(card.observed_count)
            semantic = semantics[name].confidence
            confidence, components = _score(
                {"uniqueness": uniqueness, "coverage": coverage,
                 "generalization": generalization, "semantic_support": semantic},
                {"uniqueness": 0.45, "coverage": 0.20,
                 "generalization": 0.20, "semantic_support": 0.15},
            )
            evidence = candidate.evidence if candidate else (Evidence(
                "mostly_unique_observation_candidate",
                f"{card.unique_count} distinct values across {card.observed_count} non-missing rows",
                {"distinct_count": card.unique_count, "observed_count": card.observed_count,
                 "row_count": card.row_count, "uniqueness_ratio": uniqueness,
                 "coverage": coverage},
            ),)
            add(name, ColumnRelationshipContext(
                "identifies_observations",
                confidence,
                evidence,
                evidence_strength=uniqueness,
                confidence_components=components,
            ))
    if grain.status == "estimated" and len(grain.columns) > 1:
        selected = candidates_by_columns.get(grain.columns)
        evidence = selected.evidence if selected else grain.evidence
        row_counts = [cardinalities[name].observed_count for name in grain.columns]
        row_count = min(row_counts, default=0)
        coverage = min((
            cardinalities[name].observed_count / cardinalities[name].row_count
            if cardinalities[name].row_count else 0.0
            for name in grain.columns
        ), default=0.0)
        uniqueness = selected.uniqueness_rate if selected else 0.0
        confidence, components = _score(
            {"uniqueness": uniqueness, "coverage": coverage,
             "generalization": _generalization_support(row_count),
             "semantic_support": sum(semantics[name].confidence for name in grain.columns) / len(grain.columns)},
            {"uniqueness": 0.45, "coverage": 0.20,
             "generalization": 0.20, "semantic_support": 0.15},
        )
        for name in grain.columns:
            add(name, ColumnRelationshipContext(
                "jointly_identifies_observations",
                confidence,
                evidence,
                tuple(other for other in grain.columns if other != name),
                evidence_strength=uniqueness,
                confidence_components=components,
            ))
    elif (
        grain.status == "estimated"
        and grain.columns
        and not any(rel.kind == "identifies_observations" for rel in inferred[grain.columns[0]])
    ):
        name = grain.columns[0]
        card = cardinalities[name]
        uniqueness = card.uniqueness_ratio or 0.0
        coverage = card.observed_count / card.row_count if card.row_count else 0.0
        confidence, components = _score(
            {"uniqueness": uniqueness, "coverage": coverage,
             "generalization": _generalization_support(card.observed_count),
             "semantic_support": semantics[name].confidence},
            {"uniqueness": 0.45, "coverage": 0.20,
             "generalization": 0.20, "semantic_support": 0.15},
        )
        add(name, ColumnRelationshipContext(
            "identifies_observations", confidence, grain.evidence,
            evidence_strength=uniqueness, confidence_components=components,
        ))

    for relation in relationships:
        if relation.kind == "one_to_many":
            add(relation.source_column, ColumnRelationshipContext(
                "groups_observations",
                relation.confidence,
                relation.evidence,
                (relation.target_column,),
                evidence_strength=relation.coverage,
            ))

    for name, cardinality in cardinalities.items():
        col_semantic = semantics[name]
        coverage = cardinality.observed_count / cardinality.row_count if cardinality.row_count else 0.0
        generalization = _generalization_support(cardinality.observed_count)
        has_group_relation = any(rel.kind == "groups_observations" for rel in inferred[name])
        if col_semantic.role == "measure":
            # A measure can only be attached to a named grain when that grain
            # has meaningful sample support. Otherwise its observed level is
            # simply the row, and attaching it to a coincidentally unique
            # column would overstate what the data demonstrates.
            supported_grain = (
                grain.columns
                if grain.status == "estimated"
                and grain.confidence >= 0.75
                and cardinality.row_count >= 20
                else ()
            )
            col_evidence = Evidence(
                "numeric_measure_at_observation_grain",
                f"numeric column observed across {cardinality.observed_count} non-missing rows",
                {"observed_count": cardinality.observed_count, "grain": supported_grain},
            )
            confidence, components = _score(
                {"numeric_type": 1.0, "semantic_support": col_semantic.confidence,
                 "coverage": coverage, "generalization": generalization},
                {"numeric_type": 0.45, "semantic_support": 0.20,
                 "coverage": 0.20, "generalization": 0.15},
            )
            add(name, ColumnRelationshipContext(
                "measure_at_grain",
                confidence,
                (col_evidence,),
                supported_grain,
                coverage,
                confidence_components=components,
            ))
        elif logical_types[name] == "temporal":
            col_evidence = Evidence(
                "temporal_observation_attribute",
                f"datetime-typed column with {cardinality.observed_count} non-missing values",
                {"observed_count": cardinality.observed_count, "missing_count": cardinality.row_count - cardinality.observed_count},
            )
            confidence, components = _score(
                {"datetime_type": 1.0, "semantic_support": col_semantic.confidence,
                 "coverage": coverage, "generalization": generalization},
                {"datetime_type": 0.55, "semantic_support": 0.10,
                 "coverage": 0.20, "generalization": 0.15},
            )
            add(name, ColumnRelationshipContext(
                "temporal_attribute",
                confidence,
                (col_evidence,),
                grain.columns,
                coverage,
                confidence_components=components,
            ))
        elif col_semantic.role in {"dimension", "categorical", "boolean"}:
            ratio = cardinality.uniqueness_ratio or 0.0
            if cardinality.unique_count > 0 and ratio < 1 and not has_group_relation:
                col_evidence = Evidence(
                    "reusable_values_across_observations",
                    f"{cardinality.unique_count} observed values reused across {cardinality.observed_count} rows",
                    {
                        "unique_count": cardinality.unique_count,
                        "observed_count": cardinality.observed_count,
                        "uniqueness_ratio": ratio,
                    },
                )
                reuse = 1 - ratio
                group_shape = min(1.0, (cardinality.average_records_per_value or 1.0) / 2.0)
                confidence, components = _score(
                    {"reuse": reuse, "coverage": coverage,
                     "group_shape": group_shape, "generalization": generalization},
                    {"reuse": 0.50, "coverage": 0.20,
                     "group_shape": 0.15, "generalization": 0.15},
                )
                add(name, ColumnRelationshipContext(
                    "groups_observations",
                    confidence,
                    (col_evidence,),
                    evidence_strength=1 - ratio,
                    confidence_components=components,
                ))
        elif col_semantic.role == "identifier" and cardinality.unique_count > 1 and not has_group_relation:
            ratio = cardinality.uniqueness_ratio or 0.0
            if ratio < 1:
                col_evidence = Evidence(
                    "repeated_identifier_values",
                    f"{cardinality.unique_count} identifier-like values reused across {cardinality.observed_count} rows",
                    {"unique_count": cardinality.unique_count, "observed_count": cardinality.observed_count, "uniqueness_ratio": ratio},
                )
                confidence, components = _score(
                    {"reuse": 1 - ratio, "coverage": coverage,
                     "generalization": generalization,
                     "semantic_support": col_semantic.confidence},
                    {"reuse": 0.50, "coverage": 0.20,
                     "generalization": 0.15, "semantic_support": 0.15},
                )
                add(name, ColumnRelationshipContext(
                    "groups_observations",
                    confidence,
                    (col_evidence,),
                    evidence_strength=1 - ratio,
                    confidence_components=components,
                ))
    return {name: tuple(relations) for name, relations in inferred.items()}


def detect_relationships(
    frame: pd.DataFrame,
    roles: dict[str, str],
    max_rows: int = 100_000,
    candidate_keys: tuple[KeyCandidate, ...] = (),
    grain: GrainContext | None = None,
    max_relationships: int = 40,
    max_relationship_columns: int = 40,
) -> tuple[RelationshipContext, ...]:
    """Find observed value mappings and repeated group-to-entity links.

    Directional mapping candidates must vary before they count toward the
    column budget. Sources must also reuse values, but targets may be unique.
    Mapping repetition and sample support use complete pairs before deduplication.

    One-to-many links require an observed candidate key on the entity side,
    with each entity mapping to one repeated group value. Column names do not
    establish a relationship.
    """
    if (
        len(frame) == 0
        or len(frame) > max_rows
        or max_relationships <= 0
        or max_relationship_columns <= 0
    ):
        return ()
    search_columns = min(max_relationship_columns, max(8, math.ceil(math.sqrt(max_relationships * 4))))
    max_distinct = min(500, max(20, len(frame) // 2))

    @cache
    def distinct_count(name: str) -> int:
        return _nunique(frame[name])

    @cache
    def non_null_count(name: str) -> int:
        return int(frame[name].notna().sum())

    def rank(name: str) -> tuple[int, str]:
        return distinct_count(name), name

    source_observed_counts: dict[str, int] = {}
    eligible_targets: list[str] = []
    for name, role in roles.items():
        if role == "unknown":
            continue
        column_distinct = distinct_count(name)
        if not 2 <= column_distinct <= max_distinct:
            continue
        eligible_targets.append(name)
        if role in {"identifier", "dimension", "categorical", "boolean", "text", "temporal"}:
            observed = non_null_count(name)
            # A unique determinant maps trivially to every row-level value.
            if column_distinct < observed:
                source_observed_counts[name] = observed

    mapping_sources = sorted(source_observed_counts, key=rank)[:search_columns]
    mapping_targets = sorted(eligible_targets, key=rank)[:search_columns]
    results: list[RelationshipContext] = []
    for source in mapping_sources:
        source_values = distinct_count(source)
        for target in mapping_targets:
            if source == target:
                continue
            try:
                paired = frame[[source, target]].dropna()
                pairs = paired.drop_duplicates()
            except (TypeError, ValueError):
                continue
            mapping_counts = pairs.groupby(pairs[source], dropna=True, observed=True, sort=False)[target].nunique()
            unique_mapping = int(mapping_counts.eq(1).sum())
            coverage = unique_mapping / source_values
            affected_groups = int(mapping_counts.gt(1).sum())
            violations = int((mapping_counts - 1).clip(lower=0).sum())
            paired_rows = len(paired)
            missing_pairs = len(frame) - paired_rows
            if coverage >= .98:
                target_values = distinct_count(target)
                exact_mapping = unique_mapping == source_values and not violations and not missing_pairs
                # Rows without a target do not support repetition or generalization.
                repeated_fraction = (paired_rows - len(mapping_counts)) / paired_rows
                confidence, components = _score(
                    {"mapping_coverage": coverage, "repeated_determinant_support": repeated_fraction,
                     "generalization": _generalization_support(paired_rows)},
                    {"mapping_coverage": 0.55, "repeated_determinant_support": 0.25,
                     "generalization": 0.20},
                )
                results.append(RelationshipContext(
                    source, target,
                    "functional_dependency" if exact_mapping else "approximate_mapping",
                    coverage,
                    confidence,
                    (Evidence("value_mapping", f"{coverage:.1%} of observed {source} values map to one {target} value", {"source_distinct": int(source_values), "target_distinct": int(target_values), "coverage": coverage, "violation_count": violations, "affected_groups": affected_groups, "paired_row_count": paired_rows, "missing_pair_count": missing_pairs}),),
                    confidence_components=components,
                    violation_count=violations,
                    affected_groups=affected_groups,
                    paired_row_count=paired_rows,
                    missing_pair_count=missing_pairs,
                    mapping_cardinality=(
                        "one_to_one" if source_values == target_values else "many_to_one"
                    ) if exact_mapping else None,
                ))
    dependency_edges = {
        (relation.source_column, relation.target_column): relation
        for relation in results if relation.kind == "functional_dependency"
    }
    known_one_to_one = {
        frozenset((relation.source_column, relation.target_column))
        for relation in results if relation.kind == "one_to_one"
    }
    for (source, target), forward in tuple(dependency_edges.items()):
        reverse = dependency_edges.get((target, source))
        pair = frozenset((source, target))
        if reverse is None or pair in known_one_to_one:
            continue
        forward_details = forward.evidence[0].details
        distinct = forward_details.get("source_distinct")
        if not isinstance(distinct, int) or distinct != forward_details.get("target_distinct"):
            continue
        coverage = min(forward.coverage, reverse.coverage)
        # Both directions have already passed the reused-value source filter.
        observed_count = min(source_observed_counts[source], source_observed_counts[target])
        repeated_fraction = max(0.0, (observed_count - distinct) / observed_count) if observed_count else 0.0
        confidence, components = _score(
            {"mapping_coverage": coverage, "repeated_value_support": repeated_fraction,
             "generalization": _generalization_support(observed_count)},
            {"mapping_coverage": 0.55, "repeated_value_support": 0.25,
             "generalization": 0.20},
        )
        results.append(RelationshipContext(
            source,
            target,
            "one_to_one",
            coverage,
            confidence,
            (Evidence(
                "bijective_value_mapping",
                f"each observed value maps one-to-one between {source} and {target}",
                {"distinct_values": distinct, "coverage": coverage},
            ),),
            confidence_components=components,
            paired_row_count=forward.paired_row_count,
            mapping_cardinality="one_to_one",
        ))
        known_one_to_one.add(pair)
    # Repeated group values mapping uniquely to observed entity keys support
    # a one-to-many link. The key must be established by value uniqueness.
    single_keys = [
        key.columns[0] for key in candidate_keys
        if key.kind == "single" and len(key.columns) == 1
        and key.verified_unique
        and (
            roles.get(key.columns[0]) == "identifier"
            or (grain is not None and key.columns[0] in grain.columns)
        )
    ]
    # A group needs multiple distinct values and at least one reused value.
    eligible_groups = sorted(
        (
            name for name, role in roles.items()
            if role in {"identifier", "dimension", "categorical", "boolean"}
            and 2 <= distinct_count(name) < non_null_count(name)
        ),
        key=lambda name: (roles[name] != "identifier", rank(name)),
    )[:search_columns]
    for entity in sorted(single_keys)[:search_columns]:
        entity_count = distinct_count(entity)
        if entity_count < 2:
            continue
        for group in sorted(eligible_groups):
            if group == entity:
                continue
            group_count = distinct_count(group)
            if group_count < 2 or group_count >= entity_count:
                continue
            try:
                pairs = frame[[group, entity]].dropna().drop_duplicates()
            except (TypeError, ValueError):
                continue
            if pairs.empty:
                continue
            entity_group_counts = pairs.groupby(pairs[entity], dropna=True, observed=True, sort=False)[group].nunique()
            coverage = float(entity_group_counts.eq(1).sum() / entity_count)
            if coverage < 1.0:
                continue
            per_group = pairs.groupby(pairs[group], dropna=True, observed=True, sort=False)[entity].nunique()
            if per_group.empty or int(per_group.max()) <= 1:
                continue
            group_reuse = max(0.0, (entity_count - group_count) / entity_count)
            paired_rows = int(frame[[group, entity]].notna().all(axis=1).sum())
            missing_pairs = len(frame) - paired_rows
            confidence, components = _score(
                {"mapping_coverage": coverage, "group_reuse": group_reuse,
                 "generalization": _generalization_support(entity_count)},
                {"mapping_coverage": 0.55, "group_reuse": 0.25,
                 "generalization": 0.20},
            )
            results.append(RelationshipContext(
                group,
                entity,
                "one_to_many",
                coverage,
                confidence,
                (Evidence(
                    "entity_group_mapping",
                    f"{coverage:.1%} of observed {entity} values map to one {group} value; "
                    f"{entity_count:,} entity values occur across {group_count:,} groups",
                    {
                        "entity_distinct": entity_count,
                        "group_distinct": group_count,
                        "average_entities_per_group": float(per_group.mean()),
                        "minimum_entities_per_group": int(per_group.min()),
                        "maximum_entities_per_group": int(per_group.max()),
                        "coverage": coverage,
                        "paired_row_count": paired_rows,
                        "missing_pair_count": missing_pairs,
                    },
                ),),
                confidence_components=components,
                paired_row_count=paired_rows,
                missing_pair_count=missing_pairs,
                mapping_cardinality="one_to_many",
            ))

    # Keep a deterministic orientation for two-way functional dependencies.
    # Retaining this existing relationship kind preserves the public snapshot;
    # renderers may prefer the more specific one-to-one summary.
    functional_dependencies: dict[frozenset[str], RelationshipContext] = {}
    retained = []
    for relation in results:
        if relation.kind != "functional_dependency":
            retained.append(relation)
            continue
        pair = frozenset((relation.source_column, relation.target_column))
        current = functional_dependencies.get(pair)
        if current is None or relation.source_column < current.source_column:
            functional_dependencies[pair] = relation
    retained.extend(functional_dependencies.values())

    # Preserve distinct relationship kinds where both are independently useful.
    deduped: dict[tuple[str, str, str], RelationshipContext] = {}
    for relation in retained:
        key = (relation.source_column, relation.target_column, relation.kind)
        current = deduped.get(key)
        if current is None or relation.coverage > current.coverage:
            deduped[key] = relation
    priority = {"one_to_many": 0, "one_to_one": 1, "functional_dependency": 2, "approximate_mapping": 3}
    ranked = sorted(
        deduped.values(),
        key=lambda r: (priority.get(r.kind, 4), -r.coverage, -r.confidence, r.source_column, r.target_column),
    )[:max_relationships]
    return tuple(sorted(ranked, key=lambda r: (r.source_column, r.target_column, r.kind)))


def _col_observed_count(col: ColumnContext, row_count: int) -> int:
    if col.cardinality is not None:
        return col.cardinality.observed_count
    return max(0, row_count - col.statistics.missing_count)


class TemporalMeasureFact(NamedTuple):
    """Observed repeated-timestamp single-value constancy for an additive measure."""

    temporal_column: str
    measure_column: str
    paired_count: int
    measure_observed_count: int
    constant_timestamp_count: int
    conflicting_timestamp_count: int = 0
    temporal_distinct_count: int | None = None


class EntityTemporalMeasureFact(NamedTuple):
    """Observed repeated-timestamp constancy scoped to rows with a non-null entity ID."""

    entity_column: str
    temporal_column: str
    measure_column: str
    paired_count: int
    measure_observed_count: int
    constant_timestamp_count: int
    conflicting_timestamp_count: int = 0
    temporal_distinct_count: int | None = None


class MetricGrainFacts(NamedTuple):
    """Observed entity-grain and temporal-grain measure facts and scan limits."""

    entity_constant_measures: frozenset[tuple[str, str]] = frozenset()
    entity_determinants: frozenset[tuple[str, str]] = frozenset()
    multi_parent_pairs: frozenset[tuple[str, str]] = frozenset()
    partially_covered_measures: frozenset[str] = frozenset()
    skip_reason: str | None = None
    unchecked_measures: tuple[tuple[str, str], ...] = ()
    measure_pair_counts: tuple[tuple[str, str, int], ...] = ()
    entities_without_measure: tuple[tuple[str, str, int], ...] = ()
    temporal_repeated_measures: tuple[TemporalMeasureFact, ...] = ()
    unchecked_temporal_measures: tuple[tuple[str, str], ...] = ()
    entity_temporal_repeated_measures: tuple[EntityTemporalMeasureFact, ...] = ()
    entity_unchecked_temporal_measures: tuple[tuple[str, str, str], ...] = ()


class _PreparedTemporalGroups(NamedTuple):
    all_codes: np.ndarray
    valid_ts_mask: np.ndarray
    base_mask: np.ndarray | None
    base_count: int
    distinct_ts_count: int
    sorted_pos: np.ndarray
    sorted_codes: np.ndarray
    sorted_group_id: np.ndarray
    num_groups: int


def _prepare_temporal_groups(series: pd.Series) -> _PreparedTemporalGroups:
    codes, uniques = pd.factorize(series, use_na_sentinel=True)
    codes_arr = np.asarray(codes, dtype=np.intp)
    valid_ts_mask = codes_arr >= 0
    base_count = int(len(codes_arr))
    distinct_ts_count = int(len(uniques))
    valid_idx = np.flatnonzero(valid_ts_mask)
    if len(valid_idx) == 0:
        empty = np.empty(0, dtype=np.intp)
        return _PreparedTemporalGroups(
            codes_arr, valid_ts_mask, None, base_count, distinct_ts_count, empty, empty, empty, 0
        )
    ts_counts = np.bincount(codes_arr[valid_idx])
    cand_pos = valid_idx[ts_counts[codes_arr[valid_idx]] >= 2]
    if len(cand_pos) == 0:
        empty = np.empty(0, dtype=np.intp)
        return _PreparedTemporalGroups(
            codes_arr, valid_ts_mask, None, base_count, distinct_ts_count, empty, empty, empty, 0
        )
    cand_codes = codes_arr[cand_pos]
    order = np.argsort(cand_codes, kind="mergesort")
    sorted_pos = cand_pos[order]
    sorted_codes = cand_codes[order]
    is_new = np.empty(len(sorted_codes), dtype=bool)
    is_new[0] = True
    is_new[1:] = sorted_codes[1:] != sorted_codes[:-1]
    sorted_group_id = np.cumsum(is_new, dtype=np.intp) - 1
    num_groups = int(sorted_group_id[-1]) + 1
    return _PreparedTemporalGroups(
        codes_arr,
        valid_ts_mask,
        None,
        base_count,
        distinct_ts_count,
        sorted_pos,
        sorted_codes,
        sorted_group_id,
        num_groups,
    )


def _filter_prepared_temporal_groups(
    prepared: _PreparedTemporalGroups,
    row_filter: np.ndarray,
) -> _PreparedTemporalGroups:
    filtered_valid_mask = prepared.valid_ts_mask & row_filter
    base_count = int(row_filter.sum())
    filtered_distinct = (
        int((np.bincount(prepared.all_codes[filtered_valid_mask]) > 0).sum())
        if filtered_valid_mask.any()
        else 0
    )
    if len(prepared.sorted_pos) == 0 or not filtered_valid_mask.any():
        empty = np.empty(0, dtype=np.intp)
        return _PreparedTemporalGroups(
            prepared.all_codes,
            filtered_valid_mask,
            row_filter,
            base_count,
            filtered_distinct,
            empty,
            empty,
            empty,
            0,
        )
    keep = row_filter[prepared.sorted_pos]
    sub_pos = prepared.sorted_pos[keep]
    if len(sub_pos) < 2:
        empty = np.empty(0, dtype=np.intp)
        return _PreparedTemporalGroups(
            prepared.all_codes,
            filtered_valid_mask,
            row_filter,
            base_count,
            filtered_distinct,
            empty,
            empty,
            empty,
            0,
        )
    sub_codes = prepared.sorted_codes[keep]
    same_next = sub_codes[1:] == sub_codes[:-1]
    if not same_next.any():
        empty = np.empty(0, dtype=np.intp)
        return _PreparedTemporalGroups(
            prepared.all_codes,
            filtered_valid_mask,
            row_filter,
            base_count,
            filtered_distinct,
            empty,
            empty,
            empty,
            0,
        )
    is_new_raw = np.empty(len(sub_codes), dtype=bool)
    is_new_raw[0] = True
    is_new_raw[1:] = ~same_next
    starts = np.flatnonzero(is_new_raw)
    ends = np.append(starts[1:], len(sub_codes))
    multi_run = (ends - starts) >= 2
    if multi_run.all():
        cand_pos = sub_pos
        cand_codes = sub_codes
        sorted_group_id = np.cumsum(is_new_raw, dtype=np.intp) - 1
        num_groups = int(sorted_group_id[-1]) + 1
    else:
        run_id_raw = np.cumsum(is_new_raw, dtype=np.intp) - 1
        in_multi = multi_run[run_id_raw]
        cand_pos = sub_pos[in_multi]
        cand_codes = sub_codes[in_multi]
        is_new = np.empty(len(cand_codes), dtype=bool)
        is_new[0] = True
        is_new[1:] = cand_codes[1:] != cand_codes[:-1]
        sorted_group_id = np.cumsum(is_new, dtype=np.intp) - 1
        num_groups = int(sorted_group_id[-1]) + 1
    return _PreparedTemporalGroups(
        prepared.all_codes,
        filtered_valid_mask,
        row_filter,
        base_count,
        filtered_distinct,
        cand_pos,
        cand_codes,
        sorted_group_id,
        num_groups,
    )


def _measure_values_array(series: pd.Series) -> np.ndarray:
    if isinstance(series.dtype, np.dtype):
        return series.to_numpy(copy=False)
    arr = series.to_numpy(copy=False)
    if isinstance(arr, np.ndarray):
        # Preserve lossless Python ints for nullable Int64/UInt64 with pd.NA (pandas coerces to float64).
        if pd.api.types.is_integer_dtype(series.dtype) and arr.dtype.kind not in ("i", "u"):
            return np.asarray(series.to_numpy(dtype=object))
        return arr
    return np.asarray(series.to_numpy(dtype=object))


def _evaluate_temporal_measure(
    prepared: _PreparedTemporalGroups,
    m_vals: np.ndarray,
    m_notna: np.ndarray | None,
) -> tuple[int, int, int, int] | None:
    if len(prepared.sorted_pos) == 0:
        return None
    if m_notna is None:
        sorted_vals = m_vals[prepared.sorted_pos]
        same_group = prepared.sorted_codes[1:] == prepared.sorted_codes[:-1]
        diffs = np.asarray(sorted_vals[1:] != sorted_vals[:-1], dtype=bool) & same_group
        if not diffs.any():
            constant_ts = prepared.num_groups
            conflicting_ts = 0
        else:
            conflicts = np.bincount(
                prepared.sorted_group_id[:-1],
                weights=diffs,
                minlength=prepared.num_groups,
            )
            conflicting_ts = int((conflicts > 0).sum())
            constant_ts = prepared.num_groups - conflicting_ts
        if constant_ts == 0:
            return None
        paired_count = int(prepared.valid_ts_mask.sum())
        return paired_count, prepared.base_count, constant_ts, conflicting_ts

    active_mask = m_notna if prepared.base_mask is None else (m_notna & prepared.base_mask)
    keep = m_notna[prepared.sorted_pos]
    sub_pos = prepared.sorted_pos[keep]
    if len(sub_pos) < 2:
        return None
    sub_codes = prepared.sorted_codes[keep]
    same_group = sub_codes[1:] == sub_codes[:-1]
    if not same_group.any():
        return None
    is_new = np.empty(len(sub_codes), dtype=bool)
    is_new[0] = True
    is_new[1:] = ~same_group
    run_id = np.cumsum(is_new, dtype=np.intp) - 1
    num_runs = int(run_id[-1]) + 1
    starts = np.flatnonzero(is_new)
    ends = np.append(starts[1:], len(sub_codes))
    multi = (ends - starts) >= 2
    if not multi.any():
        return None
    sub_vals = m_vals[sub_pos]
    diffs = np.asarray(sub_vals[1:] != sub_vals[:-1], dtype=bool) & same_group
    if not diffs.any():
        constant_ts = int(multi.sum())
        conflicting_ts = 0
    else:
        conflict_runs = (
            np.bincount(run_id[:-1], weights=diffs, minlength=num_runs) > 0
        )
        constant_ts = int((multi & ~conflict_runs).sum())
        conflicting_ts = int((multi & conflict_runs).sum())
    if constant_ts == 0:
        return None
    observed_count = int(active_mask.sum())
    paired_count = int((active_mask & prepared.valid_ts_mask).sum())
    return paired_count, observed_count, constant_ts, conflicting_ts


def detect_metric_grain_facts(
    frame: pd.DataFrame,
    columns: Sequence[ColumnContext],
    relationships: Sequence[RelationshipContext],
    *,
    max_rows: int = 100_000,
    max_columns: int = 40,
) -> MetricGrainFacts:
    """Collect entity- and temporal-grain measure constancy, determinant, and multi-parent facts.

    All exact groupby scans are bounded by ``max_rows`` and ``max_columns`` (at most
    ``max_columns`` identifiers, ``max_columns`` temporal columns, and ``max_columns``
    additive measures). Also returns the names of measures that repeat under an
    incomplete entity determinant, temporal repetition ambiguity facts, and any scan
    skip or per-measure truncation reasons. Pair counts record joint observations among
    the bounded additive measures; absent pairs were not checked, rather than observed
    to have zero overlap. Entities without a measure are counted only for identifier
    and measure pairs inside the scan limits and are reported only when observed.
    """
    row_count = len(frame)
    if row_count == 0:
        return MetricGrainFacts()
    if row_count > max_rows:
        return MetricGrainFacts(skip_reason="max_exact_rows")
    if max_columns <= 0:
        return MetricGrainFacts(skip_reason="zero_relationship_columns")

    all_identifiers = sorted(
        (
            col
            for col in columns
            if col.semantic.role == "identifier"
            and col.statistics.distinct_count >= 2
            and _col_observed_count(col, row_count) > 0
        ),
        key=lambda col: col.name,
    )
    identifiers = all_identifiers[:max_columns]
    repeating_id_names = {
        col.name
        for col in identifiers
        if col.statistics.distinct_count < _col_observed_count(col, row_count)
    }
    all_additive_measures = sorted(
        (
            col
            for col in columns
            if col.semantic.role == "measure"
            and _col_observed_count(col, row_count) > 0
            and any(rec.operation == "SUM" and rec.disposition == "recommended" for rec in col.recommendations)
        ),
        key=lambda col: col.name,
    )
    additive_measures = all_additive_measures[:max_columns]

    # Cache one presence mask per selected measure rather than rebuilding it
    # for each pair. The same row and column limits bound this observation scan.
    measure_presence: dict[str, pd.Series] = {}
    for col in additive_measures:
        try:
            measure_presence[col.name] = frame[col.name].notna()
        except (TypeError, ValueError):
            continue
    measure_pair_counts = tuple(
        (left, right, int((measure_presence[left] & measure_presence[right]).sum()))
        for left, right in combinations(measure_presence, 2)
    )

    unchecked_measures: dict[str, str] = {}
    skipped_repeating_ids = any(
        col.statistics.distinct_count < _col_observed_count(col, row_count)
        for col in all_identifiers[max_columns:]
    )
    if skipped_repeating_ids:
        for col in all_additive_measures:
            unchecked_measures[col.name] = "max_relationship_columns"
    elif repeating_id_names:
        for col in all_additive_measures[max_columns:]:
            unchecked_measures[col.name] = "max_relationship_columns"

    entity_constant_measures: set[tuple[str, str]] = set()
    partially_covered_measures: set[str] = set()
    entities_without_measure: list[tuple[str, str, int]] = []
    for entity_col in identifiers:
        repeats = entity_col.name in repeating_id_names
        for measure_col in additive_measures:
            has_missing_measure = measure_col.statistics.missing_count > 0
            if not repeats and not has_missing_measure:
                continue
            try:
                paired = frame[[entity_col.name, measure_col.name]].dropna()
                group_sizes = (
                    paired.groupby(paired[entity_col.name], dropna=True, observed=True, sort=False).size()
                    if repeats
                    else None
                )
                if has_missing_measure:
                    observed_entities = len(paired) if group_sizes is None else len(group_sizes)
                    missing_entities = entity_col.statistics.distinct_count - observed_entities
                    if missing_entities > 0:
                        entities_without_measure.append((entity_col.name, measure_col.name, missing_entities))
                if group_sizes is None or group_sizes.empty or int(group_sizes.max()) < 2:
                    continue
                distinct_pairs = paired.drop_duplicates()
                distinct_per_entity = (
                    distinct_pairs.groupby(
                        distinct_pairs[entity_col.name], dropna=True, observed=True, sort=False
                    )[measure_col.name]
                    .nunique()
                )
            except (TypeError, ValueError):
                unchecked_measures.setdefault(measure_col.name, "unsupported")
                continue
            if not distinct_per_entity.empty and int(distinct_per_entity.max()) == 1:
                if len(paired) == _col_observed_count(measure_col, row_count):
                    entity_constant_measures.add((entity_col.name, measure_col.name))
                else:
                    partially_covered_measures.add(measure_col.name)

    entity_determinants: set[tuple[str, str]] = set()
    determinant_names = sorted({entity_name for entity_name, _ in entity_constant_measures})
    for det_name in determinant_names:
        for target_col in identifiers:
            if target_col.name == det_name:
                continue
            try:
                id_pairs = frame[[det_name, target_col.name]].dropna().drop_duplicates()
                if id_pairs.empty:
                    continue
                target_per_det = id_pairs.groupby(
                    id_pairs[det_name], dropna=True, observed=True, sort=False
                )[target_col.name].nunique()
            except (TypeError, ValueError):
                continue
            if not target_per_det.empty and int(target_per_det.max()) == 1:
                entity_determinants.add((det_name, target_col.name))

    multi_parent_pairs: set[tuple[str, str]] = set()
    col_names = {col.name for col in columns}
    for rel in relationships:
        if rel.kind == "one_to_many":
            parent_name, child_name = rel.source_column, rel.target_column
        elif rel.kind in {"functional_dependency", "approximate_mapping"}:
            parent_name, child_name = rel.target_column, rel.source_column
        else:
            continue
        if parent_name not in col_names or child_name not in col_names:
            continue
        try:
            paired = frame[[parent_name, child_name]].dropna().drop_duplicates()
            if paired.empty:
                continue
            parents_per_child = paired.groupby(
                paired[child_name], dropna=True, observed=True, sort=False
            )[parent_name].nunique()
        except (TypeError, ValueError):
            continue
        if not parents_per_child.empty and int(parents_per_child.max()) > 1:
            multi_parent_pairs.add((parent_name, child_name))

    all_temporals = sorted(
        (
            col
            for col in columns
            if col.semantic.role == "temporal"
            and col.statistics.distinct_count >= 1
            and _col_observed_count(col, row_count) > 0
        ),
        key=lambda col: col.name,
    )
    temporals = all_temporals[:max_columns]
    repeating_temporal_names = {
        col.name
        for col in temporals
        if col.statistics.distinct_count < _col_observed_count(col, row_count)
    }
    unchecked_temporal_measures: dict[str, set[str]] = {}
    entity_unchecked_temporal_measures: dict[tuple[str, str], set[str]] = {}
    skipped_repeating_temporals = any(
        col.statistics.distinct_count < _col_observed_count(col, row_count)
        for col in all_temporals[max_columns:]
    )
    missing_identifiers = [col for col in identifiers if col.statistics.missing_count > 0]
    if skipped_repeating_temporals:
        for col in all_additive_measures:
            unchecked_temporal_measures.setdefault(col.name, set()).add("max_relationship_columns")
            for id_col in missing_identifiers:
                entity_unchecked_temporal_measures.setdefault(
                    (id_col.name, col.name), set()
                ).add("max_relationship_columns")
    elif repeating_temporal_names:
        for col in all_additive_measures[max_columns:]:
            unchecked_temporal_measures.setdefault(col.name, set()).add("max_relationship_columns")
            for id_col in missing_identifiers:
                entity_unchecked_temporal_measures.setdefault(
                    (id_col.name, col.name), set()
                ).add("max_relationship_columns")

    if repeating_temporal_names or skipped_repeating_temporals:
        for id_col in all_identifiers[max_columns:]:
            if id_col.statistics.missing_count > 0:
                for col in all_additive_measures:
                    entity_unchecked_temporal_measures.setdefault(
                        (id_col.name, col.name), set()
                    ).add("max_relationship_columns")

    prepared_temporals: dict[str, _PreparedTemporalGroups] = {}
    for temporal_col in temporals:
        if temporal_col.name not in repeating_temporal_names:
            continue
        try:
            prepared_temporals[temporal_col.name] = _prepare_temporal_groups(frame[temporal_col.name])
        except (TypeError, ValueError):
            for measure_col in additive_measures:
                unchecked_temporal_measures.setdefault(measure_col.name, set()).add("unsupported")
                for id_col in missing_identifiers:
                    entity_unchecked_temporal_measures.setdefault(
                        (id_col.name, measure_col.name), set()
                    ).add("unsupported")

    measure_arrays: dict[str, tuple[np.ndarray, np.ndarray | None]] = {}
    if prepared_temporals:
        for measure_col in additive_measures:
            has_missing = measure_col.statistics.missing_count > 0
            try:
                m_vals = _measure_values_array(frame[measure_col.name])
                m_notna: np.ndarray | None = None
                if has_missing:
                    presence = measure_presence.get(measure_col.name)
                    if presence is None:
                        presence = frame[measure_col.name].notna()
                    m_notna = presence.to_numpy(dtype=bool, copy=False)
                measure_arrays[measure_col.name] = (m_vals, m_notna)
            except (TypeError, ValueError):
                unchecked_temporal_measures.setdefault(measure_col.name, set()).add("unsupported")
                for id_col in missing_identifiers:
                    entity_unchecked_temporal_measures.setdefault(
                        (id_col.name, measure_col.name), set()
                    ).add("unsupported")

    pair_count = len(prepared_temporals) * len(measure_arrays)
    entity_budget = max_columns * max_columns
    max_scanned_entities = (entity_budget // pair_count) if pair_count > 0 else len(missing_identifiers)
    scanned_missing_identifiers = missing_identifiers[:max_scanned_entities]
    for id_col in missing_identifiers[max_scanned_entities:]:
        for col in all_additive_measures:
            entity_unchecked_temporal_measures.setdefault(
                (id_col.name, col.name), set()
            ).add("max_relationship_columns")

    entity_masks: dict[str, np.ndarray] = {}
    if prepared_temporals and scanned_missing_identifiers:
        for id_col in scanned_missing_identifiers:
            try:
                entity_masks[id_col.name] = frame[id_col.name].notna().to_numpy(dtype=bool, copy=False)
            except (TypeError, ValueError):
                for measure_col in additive_measures:
                    entity_unchecked_temporal_measures.setdefault(
                        (id_col.name, measure_col.name), set()
                    ).add("unsupported")

    temporal_repeated_measures: list[TemporalMeasureFact] = []
    entity_temporal_repeated_measures: list[EntityTemporalMeasureFact] = []
    for temporal_name, prepared in prepared_temporals.items():
        if len(prepared.sorted_pos) == 0:
            continue
        for measure_name, (m_vals, m_notna) in measure_arrays.items():
            try:
                result = _evaluate_temporal_measure(prepared, m_vals, m_notna)
            except (TypeError, ValueError):
                unchecked_temporal_measures.setdefault(measure_name, set()).add("unsupported")
            else:
                if result is not None:
                    paired_count, observed_count, constant_ts, conflicting_ts = result
                    temporal_repeated_measures.append(
                        TemporalMeasureFact(
                            temporal_column=temporal_name,
                            measure_column=measure_name,
                            paired_count=paired_count,
                            measure_observed_count=observed_count,
                            constant_timestamp_count=constant_ts,
                            conflicting_timestamp_count=conflicting_ts,
                            temporal_distinct_count=prepared.distinct_ts_count,
                        )
                    )
        for id_name, id_mask in entity_masks.items():
            filtered_prepared = _filter_prepared_temporal_groups(prepared, id_mask)
            if len(filtered_prepared.sorted_pos) == 0:
                continue
            for measure_name, (m_vals, m_notna) in measure_arrays.items():
                try:
                    id_result = _evaluate_temporal_measure(filtered_prepared, m_vals, m_notna)
                except (TypeError, ValueError):
                    entity_unchecked_temporal_measures.setdefault(
                        (id_name, measure_name), set()
                    ).add("unsupported")
                else:
                    if id_result is not None:
                        paired_count, observed_count, constant_ts, conflicting_ts = id_result
                        entity_temporal_repeated_measures.append(
                            EntityTemporalMeasureFact(
                                entity_column=id_name,
                                temporal_column=temporal_name,
                                measure_column=measure_name,
                                paired_count=paired_count,
                                measure_observed_count=observed_count,
                                constant_timestamp_count=constant_ts,
                                conflicting_timestamp_count=conflicting_ts,
                                temporal_distinct_count=filtered_prepared.distinct_ts_count,
                            )
                        )

    return MetricGrainFacts(
        frozenset(entity_constant_measures),
        frozenset(entity_determinants),
        frozenset(multi_parent_pairs),
        frozenset(partially_covered_measures),
        None,
        tuple(sorted(unchecked_measures.items())),
        measure_pair_counts,
        tuple(entities_without_measure),
        tuple(sorted(temporal_repeated_measures)),
        tuple(
            sorted(
                (measure_name, reason)
                for measure_name, reasons in unchecked_temporal_measures.items()
                for reason in reasons
            )
        ),
        tuple(sorted(entity_temporal_repeated_measures)),
        tuple(
            sorted(
                (id_name, m_name, reason)
                for (id_name, m_name), reasons in entity_unchecked_temporal_measures.items()
                for reason in reasons
            )
        ),
    )
