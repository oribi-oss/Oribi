"""Public inspection API and pipeline orchestration."""

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, replace
from numbers import Integral
from typing import cast

import pandas as pd

from .exceptions import InvalidInputError
from .models.context import ColumnContext, DatasetContext
from .models.evidence import CategoricalContext, RelationshipContext, Warning
from .models.profile import DatasetProfile, IndexContext
from .profiling.cardinality import profile_cardinality
from .profiling.columns import profile_column
from .profiling.measure_pairs import declared_measure_relationships
from .profiling.observations import AnalysisSession, ColumnObservation
from .profiling.relationships import (
    count_shared_measure_entities,
    detect_metric_grain_facts,
    detect_relationships,
    detect_temporal_measure_grain,
    infer_column_relationships,
)
from .profiling.temporal import temporal_gap_warnings
from .reasoning.keys import detect_keys
from .reasoning.metrics import infer_metrics, is_additive_measure
from .reasoning.numeric_semantic import infer_numeric_types
from .reasoning.rules import (
    dataset_warnings,
    has_additivity_restriction,
    qualify_repeated_measure_aggregations,
    reason_column,
)
from .reasoning.semantic import (
    column_name_words,
    has_explicit_identifier_name,
    has_running_total_name,
    infer_semantic,
)
from .reasoning.summaries import summary_recommendations


@dataclass(frozen=True)
class ProfileOptions:
    """Controls profiling work while keeping results deterministic.

    ``max_exact_rows`` limits numeric quantiles, composite-key searches, and
    observed relationship scans. Above the limit these calculations are
    skipped. At or below it they still depend on the other profile options
    and on eligible input.
    """

    top_k: int = 10
    include_quantiles: bool = True
    max_exact_rows: int = 100_000
    max_key_columns: int = 8
    max_relationships: int = 40
    max_relationship_columns: int = 40
    max_gap_examples: int = 3
    max_gap_warnings: int = 10

    def __post_init__(self) -> None:
        if type(self.include_quantiles) is not bool:
            raise ValueError("include_quantiles must be a boolean")
        for name in ("top_k", "max_exact_rows", "max_key_columns", "max_relationships",
                     "max_relationship_columns", "max_gap_examples", "max_gap_warnings"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral):
                raise ValueError(f"{name} must be an integer")
            object.__setattr__(self, name, int(value))
        for name, minimum in (("top_k", 0), ("max_exact_rows", 1), ("max_key_columns", 2),
                              ("max_relationships", 0), ("max_relationship_columns", 0),
                              ("max_gap_examples", 0), ("max_gap_warnings", 1)):
            if getattr(self, name) < minimum:
                raise ValueError(f"{name} must be at least {minimum}")


def _profile_index(df: pd.DataFrame) -> IndexContext | None:
    """Measure index labels, comparing unhashable object labels by value."""
    index = df.index
    default = isinstance(index, pd.RangeIndex) and index.name is None and index.start == 0 and index.step == 1
    if default:
        return None
    names = tuple(index.names)
    if isinstance(index, pd.MultiIndex):
        # get_level_values checks names before positions. Give the temporary
        # index positional names that also keep the frame's columns unique.
        index = index.set_names(list(range(index.nlevels)))
    dtypes = tuple(str(index.get_level_values(i).dtype) for i in range(index.nlevels))
    index_frame = index.to_frame(index=False)
    missing = int(index_frame.isna().any(axis=1).sum())
    try:
        if isinstance(index, pd.MultiIndex) and index.nlevels == 1:
            # Code -1 denotes missing; counting observed codes avoids decoding
            # labels, which can round large integers when it fills in NaN.
            codes = index.codes[0]
            unique = int(pd.Index(codes[codes >= 0]).nunique())
        else:
            unique = int(index.nunique()) if index.nlevels == 1 else int(len(index.unique()))
    except (TypeError, ValueError):
        if index.nlevels == 1 and pd.api.types.is_object_dtype(index.dtype):
            # Series can compare unhashable labels without the Index's hash table.
            distinct = index_frame.iloc[:, 0].drop_duplicates()
            unique = int(distinct.notna().sum())
            duplicates = len(index) - len(distinct)
            return IndexContext(names, dtypes, 1, unique, duplicates, missing, duplicates == 0)
        unique = int(len(index.drop_duplicates()))
    # unique_count leaves missing entries out for a single-level index, so
    # len(index) - unique would count each missing entry as a duplicate.
    # index.duplicated() treats repeated missing entries as equal, the same
    # rule pandas uses for is_unique.
    try:
        duplicates = int(index.duplicated().sum())
    except (TypeError, ValueError):
        duplicates = len(index) - unique
    return IndexContext(names, dtypes, index.nlevels, unique, duplicates, missing, bool(index.is_unique))


def _running_total_grains(
    observations: Mapping[str, ColumnObservation], row_count: int, panel_entities: Mapping[str, set[str]],
) -> dict[str, tuple[str, str | None]]:
    """Find labeled running totals corroborated by a time series or a verified panel."""
    time_columns = [obs for obs in observations.values() if obs.logical_type == "temporal"]
    if row_count < 3 or len(time_columns) != 1:
        return {}
    time = time_columns[0]
    if not time.distinct_count_exact or time.missing_count or time.distinct_count < 3:
        return {}
    entity_name = None
    if time.distinct_count != row_count:
        entities = panel_entities.get(time.name, set())
        if len(entities) != 1:
            return {}
        entity_name, = entities

    candidates = []
    for name, obs in observations.items():
        if obs.logical_type != "numeric" or obs.finite_count != row_count or obs.distinct_count < 2:
            continue
        if has_running_total_name(column_name_words(name)):
            candidates.append(obs)
    if not candidates:
        return {}

    order = time.series.reset_index(drop=True).sort_values(kind="stable").index
    ordered_entities = None if entity_name is None else observations[entity_name].series.iloc[order]
    result = {}
    for obs in candidates:
        values = obs.series.iloc[order]
        if ordered_entities is None:
            supported = values.is_monotonic_increasing
        else:
            supported = all(
                group.is_monotonic_increasing and group.iloc[0] != group.iloc[-1]
                for _, group in values.groupby(ordered_entities.array, observed=True, sort=False)
            )
        if supported:
            result[obs.name] = time.name, entity_name
    return result


def inspect(df: pd.DataFrame, *, options: ProfileOptions | None = None) -> DatasetContext:
    """Profile a pandas DataFrame and return its analytical context snapshot.

    The returned context contains no reference to ``df``. Sampled built-in lists,
    dictionaries, bytearrays and sets are copied, including when nested inside
    lists, tuples or dictionary values. Set members are copied by reference. Temporal
    role inference for string or object columns preserves their stored values.
    For a MultiIndex, ``profile.index.dtypes`` follows the order of the levels
    regardless of their names.
    Fallback distinct counts describe a column without qualifying it for key
    searches, cross-column relationship scans, or SQL metrics.
    Source declarations in ``df.attrs["oribi_summary_statistics"]`` can
    qualify aggregation guidance for numeric group summaries.
    ``df.attrs["oribi_semantic_types"]`` can declare supported numeric meanings.
    Source declarations in ``df.attrs["oribi_measure_pairs"]`` can support
    validated relationships and ratios over disjoint count observations.
    ``df.attrs["oribi_measure_additivity"]`` can restrict aggregation for
    named measure columns when their source supplies additional context.
    """
    if options is None:
        options = ProfileOptions()
    if not isinstance(options, ProfileOptions):
        raise InvalidInputError("options must be a ProfileOptions instance")
    session = AnalysisSession(df, options)
    nrows, ncols = df.shape
    exact_row_limit_exceeded = nrows > options.max_exact_rows
    try:
        try:
            duplicates = int(df.duplicated().sum())
        except AttributeError:
            if ncols != 1 or not isinstance(df.dtypes.iloc[0], pd.SparseDtype):
                raise
            # Older pandas uses a Series fast path that cannot compare sparse floats.
            sparse = cast(pd.arrays.SparseArray, df.iloc[:, 0].array)
            duplicates = int(pd.Series(sparse.to_dense()).duplicated().sum())
    except (TypeError, ValueError):
        duplicates = None
    duplicate_rate = (duplicates / nrows) if duplicates is not None and nrows else (0.0 if duplicates == 0 else None)
    names = list(df.columns)
    observations = {name: session.observe(name) for name in names}
    profiles = {
        name: profile_column(obs, nrows, options.top_k, options.include_quantiles and not exact_row_limit_exceeded)
        for name, obs in observations.items()
    }
    stats = {name: statistics for name, (statistics, _, _) in profiles.items()}
    metadata = df.attrs.get("oribi_summary_statistics", {})
    if not isinstance(metadata, Mapping):
        metadata = {}
    summary_specs = {name: spec for name, spec in metadata.items() if isinstance(spec, Mapping)}
    additivity = df.attrs.get("oribi_measure_additivity", {})
    if not isinstance(additivity, Mapping):
        additivity = {}
    semantics = {
        name: infer_semantic(
            name,
            observations[name].logical_type,
            statistics,
            nrows,
            has_fractional_values=has_fractional_values,
            is_bool_dtype=pd.api.types.is_bool_dtype(observations[name].series.dtype),
            is_decimal=observations[name].is_decimal,
            is_float=observations[name].is_float,
            date_evidence=observations[name].date_evidence,
            declared_statistic=summary_specs.get(name, {}).get("statistic"),
        )
        for name, (statistics, has_fractional_values, _) in profiles.items()
    }
    type_metadata = df.attrs.get("oribi_semantic_types", {})
    if not isinstance(type_metadata, Mapping):
        type_metadata = {}
    semantics = infer_numeric_types(observations, stats, semantics, type_metadata, metadata)
    # Unparsed dates can represent the same instant in different forms, and
    # native Period columns represent calendar intervals rather than entity keys.
    structural_roles = {
        name: semantics[name].role for name in names
        if observations[name].date_evidence is None
        and not (
            (stats[name].negative_count or 0) > 0
            and any(e.code == "non_identifier_numeric_domain" for e in semantics[name].evidence)
        )
    }
    exact_distinct = {name: obs.distinct_count_exact for name, obs in observations.items()}
    # Elapsed durations cannot identify rows, whichever dtype stores them.
    key_names = [name for name in names if observations[name].logical_type != "duration"]
    key_candidates, grain = detect_keys(
        df, key_names, stats, structural_roles,
        max_columns=options.max_key_columns, max_exact_rows=options.max_exact_rows,
        exact_distinct=exact_distinct,
        named_identifiers={
            name for name in key_names
            if exact_distinct[name] and name in structural_roles
            and structural_roles[name] not in {"measure", "temporal"}
            and (
                has_explicit_identifier_name(column_name_words(name))
                or (
                    structural_roles[name] == "identifier"
                    and any(evidence.code == "name_identifier_hint" for evidence in semantics[name].evidence)
                )
            )
        },
    )
    cardinalities = {
        name: profile_cardinality(obs.series, nrows, obs.fallback_counts)
        for name, obs in observations.items()
    }
    # A verified pair covering the full cross product has exactly one record
    # for every entity at every observed timestamp.
    panel_time_columns = set()
    panel_entities: dict[str, set[str]] = {}
    for candidate in key_candidates:
        if not candidate.verified_unique or len(candidate.columns) != 2:
            continue
        first, second = candidate.columns
        for time_name, entity_name in ((first, second), (second, first)):
            if (
                structural_roles.get(time_name) == "temporal"
                and structural_roles.get(entity_name) in {"identifier", "dimension", "categorical"}
                and cardinalities[time_name].unique_count * cardinalities[entity_name].unique_count == nrows
            ):
                panel_time_columns.add(time_name)
                if structural_roles[entity_name] == "identifier":
                    panel_entities.setdefault(time_name, set()).add(entity_name)
    running_total_grains = (
        {} if exact_row_limit_exceeded else _running_total_grains(observations, nrows, panel_entities)
    )
    relationships = detect_relationships(
        df,
        {name: role for name, role in structural_roles.items() if exact_distinct[name]},
        max_rows=options.max_exact_rows,
        candidate_keys=key_candidates,
        grain=grain,
        max_relationships=options.max_relationships,
        max_relationship_columns=options.max_relationship_columns,
    )
    column_relationships = infer_column_relationships(
        cardinalities,
        semantics,
        {name: observations[name].logical_type for name in names},
        key_candidates,
        grain,
        relationships,
    )
    columns = []
    for name in names:
        obs = observations[name]
        recommendations, warnings, measure_additivity = reason_column(
            name, obs.logical_type, semantics[name], stats[name], nrows,
            summary_guidance=summary_recommendations(
                semantics[name], summary_specs.get(name, {}), obs, session, additivity, semantics,
            ),
            non_finite_count=profiles[name][2],
            declared_additivity=additivity.get(name),
            running_total_grain=running_total_grains.get(name),
        )
        if obs.logical_type == "temporal":
            warnings += temporal_gap_warnings(
                obs.series, name, aligned_panel=name in panel_time_columns,
                max_examples=options.max_gap_examples, max_warnings=options.max_gap_warnings,
            )
        categories = None
        if (
            semantics[name].role in {"categorical", "dimension"}
            and stats[name].distinct_count > 0
            and stats[name].top_values
        ):
            categories = CategoricalContext(
                values=stats[name].top_values,
                is_complete=len(stats[name].top_values) == stats[name].distinct_count,
        )
        columns.append(ColumnContext(
            name,
            str(obs.series.dtype),
            obs.logical_type,
            stats[name],
            semantics[name],
            recommendations,
            warnings,
            cardinalities[name],
            column_relationships.get(name, ()),
            categories,
            measure_additivity,
        ))
    global_warnings = list(dataset_warnings(duplicates, nrows))
    for col in columns:
        global_warnings.extend(col.warnings)
    if duplicates is None:
        global_warnings.append(Warning(
            "duplicate_check_unavailable", "low", "Duplicate-row check unavailable",
            "Pandas could not compare rows with the available cell values.",
        ))
    metric_columns = [column for column in columns if exact_distinct[column.name]]
    has_unsupported_repeating_id = any(
        not exact_distinct[column.name]
        and column.semantic.role == "identifier"
        and column.statistics.distinct_count < cardinalities[column.name].observed_count
        for column in columns
    )
    declared_relationships: tuple[RelationshipContext, ...] = ()
    if "oribi_measure_pairs" in df.attrs:
        # A validated count pair establishes disjointness for its own partition.
        # This evidence supports the ratio without enabling unrelated totals.
        declared_relationships = declared_measure_relationships(
            session,
            ratio_candidates={
                column.name for column in metric_columns
                if is_additive_measure(column)
                or (
                    column.additivity == "uncertain"
                    and not has_additivity_restriction(additivity.get(column.name))
                    and not has_running_total_name(column_name_words(column.name))
                )
            },
            max_rows=options.max_exact_rows,
            max_pairs=min(
                options.max_relationships - len(relationships),
                options.max_relationship_columns // 2,
            ),
            max_grain_columns=options.max_key_columns,
        )
    declared_count_names = frozenset(
        name for relation in declared_relationships if relation.kind == "count_ratio"
        for name in (relation.source_column, relation.target_column)
    )
    grain_facts = detect_metric_grain_facts(
        df,
        metric_columns,
        relationships,
        max_rows=options.max_exact_rows,
        max_columns=options.max_relationship_columns,
        declared_count_names=declared_count_names,
    )
    temporal_evidence = detect_temporal_measure_grain(
        df, metric_columns, max_rows=options.max_exact_rows,
        max_columns=options.max_relationship_columns,
        declared_count_names=declared_count_names,
    )
    repeated_names = {measure for _, measure in grain_facts.entity_constant_measures}
    blocked_counts = repeated_names | grain_facts.partially_covered_measures | temporal_evidence.keys()
    relationships += tuple(
        relation for relation in declared_relationships
        if relation.kind != "count_ratio"
        or {relation.source_column, relation.target_column}.isdisjoint(blocked_counts)
    )
    metrics = infer_metrics(
        [column for column in metric_columns if column.name not in temporal_evidence],
        grain=grain,
        relationships=relationships,
        row_count=nrows,
        has_duplicate_rows=bool(duplicates),
        entity_constant_measures=grain_facts.entity_constant_measures,
        entity_determinants=grain_facts.entity_determinants,
        multi_parent_pairs=grain_facts.multi_parent_pairs,
        partially_covered_measures=grain_facts.partially_covered_measures,
        metric_grain_skip_reason=grain_facts.skip_reason,
        unchecked_measures=grain_facts.unchecked_measures,
        measure_pair_counts=grain_facts.measure_pair_counts,
        entities_without_measure=grain_facts.entities_without_measure,
        verified_int64_sums=frozenset(name for name, obs in observations.items() if obs.int64_sum_verified),
        verified_float64_sums=frozenset(name for name, obs in observations.items() if obs.float64_sum_verified),
        verified_dedup_float64_sums=grain_facts.verified_dedup_float64_sums,
        has_unsupported_repeating_id=has_unsupported_repeating_id,
        count_shared_entities=(
            None if exact_row_limit_exceeded
            else lambda entity, numerator, denominator: count_shared_measure_entities(df, entity, numerator, denominator)
        ),
    )
    entities_by_measure: dict[str, list[str]] = defaultdict(list)
    for entity, measure in sorted(grain_facts.entity_constant_measures):
        entities_by_measure[measure].append(entity)
    # The metric planner already uses these facts when choosing grain-aware SQL.
    # Apply the same evidence to the public guidance for aggregating raw rows.
    repeated_measures = entities_by_measure.keys() | grain_facts.partially_covered_measures
    for index, column in enumerate(columns):
        if column.name not in repeated_measures:
            continue
        entities = tuple(entities_by_measure.get(column.name, ()))
        columns[index] = replace(
            column,
            additivity="uncertain" if not entities and column.additivity == "additive" else column.additivity,
            recommendations=qualify_repeated_measure_aggregations(
                column.recommendations, entities,
            ),
            # The observed repetition weakens the row-grain interpretation
            # without establishing the true grain of the measure.
            relationships=tuple(rel for rel in column.relationships if rel.kind != "measure_at_grain"),
        )
    for index, column in enumerate(columns):
        finding = temporal_evidence.get(column.name)
        if finding is not None:
            columns[index] = replace(
                column,
                additivity="uncertain",
                recommendations=tuple(
                    replace(
                        rec,
                        disposition="caution",
                        rationale=finding.statement if rec.operation == "SUM" else
                        "A raw-row mean can overweight repeated timestamps. Confirm the measure's time grain before averaging.",
                        evidence=(*rec.evidence, finding),
                    )
                    if rec.operation in {"SUM", "MEAN"} and rec.disposition in {"recommended", "caution"} else rec
                    for rec in column.recommendations
                ),
                relationships=tuple(rel for rel in column.relationships if rel.kind != "measure_at_grain"),
            )
    return DatasetContext(
        profile=DatasetProfile(
            nrows, ncols, duplicates, duplicate_rate, _profile_index(df),
            exact_row_limit_exceeded=exact_row_limit_exceeded,
        ),
        columns=tuple(columns),
        candidate_keys=key_candidates,
        grain=grain,
        relationships=relationships,
        warnings=tuple(global_warnings),
        metrics=metrics,
    )
