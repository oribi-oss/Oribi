"""Candidate-key collection and separate grain selection."""

import re
from collections.abc import Mapping
from dataclasses import replace
from itertools import combinations
from typing import cast

import pandas as pd

from ..models.evidence import Evidence, GrainContext, KeyCandidate
from ..models.profile import StatisticsContext

_MIN_SINGLE_UNIQUENESS = 0.98
_MAX_SINGLE_MISSING_RATE = 0.02
_MIN_COMPOSITE_UNIQUENESS = 0.95
_SINGLE_KEY_ROLES = {"identifier", "dimension", "categorical", "boolean", "text", "unknown"}
_COMPOSITE_ROLES = _SINGLE_KEY_ROLES | {"temporal"}
_ROW_POSITION_NAME = re.compile(
    r"index|level_[0-9]+|unnamed: [0-9]+|__index_level_[0-9]+__|row[ _-]?(?:id|num|number|no|index)",
    re.IGNORECASE,
)


def detect_candidate_keys(
    frame: pd.DataFrame,
    names: list[str],
    stats: Mapping[str, StatisticsContext],
    roles: dict[str, str],
    max_columns: int = 8,
    max_exact_rows: int = 100_000,
    exact_distinct: Mapping[str, bool] | None = None,
) -> tuple[KeyCandidate, ...]:
    """Collect qualifying single and bounded pair candidates.

    Pair search skips verified single keys but allows near-unique singles.
    It considers at most ``max_columns`` eligible columns (28 pairs by
    default) at or below ``max_exact_rows`` and retains all qualifying pairs.
    """
    row_count = len(frame)
    if row_count == 0:
        return ()
    sample_support = row_count / (row_count + 4)

    single_candidates: list[KeyCandidate] = []
    for name in sorted(names):
        column_stats = stats[name]
        rate = column_stats.distinct_count / row_count
        if (
            (exact_distinct is None or exact_distinct.get(name, True))
            and roles.get(name) in _SINGLE_KEY_ROLES
            and not (row_count == 1 and roles.get(name) == "unknown")
            and rate >= _MIN_SINGLE_UNIQUENESS
            and column_stats.missing_rate <= _MAX_SINGLE_MISSING_RATE
        ):
            duplicate_count = row_count - column_stats.distinct_count - column_stats.missing_count
            verified = duplicate_count == 0 and column_stats.missing_count == 0
            evidence = Evidence(
                "single_column_uniqueness",
                f"{column_stats.distinct_count} distinct values across {row_count} rows",
                {"distinct_count": column_stats.distinct_count, "row_count": row_count,
                 "duplicate_count": duplicate_count, "missing_count": column_stats.missing_count,
                 "verified_unique": verified},
            )
            single_candidates.append(KeyCandidate(
                (name,),
                "single",
                round(rate * sample_support, 2),
                rate,
                (evidence,),
                duplicate_count,
                column_stats.missing_count,
                verified,
            ))

    verified_single_columns = {
        candidate.columns[0] for candidate in single_candidates if candidate.verified_unique
    }
    potential = sorted(
        (
            name for name in names
            if name not in verified_single_columns
            and (exact_distinct is None or exact_distinct.get(name, True))
            and _is_key_component(roles.get(name))
            and stats[name].distinct_count > 1
        ),
        key=lambda name: (-stats[name].distinct_rate, stats[name].missing_rate, name),
    )[:max_columns]

    pair_candidates: list[KeyCandidate] = []
    if row_count <= max_exact_rows:
        for pair in combinations(potential, 2):
            columns = tuple(sorted(pair))
            try:
                pair_frame = frame[list(columns)]
                complete_pairs = pair_frame.dropna()
                missing_count = row_count - len(complete_pairs)
                distinct_pairs = int(complete_pairs.drop_duplicates().shape[0])
            except (TypeError, ValueError):
                continue
            rate = distinct_pairs / row_count
            if rate >= _MIN_COMPOSITE_UNIQUENESS:
                duplicate_count = row_count - missing_count - distinct_pairs
                verified = duplicate_count == 0 and missing_count == 0
                confidence = rate * sample_support
                evidence = Evidence(
                    "composite_uniqueness",
                    f"{distinct_pairs} distinct pairs across {row_count} rows",
                    {
                        "distinct_pairs": distinct_pairs,
                        "row_count": row_count,
                        "uniqueness_rate": rate,
                        "duplicate_count": duplicate_count,
                        "missing_count": missing_count,
                        "verified_unique": verified,
                    },
                )
                pair_candidates.append(KeyCandidate(
                    columns, "composite", round(confidence, 2), rate, (evidence,),
                    duplicate_count, missing_count, verified,
                ))

    # Candidate retention does not depend on this ordering. Simpler keys are
    # listed first, with deterministic uniqueness/confidence/name tie-breakers.
    return tuple(sorted(
        (*single_candidates, *pair_candidates),
        key=lambda candidate: (
            len(candidate.columns),
            -candidate.uniqueness_rate,
            -candidate.confidence,
            candidate.columns,
        ),
    ))


def _is_key_component(role: str | None) -> bool:
    """Permit measured, non-measure column roles as composite key components."""
    return role in _COMPOSITE_ROLES


def select_grain(
    candidates: tuple[KeyCandidate, ...],
    roles: dict[str, str] | None = None,
) -> GrainContext:
    """Choose one preferred grain from the retained candidates."""
    candidates = tuple(candidate for candidate in candidates if candidate.verified_unique)
    if not candidates:
        return GrainContext("undetermined", None, (), 0.0, ())

    # Preserve the existing preference for a single-column identifier when
    # available; candidate detection still retains every composite candidate.
    singles = [candidate for candidate in candidates if candidate.kind == "single"]
    composites = [candidate for candidate in candidates if candidate.kind == "composite"]
    temporal_composites = [
        candidate for candidate in composites
        if roles and any(roles.get(name) == "temporal" for name in candidate.columns)
    ]
    has_identifier_single = any(roles and roles.get(candidate.columns[0]) == "identifier" for candidate in singles)
    pool = temporal_composites if temporal_composites and singles and not has_identifier_single else (singles or composites)
    role_cost = {"identifier": 0, "dimension": 1, "categorical": 1, "temporal": 2,
                 "boolean": 3, "text": 3, "unknown": 4}
    best = min(
        pool,
        key=lambda candidate: (
            sum(role_cost.get(roles.get(name, ""), 4) for name in candidate.columns) if roles else 0,
            -candidate.uniqueness_rate,
            -candidate.confidence,
            candidate.columns,
        ),
    )
    label = " + ".join(best.columns)
    return GrainContext("estimated", label, best.columns, best.confidence, best.evidence)


def _is_row_position(series: pd.Series, stats: StatisticsContext) -> bool:
    """Test whether a verified single key enumerates the zero- or one-based row positions."""
    # For distinct integers, these endpoints certify the entire range even after a shuffle.
    if (
        _ROW_POSITION_NAME.fullmatch(str(series.name)) is None
        or stats.minimum not in (0, 1)
        or stats.maximum != int(stats.minimum) + len(series) - 1
    ):
        return False
    if pd.api.types.is_integer_dtype(series.dtype):
        return True
    is_sparse_object = isinstance(series.dtype, pd.SparseDtype) and pd.api.types.is_object_dtype(
        series.dtype.subtype
    )
    values = (
        pd.Series(cast(pd.arrays.SparseArray, series.array).to_dense(), dtype=object)
        if is_sparse_object
        else series
    )
    return pd.api.types.infer_dtype(values, skipna=False) == "integer"


def detect_keys(
    frame: pd.DataFrame,
    names: list[str],
    stats: Mapping[str, StatisticsContext],
    roles: dict[str, str],
    max_columns: int = 8,
    max_exact_rows: int = 100_000,
    exact_distinct: Mapping[str, bool] | None = None,
    named_identifiers: set[str] | None = None,
) -> tuple[tuple[KeyCandidate, ...], GrainContext]:
    """Collect candidate keys and preserve ambiguity among unique native timestamps."""
    candidates = detect_candidate_keys(
        frame, names, stats, roles,
        max_columns=max_columns,
        max_exact_rows=max_exact_rows,
        exact_distinct=exact_distinct,
    )
    row_count = len(frame)
    row_positions = {
        key.columns[0] for key in candidates
        if key.kind == "single" and key.verified_unique
        and _is_row_position(frame[key.columns[0]], stats[key.columns[0]])
    }
    grain_candidates = tuple(key for key in candidates if row_positions.isdisjoint(key.columns))
    unique_timestamps = sorted(
        name for name in names
        if roles.get(name) == "temporal"
        and pd.api.types.is_datetime64_any_dtype(frame[name].dtype)
        and (exact_distinct is None or exact_distinct.get(name, True))
        and stats[name].distinct_count == row_count
        and stats[name].missing_count == 0
    )
    if row_count and len(unique_timestamps) > 1:
        grain = _resolve_temporal_ambiguity(
            grain_candidates, roles, stats, row_count, unique_timestamps,
        )
        return candidates, _with_key_violations(
            grain, grain_candidates, roles, stats, row_count, named_identifiers or set(),
            allow_reselect=False,
        )

    # Retain redundant pairs as diagnostics, but a unique native timestamp
    # does not need another column to establish the preferred grain.
    preferred_candidates = tuple(
        candidate for candidate in grain_candidates
        if candidate.kind != "composite"
        or not any(name in unique_timestamps for name in candidate.columns)
    )
    if len(frame) == 0:
        grain = GrainContext(
            "undetermined", None, (), 0.0,
            (Evidence("empty_dataset", "No rows are available to estimate a key or grain"),),
        )
    elif any(candidate.verified_unique for candidate in preferred_candidates):
        grain = select_grain(preferred_candidates, roles)
        temporal_candidates = [
            name for name in names
            if roles.get(name) == "temporal"
            and stats[name].distinct_count == row_count
            and stats[name].missing_count == 0
        ]
        if (
            len(grain.columns) == 1
            and roles.get(grain.columns[0]) == "unknown"
            and temporal_candidates
        ):
            name = max(temporal_candidates, key=lambda item: (stats[item].distinct_rate, item))
            uniqueness = stats[name].distinct_count / row_count
            grain = GrainContext(
                "estimated",
                name,
                (name,),
                round(uniqueness * row_count / (row_count + 4), 2),
                (Evidence(
                    "unique_temporal_observations",
                    f"{stats[name].distinct_count} distinct temporal values across {row_count} rows",
                    {"distinct_count": stats[name].distinct_count, "row_count": row_count, "uniqueness_rate": uniqueness},
                ),),
            )
    elif row_count and roles:
        temporal_candidates = [
            name for name in names
            if roles.get(name) == "temporal"
            and stats[name].distinct_count == row_count
            and stats[name].missing_count == 0
        ]
        if temporal_candidates:
            name = max(temporal_candidates, key=lambda item: (stats[item].distinct_rate, item))
            uniqueness = stats[name].distinct_count / row_count
            confidence = round(uniqueness * min(1.0, row_count / (row_count + 4)), 2)
            grain = GrainContext(
                "estimated",
                name,
                (name,),
                confidence,
                (Evidence(
                    "unique_temporal_observations",
                    f"{stats[name].distinct_count} distinct temporal values across {row_count} rows",
                    {"distinct_count": stats[name].distinct_count, "row_count": row_count, "uniqueness_rate": uniqueness},
                ),),
            )
        else:
            grain = _undetermined_grain(frame, max_exact_rows, bool(grain_candidates), row_positions)
    else:
        grain = _undetermined_grain(frame, max_exact_rows, bool(grain_candidates), row_positions)
    return candidates, _with_key_violations(
        grain, grain_candidates, roles, stats, row_count, named_identifiers or set(),
    )


def _with_key_violations(
    grain: GrainContext,
    candidates: tuple[KeyCandidate, ...],
    roles: dict[str, str],
    stats: Mapping[str, StatisticsContext],
    row_count: int,
    named_identifiers: set[str],
    *,
    allow_reselect: bool = True,
) -> GrainContext:
    """Distinguish repeatable entity labels from verified observation keys."""
    evidence = []
    plausible = False
    supported_identifiers = {name for name in named_identifiers if roles.get(name) == "identifier"}
    for name in sorted(named_identifiers):
        column = stats[name]
        if not 0 < column.distinct_count < row_count:
            continue
        duplicates = row_count - column.missing_count - column.distinct_count
        evidence.append(Evidence(
            "unverified_named_key",
            f"{name} is a key candidate with {duplicates} duplicate and "
            f"{column.missing_count} missing key values",
            {
                "columns": (name,),
                "duplicate_count": duplicates,
                "missing_count": column.missing_count,
                "verified_unique": False,
            },
        ))
        plausible |= name in supported_identifiers and column.distinct_count > duplicates + column.missing_count

    if not evidence:
        return grain
    if allow_reselect and len(grain.columns) == 1:
        chosen = grain.columns[0]
        if chosen not in supported_identifiers and roles.get(chosen) != "temporal":
            supported_pairs = tuple(
                candidate for candidate in candidates
                if candidate.kind == "composite" and candidate.verified_unique
                and supported_identifiers.intersection(candidate.columns)
                and all(stats[name].distinct_count < row_count for name in candidate.columns)
            )
            if supported_pairs:
                grain = select_grain(supported_pairs, roles)
            elif plausible:
                grain = GrainContext("undetermined", None, (), 0.0, (Evidence(
                    "ambiguous_named_key",
                    "A unique field distinguishes rows, while a named identifier has unresolved collisions or missing values",
                    {"columns": (chosen,)},
                ),))
    return replace(grain, evidence=(*grain.evidence, *evidence))


def _resolve_temporal_ambiguity(
    candidates: tuple[KeyCandidate, ...],
    roles: dict[str, str],
    stats: Mapping[str, StatisticsContext],
    row_count: int,
    unique_timestamps: list[str],
) -> GrainContext:
    # Verified pairs supply independent evidence only when both components
    # repeat and the combination represents an entity observed over time.
    supported = tuple(
        candidate for candidate in candidates
        if candidate.verified_unique and (
            (candidate.kind == "single" and roles.get(candidate.columns[0]) == "identifier")
            or (
                candidate.kind == "composite"
                and any(roles[name] == "temporal" for name in candidate.columns)
                and any(roles[name] in {"identifier", "dimension", "categorical"} for name in candidate.columns)
                and all(stats[name].distinct_count < row_count for name in candidate.columns)
            )
        )
    )
    if supported:
        return select_grain(supported, roles)
    return GrainContext(
        "undetermined", None, (), 0.0,
        (Evidence(
            "ambiguous_temporal_grain",
            "Multiple native timestamp columns independently distinguish every row",
            {"columns": unique_timestamps, "row_count": row_count},
        ),),
    )


def _undetermined_grain(
    frame: pd.DataFrame, max_exact_rows: int, approximate: bool, row_positions: set[str],
) -> GrainContext:
    row_count = len(frame)
    details = {"row_count": row_count, "max_exact_rows": max_exact_rows}
    evidence: list[Evidence] = []
    if row_count > max_exact_rows:
        evidence.append(Evidence(
            "key_search_bounded", "Composite key search was skipped because the DataFrame exceeds max_exact_rows",
            details,
        ))
    elif approximate:
        evidence.append(Evidence(
            "approximate_keys_only", "Near-unique candidates have observed collisions or missing values", details,
        ))
    if row_positions:
        evidence.append(Evidence(
            "positional_keys_only", "Row positions distinguish records without identifying what they represent",
            {"columns": sorted(row_positions), "row_count": row_count},
        ))
    if not evidence:
        evidence.append(Evidence("no_strong_key", "No single column or tested column pair was sufficiently unique", details))
    return GrainContext("undetermined", None, (), 0.0, tuple(evidence))
