"""Validate source-declared relationships between counts."""

from collections.abc import Mapping
from dataclasses import dataclass

import pandas as pd

from ..models.evidence import Evidence, RelationshipContext
from .observations import ColumnObservation

_MAX_SQL_INTEGER = (1 << 63) - 1


@dataclass(frozen=True)
class _CountPair:
    kind: str
    numerator: str
    denominator: str
    numerator_unit: str
    denominator_unit: str
    grain: tuple[str, ...]


def _parse_pair(spec: object, names: set[str], max_grain_columns: int) -> _CountPair | None:
    if not isinstance(spec, Mapping) or spec.get("comparable") is not True:
        return None
    kind, numerator, denominator = (spec.get(key) for key in ("kind", "numerator", "denominator"))
    if not isinstance(kind, str) or kind not in {"part_to_whole", "count_ratio"}:
        return None
    if not isinstance(numerator, str) or not isinstance(denominator, str):
        return None
    if numerator == denominator or not {numerator, denominator} <= names:
        return None
    numerator_unit, denominator_unit = (spec.get(key) for key in ("numerator_unit", "denominator_unit"))
    if not isinstance(numerator_unit, str) or not isinstance(denominator_unit, str):
        return None
    numerator_unit, denominator_unit = numerator_unit.strip(), denominator_unit.strip()
    if not all(0 < len(unit) <= 64 and unit.isprintable() for unit in (numerator_unit, denominator_unit)):
        return None
    if kind == "part_to_whole" and numerator_unit != denominator_unit:
        return None
    partition = spec.get("partition_by")
    if isinstance(partition, str):
        partition = (partition,)
    if not isinstance(partition, (list, tuple)) or not 0 < len(partition) <= max_grain_columns:
        return None
    if not all(isinstance(name, str) and name in names for name in partition):
        return None
    if len(set(partition)) != len(partition) or {numerator, denominator}.intersection(partition):
        return None
    return _CountPair(kind, numerator, denominator, numerator_unit, denominator_unit, tuple(partition))


def _unique_partition(frame: pd.DataFrame, grain: tuple[str, ...]) -> bool:
    try:
        key = frame[list(grain)]
        return not key.isna().any().any() and not key.duplicated().any()
    except (TypeError, ValueError, NotImplementedError, AttributeError):
        return False


def _whole_counts(observation: ColumnObservation, rows: int) -> list[int] | None:
    if observation.logical_type != "numeric" or observation.finite_count != rows:
        return None
    counts = []
    for value in observation.series:
        try:
            count = int(value)
        except (TypeError, ValueError, OverflowError):
            return None
        if count != value or not 0 <= count <= _MAX_SQL_INTEGER:
            return None
        counts.append(count)
    return counts


def declared_measure_relationships(
    frame: pd.DataFrame,
    observations: Mapping[str, ColumnObservation],
    *,
    additive_names: set[str],
    max_rows: int,
    max_pairs: int,
    max_grain_columns: int,
) -> tuple[RelationshipContext, ...]:
    specs = frame.attrs.get("oribi_measure_pairs")
    rows = len(frame)
    if not isinstance(specs, (list, tuple)) or not 2 <= rows <= max_rows:
        return ()
    # Checking only a prefix could miss a conflicting declaration later in the list.
    if not 0 < len(specs) <= max_pairs:
        return ()

    pairs: dict[tuple[str, str, str], _CountPair | None] = {}
    names = set(observations)
    for spec in specs:
        pair = _parse_pair(spec, names, max_grain_columns)
        if pair is not None:
            key = (pair.kind, pair.numerator, pair.denominator)
            pairs[key] = pair if pairs.get(key, pair) == pair else None

    partitions: dict[tuple[str, ...], bool] = {}
    relationships = []
    for pair in pairs.values():
        if pair is None:
            continue
        if pair.kind == "count_ratio" and not {pair.numerator, pair.denominator} <= additive_names:
            continue
        if pair.grain not in partitions:
            partitions[pair.grain] = _unique_partition(frame, pair.grain)
        if not partitions[pair.grain]:
            continue
        numerator = _whole_counts(observations[pair.numerator], rows)
        denominator = _whole_counts(observations[pair.denominator], rows)
        if numerator is None or denominator is None:
            continue

        if pair.kind == "part_to_whole":
            if any(part > whole for part, whole in zip(numerator, denominator, strict=True)):
                continue
            if numerator == denominator:
                continue
            statement = "The source declares a subset, and its count is within the whole on every row"
        else:
            if any(part and not whole for part, whole in zip(numerator, denominator, strict=True)):
                continue
            if not 0 < sum(denominator) <= _MAX_SQL_INTEGER or sum(numerator) > _MAX_SQL_INTEGER:
                continue
            statement = "The source declares comparable counts on disjoint observations with a complete, unique grain"

        relationships.append(RelationshipContext(
            source_column=pair.numerator,
            target_column=pair.denominator,
            kind=pair.kind,
            coverage=1.0,
            confidence=1.0,
            paired_row_count=rows,
            evidence=(Evidence("declared_count_pair", statement, {
                "grain": pair.grain,
                "numerator_unit": pair.numerator_unit,
                "denominator_unit": pair.denominator_unit,
                "paired_row_count": rows,
            }),),
        ))
    return tuple(relationships)
