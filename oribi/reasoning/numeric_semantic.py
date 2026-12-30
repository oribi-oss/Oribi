"""Conservative numeric meanings, independent of the broad column role."""

from collections.abc import Mapping
from dataclasses import replace

from ..models.evidence import Evidence, SemanticContext
from ..models.profile import StatisticsContext
from ..profiling.observations import ColumnObservation
from .semantic import _SUMMARY_NAMES, _named_summary_statistic, column_name_words

_TYPES = {"latitude", "longitude", "count", "identifier", "summary_statistic"}
_SUMMARY_STATS = {"mean", "median", "percentile", "min", "max"}
_AXES = {"latitude": "latitude", "lat": "latitude", "longitude": "longitude", "lon": "longitude", "lng": "longitude"}
_AXIS_UNITS = {"deg", "degree", "degrees"}
_CATEGORY_WORDS = {"category", "categories", "class", "code", "codes", "label", "labels", "tier"}
_AXIS_QUALIFIERS = {
    "accel", "acceleration", "accuracy", "angular", "avg", "average", "bias", "count", "counts", "d", "delta",
    "diff", "difference", "err", "error", "flag", "has", "is", "max", "maximum", "mean", "median", "min",
    "minimum", "missing", "n", "num", "offset", "precision", "rate", "residual", "rmse", "sd", "se", "sigma",
    "speed", "std", "stddev", "stdev", "var", "variance", "vel", "velocity",
}
# Summaries are still positions, and "n" and "se" are also compass corners (nw_lat, se_lat).
_NON_POSITION_QUALIFIERS = _AXIS_QUALIFIERS - _SUMMARY_NAMES.keys() - {"n", "se"}


def _axis(name: str) -> tuple[str, tuple[str, ...]] | None:
    words = column_name_words(name)
    if words and words[-1] in _AXIS_UNITS:
        words.pop()
    if (words and words[-1] in _AXES and _AXIS_QUALIFIERS.isdisjoint(words[:-1])
            and _named_summary_statistic(words, True) is None):
        return _AXES[words[-1]], tuple(words[:-1])
    return None


def has_coordinate_position_name(name: str) -> bool:
    """Return whether values are positions on an axis, including summaries such as avg_lat."""
    words = column_name_words(name)
    if words and words[-1] in _AXIS_UNITS:
        words.pop()
    return bool(words) and words[-1] in _AXES and _NON_POSITION_QUALIFIERS.isdisjoint(words[:-1])


def _unusable_reason(obs: ColumnObservation, stats: StatisticsContext) -> Evidence | None:
    total = len(obs.series)
    observed = total - stats.missing_count
    if obs.logical_type != "numeric":
        return Evidence("semantic_type_incompatible", "Source semantic type requires numeric values")
    if not obs.distinct_count_exact:
        return Evidence("semantic_type_insufficient", "The distinct value count is not exact")
    if observed < 3 or stats.missing_count * 4 > total:
        return Evidence("semantic_type_insufficient", "At least three values and at most 25% missing are required")
    if obs.finite_count != observed:
        return Evidence("semantic_type_incompatible", "Observed numeric values must be finite")
    if stats.distinct_count < 2:
        return Evidence("semantic_type_insufficient", "At least two distinct observed values are required")
    return None


def _usable(obs: ColumnObservation, stats: StatisticsContext) -> bool:
    return _unusable_reason(obs, stats) is None


def _within_axis(obs: ColumnObservation, axis: str) -> bool:
    limit = 90 if axis == "latitude" else 180
    return all(-limit <= value <= limit for value in obs.series.dropna())


def _code_like(obs: ColumnObservation, stats: StatisticsContext) -> bool:
    observed = len(obs.series) - stats.missing_count
    return obs.distinct_count <= 5 and observed >= 3 * obs.distinct_count


def _paired_axis(
    name: str,
    axis: str,
    prefix: tuple[str, ...],
    observations: Mapping[str, ColumnObservation],
    stats: Mapping[str, StatisticsContext],
    declared: Mapping[str, object],
    summary_metadata: Mapping[str, object],
    axes: Mapping[tuple[str, tuple[str, ...]], list[str]],
) -> bool:
    other_axis = "longitude" if axis == "latitude" else "latitude"
    obs = observations[name]
    for other_name in axes.get((other_axis, prefix), []):
        other = observations[other_name]
        if other_name in summary_metadata:
            continue
        if other_name in declared:
            declaration = declared[other_name]
            if not isinstance(declaration, str) or declaration != other_axis:
                continue
        if not _usable(other, stats[other_name]) or not _within_axis(other, other_axis):
            continue
        if other_name not in declared and (other.distinct_count < 3 or _code_like(other, stats[other_name])):
            continue
        if int((obs.series.notna() & other.series.notna()).sum()) >= 3:
            return True
    return False


def infer_numeric_types(
    observations: Mapping[str, ColumnObservation],
    stats: Mapping[str, StatisticsContext],
    semantics: Mapping[str, SemanticContext],
    declared: Mapping[str, object],
    summary_metadata: Mapping[str, object],
) -> dict[str, SemanticContext]:
    result = dict(semantics)
    axes: dict[tuple[str, tuple[str, ...]], list[str]] = {}
    for name in observations:
        axis_info = _axis(name)
        if axis_info:
            axes.setdefault(axis_info, []).append(name)
    for name, obs in observations.items():
        is_declared = name in declared
        declaration = declared.get(name)
        if is_declared and (not isinstance(declaration, str) or declaration not in _TYPES):
            result[name] = replace(semantics[name], semantic_type_evidence=(
                Evidence("semantic_type_unsupported", "Source semantic type is unsupported"),
            ))
            continue
        summary_declared = name in summary_metadata
        summary_spec = summary_metadata.get(name)
        statistic = summary_spec.get("statistic") if isinstance(summary_spec, Mapping) else None
        if summary_declared and (not isinstance(statistic, str) or statistic not in _SUMMARY_STATS):
            result[name] = replace(semantics[name], semantic_type_evidence=(
                Evidence("semantic_type_unsupported", "Source summary statistic is unsupported"),
            ))
            continue
        if obs.logical_type != "numeric":
            if is_declared or summary_declared:
                result[name] = replace(semantics[name], semantic_type_evidence=(
                    Evidence("semantic_type_incompatible", "Source semantic type requires numeric values"),
                ))
            continue
        words = column_name_words(name)
        axis_info = _axis(name)
        signals: set[str] = set()
        if axis_info:
            signals.add(axis_info[0])
        source_summary = summary_declared or (is_declared and declaration == "summary_statistic")
        summary_of_count = source_summary and _named_summary_statistic(words, True) is not None
        if (words[-1:] in (["count"], ["counts"]) or words == ["population"]) and not summary_of_count:
            signals.add("count")
        if words[-1:] == ["id"] or (len(words) >= 2 and words[-1] == "key"):
            signals.add("identifier")
        summary = next((item for item in semantics[name].evidence if item.code == "summary_statistic"), None)
        # A label may describe the subject being measured rather than the
        # result, as in mean_class_size. Keep the existing role unchanged.
        qualified_summary = (
            len(words) >= 3
            and words[0] in {"avg", "average", "mean", "median"}
            and any(word in _CATEGORY_WORDS for word in words[1:-1])
            and words[-1] not in _CATEGORY_WORDS
            and _named_summary_statistic([words[0], words[-1]], False) is not None
        )
        if summary or qualified_summary or summary_declared:
            signals.add("summary_statistic")

        if is_declared:
            assert isinstance(declaration, str)
            signals.add(declaration)
        if len(signals) > 1:
            result[name] = replace(semantics[name], semantic_type_evidence=(
                Evidence("semantic_type_conflict", "Signals for numeric meaning conflict"),
            ))
            continue
        if len(signals) != 1:
            continue
        meaning = next(iter(signals))
        from_source = is_declared or (
            meaning == "summary_statistic" and (
                summary_declared or (summary is not None and summary.details.get("declared") is True)
            )
        )
        unusable = _unusable_reason(obs, stats[name])
        if unusable is not None:
            if from_source:
                result[name] = replace(semantics[name], semantic_type_evidence=(unusable,))
            continue
        if not from_source and words and words[-1] in _CATEGORY_WORDS:
            continue
        if meaning in {"count", "identifier"}:
            if not is_declared and (_code_like(obs, stats[name]) or obs.distinct_count < 3):
                continue
            if stats[name].negative_count or not all(value == int(value) for value in obs.series.dropna()):
                if is_declared:
                    result[name] = replace(semantics[name], semantic_type_evidence=(
                        Evidence("semantic_type_incompatible", "Declared type requires non-negative whole values"),
                    ))
                continue
        if meaning in {"latitude", "longitude"}:
            if not _within_axis(obs, meaning):
                if is_declared:
                    result[name] = replace(semantics[name], semantic_type_evidence=(
                        Evidence("semantic_type_incompatible", "Declared axis has out-of-range values"),
                    ))
                continue
            if not is_declared and (
                axis_info is None
                or obs.distinct_count < 3
                or _code_like(obs, stats[name])
                or not _paired_axis(
                    name, meaning, axis_info[1], observations, stats, declared, summary_metadata, axes,
                )
            ):
                continue
        if meaning == "summary_statistic" and obs.distinct_count < 3 and not from_source:
            continue
        basis = (
            Evidence("semantic_type_declared", "Source metadata declares this numeric meaning")
            if from_source else
            Evidence("semantic_type_name_hint", "The column name suggests this numeric meaning")
        )
        if meaning in {"count", "identifier"}:
            domain = Evidence("semantic_type_whole_nonnegative", "All observed values are finite non-negative whole numbers")
        elif meaning in {"latitude", "longitude"}:
            domain = Evidence("semantic_type_axis_range", "Observed values are finite and within the axis range")
        else:
            domain = Evidence("semantic_type_numeric_values", "Observed values are finite numeric values")
        evidence: tuple[Evidence, ...] = (basis, domain)
        if meaning in {"latitude", "longitude"} and not is_declared:
            evidence += (Evidence("semantic_type_axis_pair", "A matching axis has at least three jointly observed values"),)
        result[name] = replace(semantics[name], semantic_type=meaning, semantic_type_evidence=evidence)
    return result
