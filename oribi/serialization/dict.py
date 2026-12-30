"""JSON-compatible projection of the canonical model."""

import json
import math
from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from datetime import date, datetime
from numbers import Integral, Real
from typing import Any

import numpy as np
import pandas as pd

from ..models.evidence import CategoricalContext, Evidence

_NANOSECONDS_PER_UNIT = {
    "W": 604_800_000_000_000,
    "D": 86_400_000_000_000,
    "h": 3_600_000_000_000,
    "m": 60_000_000_000,
    "s": 1_000_000_000,
    "ms": 1_000_000,
    "us": 1_000,
    "ns": 1,
}
_SUB_NANOSECOND_DIGITS = {"ps": 12, "fs": 15, "as": 18}


class _CircularReferenceError(ValueError):
    """Internal signal raised when normalization meets a cycle; surfaced as ValueError."""


def _circular_reference_error(path: str) -> _CircularReferenceError:
    location = f" at '{path}'" if path else ""
    return _CircularReferenceError(
        f"Cannot export circular reference{location}: the sampled values contain a cycle. "
        "Retry with include_values=False (the default) to omit sampled values."
    )


def _timedelta_iso8601(value: np.timedelta64) -> str | None:
    """Format a NumPy duration while preserving calendar units and precision."""
    if np.isnat(value):
        return None
    unit, step = np.datetime_data(value.dtype)
    ticks = int(value.astype("int64")) * step
    if unit in ("Y", "M"):
        # Calendar durations need a reference date to convert to elapsed seconds.
        sign = "-" if ticks < 0 else ""
        return f"{sign}P{abs(ticks)}{unit}"
    decimal_places = 9
    if unit in _NANOSECONDS_PER_UNIT:
        # Scaling native ticks as Python integers keeps long durations exact.
        ticks *= _NANOSECONDS_PER_UNIT[unit]
    elif unit in _SUB_NANOSECOND_DIGITS:
        decimal_places = _SUB_NANOSECOND_DIGITS[unit]
    else:
        ticks = int(value.astype("timedelta64[ns]").astype("int64"))
        if np.timedelta64(ticks, "ns").astype(value.dtype) != value:
            return pd.Timedelta(value).isoformat()
    sign = "-" if ticks < 0 else ""
    seconds, fraction = divmod(abs(ticks), 10**decimal_places)
    fraction_text = f".{fraction:0{decimal_places}d}".rstrip("0") if fraction else ""
    return f"{sign}PT{seconds}{fraction_text}S"


def _text_detail(value: Any) -> bool:
    """Check an already normalized detail without changing sequence positions.

    Drop a whole sequence if it contains text, even inside another sequence.
    Dictionaries have their own field boundaries and were redacted recursively,
    so a numeric record can survive inside a list of records.
    """
    if isinstance(value, list):
        return any(_text_detail(item) for item in value)
    return isinstance(value, str)


def _normalize(
    value: Any,
    include_values: bool = False,
    *,
    evidence_details: bool = False,
    _active: set[int] | None = None,
    _path: str = "",
) -> Any:
    # Track container identities along the current traversal path only, so a value
    # shared by separate branches (acyclic) is still exported, while a value that
    # refers back to itself raises a clear error instead of recursing forever.
    if _active is None:
        _active = set()
    if is_dataclass(value):
        if isinstance(value, type):
            return str(value)
        if id(value) in _active:
            raise _circular_reference_error(_path)
        _active.add(id(value))
        try:
            result: dict[str, Any] = {}
            for field in fields(value):
                if field.metadata.get("export") is False:
                    continue
                if not include_values and (
                    field.name == "top_values"
                    or (isinstance(value, CategoricalContext) and field.name == "values")
                ):
                    result[field.name] = []
                else:
                    normalized = _normalize(
                        getattr(value, field.name), include_values,
                        evidence_details=evidence_details or (
                            field.name == "details" and isinstance(value, Evidence)
                        ),
                        _active=_active, _path=f"{_path}.{field.name}" if _path else field.name,
                    )
                    if evidence_details and not include_values and _text_detail(normalized):
                        continue
                    result[field.name] = normalized
            return result
        finally:
            _active.discard(id(value))
    if isinstance(value, Mapping):
        if id(value) in _active:
            raise _circular_reference_error(_path)
        _active.add(id(value))
        try:
            result = {}
            for index, (key, item) in enumerate(value.items()):
                if evidence_details and not include_values and isinstance(item, str):
                    continue
                if evidence_details and not include_values and isinstance(item, (tuple, list)) and any(isinstance(v, str) for v in item):
                    continue
                normalized_key = str(key)
                if include_values and normalized_key in result:
                    raise ValueError(f"Cannot export duplicate stringified mapping key at '{_path}'.")
                normalized = _normalize(
                    item, include_values, evidence_details=evidence_details,
                    _active=_active, _path=f"{_path}[{index}]",
                )
                # Scalars such as NumPy timestamps can become text only after
                # conversion. Check the projected value as well as the input.
                if evidence_details and not include_values and _text_detail(normalized):
                    continue
                result[normalized_key] = normalized
            return result
        finally:
            _active.discard(id(value))
    if isinstance(value, (tuple, list)):
        if id(value) in _active:
            raise _circular_reference_error(_path)
        _active.add(id(value))
        try:
            return [
                _normalize(
                    item, include_values, evidence_details=evidence_details,
                    _active=_active, _path=f"{_path}[{index}]",
                )
                for index, item in enumerate(value)
            ]
        finally:
            _active.discard(id(value))
    if value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, np.datetime64):
        # .item() returns integer ticks at nanosecond resolution, losing the
        # timestamp's meaning. Format in NumPy to retain fractional precision.
        return None if np.isnat(value) else str(np.datetime_as_string(value, unit="auto"))
    if isinstance(value, np.timedelta64):
        return _timedelta_iso8601(value)
    if (
        isinstance(value, np.ma.MaskedArray)
        and value.size == 1
        and value.dtype.fields is None
        and np.ma.is_masked(value)
    ):
        # MaskedArray.item() reads the backing buffer even for a masked entry.
        # Check the mask before any conversion, including for np.ma.masked.
        if value.ndim == 1:
            return [None]
        if value.ndim == 2:
            return [[None]]
        return None
    if isinstance(value, np.ndarray) and value.ndim in (1, 2) and value.dtype.kind in "biufc":
        # Preserve vector/matrix shape before .item() can unwrap a one-element array.
        return _normalize(
            value.tolist(), include_values, evidence_details=evidence_details,
            _active=_active, _path=_path,
        )
    if isinstance(value, np.ndarray) and value.dtype.kind in "Mm" and value.size == 1:
        # .item() can return integer ticks. Indexing preserves the scalar's time unit.
        scalar = value.flat[0]
        if isinstance(scalar, (np.datetime64, np.timedelta64)):
            normalized = _normalize(
                scalar, include_values, evidence_details=evidence_details,
                _active=_active, _path=_path,
            )
            if value.ndim == 1:
                return [normalized]
            if value.ndim == 2:
                return [[normalized]]
            return normalized
    if hasattr(value, "item"):
        try:
            unwrapped = value.item()
        except (ValueError, TypeError):
            pass
        else:
            if type(unwrapped) is not type(value):
                return _normalize(
                    unwrapped, include_values, evidence_details=evidence_details,
                    _active=_active, _path=_path,
                )
            # Extended floating-point scalars (such as numpy.longdouble) return
            # the same scalar type from .item(). Convert them to Python float
            # and apply the existing non-finite policy: NaN, infinities, and
            # extended values outside IEEE 754 float64 / JSON number range
            # normalize to None.
            if isinstance(unwrapped, Real) and not isinstance(unwrapped, (bool, Integral)):
                try:
                    coerced = float(unwrapped)
                except OverflowError:
                    return None
                return coerced if math.isfinite(coerced) else None
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def to_dict(context: Any, *, include_values: bool = False) -> dict[str, Any]:
    """Return an export-safe projection by default; opt in to local sample values.

    Dataclass instances expand into dictionaries of exported fields.
    Dataclass types serialize as ``str(value)`` without calling ``item()``.

    Default exports omit string details for ``Evidence`` and its subclasses.
    Pandas missing scalars, non-finite floats, and extended floating-point
    scalars outside IEEE 754 float64 / JSON number range normalize to ``None``.

    Single-element NumPy ``datetime64`` and ``timedelta64`` arrays use the same
    ISO 8601 formatting and precision as scalars, with ``NaT`` exported as
    ``None``. Vectors and matrices retain their list nesting. Zero-dimensional
    arrays and arrays with three or more dimensions export the value directly.
    Empty and multi-element temporal arrays keep NumPy's string representation.
    """
    result = _normalize(context, include_values)
    if not include_values:
        source_columns = getattr(context, "columns", ())
        for index, column in enumerate(result.get("columns", [])):
            statistics = column["statistics"]
            for field in ("minimum", "maximum", "date_range"):
                statistics[field] = None
            contributors = getattr(getattr(source_columns[index], "statistics", None), "contributor_count", None)
            if contributors is None:
                contributors = result["profile"]["row_count"] - statistics["missing_count"]
            if contributors < 3:
                for field in ("mean", "median", "standard_deviation", "skewness"):
                    statistics[field] = None
                statistics["quantiles"] = {}
                # Semantic evidence is also copied into column guidance.
                # Redact each exported copy without changing the local model.
                for owner in [column["semantic"], *column["recommendations"], *column["warnings"]]:
                    for evidence in owner["evidence"]:
                        if evidence["code"] == "numeric_value_variability":
                            evidence["details"].pop("standard_deviation", None)
    return result


def to_json(context: Any, *, indent: int | None = 2, include_values: bool = False) -> str:
    """Serialize a context using the standard JSON encoder."""
    return json.dumps(to_dict(context, include_values=include_values), indent=indent, sort_keys=True, ensure_ascii=False)
