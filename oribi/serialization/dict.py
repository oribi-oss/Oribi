"""JSON-compatible projection of the canonical model."""

import json
import math
import re
from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from datetime import date, datetime
from numbers import Integral, Real
from typing import Any

import numpy as np
import pandas as pd

from ..models.evidence import CategoricalContext


class _CircularReferenceError(ValueError):
    """Internal signal raised when normalization meets a cycle; surfaced as ValueError."""


def _circular_reference_error(path: str) -> _CircularReferenceError:
    location = f" at '{path}'" if path else ""
    return _CircularReferenceError(
        f"Cannot export circular reference{location}: the sampled values contain a cycle. "
        "Retry with include_values=False (the default) to omit sampled values."
    )


_UNIT_TO_NANOSECONDS = {
    "Y": None,
    "M": None,
    "W": 7 * 24 * 3600 * 10**9,
    "D": 24 * 3600 * 10**9,
    "h": 3600 * 10**9,
    "m": 60 * 10**9,
    "s": 10**9,
    "ms": 10**6,
    "us": 10**3,
    "μs": 10**3,
    "ns": 1,
}
_UNIT_RE = re.compile(r"^(\d*)([A-Za-zμ]+)$")


def _timedelta_iso8601(value: np.timedelta64) -> str | None:
    if np.isnat(value):
        return None
    # Scale fixed-unit ticks with Python integers so large durations keep
    # their full value instead of overflowing the int64 nanosecond range.
    ticks = None
    try:
        ticks = int(value.view(np.int64))
    except (AttributeError, TypeError, ValueError, OverflowError):
        ticks = None
    unit = None
    try:
        unit = str(value.dtype).split("[", 1)[1].rstrip("]")
    except (IndexError, AttributeError, ValueError):
        unit = None
    factor = None
    if unit is not None:
        match = _UNIT_RE.fullmatch(unit)
        if match is not None:
            multiplier_text, base = match.groups()
            multiplier = int(multiplier_text) if multiplier_text else 1
            base_factor = _UNIT_TO_NANOSECONDS.get(base)
            if base_factor is not None:
                factor = multiplier * base_factor
    if ticks is not None and factor is not None:
        nanoseconds = ticks * factor
        sign = "-" if nanoseconds < 0 else ""
        seconds, fraction = divmod(abs(nanoseconds), 1_000_000_000)
        precision = f".{fraction:09d}".rstrip("0") if fraction else ""
        return f"{sign}PT{seconds}{precision}S"
    # Fall back to pandas for variable or sub-nanosecond units.
    try:
        nanoseconds = int(value.astype("timedelta64[ns]").astype("int64"))
        if np.timedelta64(nanoseconds, "ns").astype(value.dtype) == value:
            sign = "-" if nanoseconds < 0 else ""
            seconds, fraction = divmod(abs(nanoseconds), 1_000_000_000)
            precision = f".{fraction:09d}".rstrip("0") if fraction else ""
            return f"{sign}PT{seconds}{precision}S"
    except (OverflowError, ValueError, TypeError):
        pass
    return pd.Timedelta(value).isoformat()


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
        if id(value) in _active:
            raise _circular_reference_error(_path)
        _active.add(id(value))
        try:
            result: dict[str, Any] = {}
            for field in fields(value):
                if not include_values and (
                    field.name == "top_values"
                    or (isinstance(value, CategoricalContext) and field.name == "values")
                ):
                    result[field.name] = []
                else:
                    result[field.name] = _normalize(
                        getattr(value, field.name), include_values,
                        evidence_details=(type(value).__name__ == "Evidence" and field.name == "details"),
                        _active=_active, _path=f"{_path}.{field.name}" if _path else field.name,
                    )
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
                result[normalized_key] = _normalize(
                    item, include_values, evidence_details=evidence_details,
                    _active=_active, _path=f"{_path}[{index}]",
                )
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
    if isinstance(value, np.ndarray) and value.ndim == 1 and value.dtype.kind in "biufc":
        # Preserve vector shape before .item() can unwrap a one-element array.
        return _normalize(
            value.tolist(), include_values, evidence_details=evidence_details,
            _active=_active, _path=_path,
        )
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

    Pandas missing scalars, non-finite floats, and extended floating-point
    scalars outside IEEE 754 float64 / JSON number range normalize to ``None``.
    """
    result = _normalize(context, include_values)
    if not include_values:
        for column in result.get("columns", []):
            statistics = column["statistics"]
            for field in ("minimum", "maximum", "date_range"):
                statistics[field] = None
            if result["profile"]["row_count"] - statistics["missing_count"] < 3:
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
