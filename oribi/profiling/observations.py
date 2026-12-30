"""Per-call memoized observations shared across detectors."""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from functools import cached_property
from importlib import import_module
from numbers import Integral
from typing import TYPE_CHECKING, Any, cast

import pandas as pd

from ..exceptions import InvalidInputError
from ..models.evidence import Evidence
from .temporal import date_like_evidence

if TYPE_CHECKING:
    from ..api import ProfileOptions


@dataclass
class ColumnObservation:
    name: str
    series: pd.Series
    missing_count: int
    distinct_count: int
    logical_type: str
    stats: dict[str, Any] = field(default_factory=dict)
    date_evidence: Evidence | None = None
    distinct_count_exact: bool = True
    fallback_counts: tuple[pd.Series, bool] | None = None
    is_decimal: bool = False
    is_float: bool = False
    finite_count: int = 0
    int64_sum_verified: bool = False
    float64_sum_verified: bool = False

    @cached_property
    def positive_whole_counts(self) -> bool:
        """Check a declared count column once, using its original numeric values."""
        return 0 < self.finite_count == len(self.series) and all(
            value > 0 and value == int(value) for value in self.series
        )


def _has_decimal_and_integer_values(values: pd.Series) -> bool:
    return all(
        isinstance(value, Decimal) or (not isinstance(value, bool) and isinstance(value, Integral))
        for value in values
    ) and any(isinstance(value, Decimal) for value in values)


class AnalysisSession:
    def __init__(self, frame: pd.DataFrame, options: ProfileOptions):
        if not isinstance(frame, pd.DataFrame):
            raise InvalidInputError("inspect() expects a pandas DataFrame")
        if not frame.columns.is_unique:
            raise InvalidInputError("DataFrame column labels must be unique")
        if any(not isinstance(c, str) for c in frame.columns):
            raise InvalidInputError("DataFrame column labels must be strings")
        self.frame = frame
        self.options = options
        self.observations: dict[Any, ColumnObservation] = {}
        self._unique_partitions: dict[tuple[str, ...], bool] = {}

    def has_unique_partition(self, columns: tuple[str, ...]) -> bool:
        """Check that every declared key is complete, exact, and occurs once."""
        key = tuple(sorted(set(columns)))
        if not key:
            return False
        if key not in self._unique_partitions:
            observations = tuple(self.observe(name) for name in key)
            if any(not obs.distinct_count_exact or obs.missing_count for obs in observations):
                unique = False
            elif len(key) == 1:
                unique = observations[0].distinct_count == len(self.frame)
            else:
                try:
                    if any(isinstance(obs.series.dtype, pd.SparseDtype) for obs in observations):
                        values = pd.DataFrame({
                            obs.name: (
                                pd.Series(cast(pd.arrays.SparseArray, obs.series.array).to_dense())
                                if isinstance(obs.series.dtype, pd.SparseDtype)
                                else obs.series.reset_index(drop=True)
                            )
                            for obs in observations
                        })
                    else:
                        values = self.frame[list(key)]
                    unique = not values.duplicated().any()
                except (TypeError, ValueError, NotImplementedError, AttributeError):
                    unique = False
            self._unique_partitions[key] = unique
        return self._unique_partitions[key]

    def observe(self, name: Any) -> ColumnObservation:
        if name in self.observations:
            return self.observations[name]
        series = self.frame[name]
        if pd.api.types.is_complex_dtype(series.dtype):
            raise InvalidInputError(f"Complex-valued column {name!r} is not supported")
        missing = int(series.isna().sum())
        distinct_count_exact = True
        fallback_counts = None
        try:
            distinct = int(series.nunique(dropna=True))
        except (TypeError, ValueError):
            # Keep these values ineligible for exact key verification.
            distinct_count_exact = False
            observed = series.dropna()
            try:
                counts = observed.value_counts(dropna=True, sort=False)
            except (TypeError, ValueError):
                counts = observed.astype(str).value_counts(dropna=True, sort=False)
                original_values = False
            else:
                original_values = True
            # These index labels can themselves be arrays. On pandas 2.x
            # converting a boolean Series indexer may probe such labels for
            # __array_interface__. The mask is already in positional order.
            counts = counts.iloc[counts.to_numpy() > 0]
            fallback_counts = (counts, original_values)
            distinct = len(counts)
        date_evidence = None
        is_decimal = False
        is_float = pd.api.types.is_float_dtype(series.dtype)
        is_arrow_integer = False
        if isinstance(series.dtype, pd.ArrowDtype):
            # Older pandas predicates miss numeric Arrow extension dtypes.
            arrow_types = import_module("pyarrow.types")
            arrow_type = series.dtype.pyarrow_dtype
            is_decimal = arrow_types.is_decimal(arrow_type)
            is_float = arrow_types.is_floating(arrow_type)
            is_arrow_integer = arrow_types.is_integer(arrow_type)
        is_sparse_object = isinstance(series.dtype, pd.SparseDtype) and pd.api.types.is_object_dtype(
            series.dtype.subtype
        )
        if pd.api.types.is_bool_dtype(series.dtype):
            logical = "boolean"
        elif pd.api.types.is_datetime64_any_dtype(series.dtype):
            logical = "temporal"
        elif getattr(series.dtype, "kind", None) == "m":
            # pandas can also classify sparse timedeltas as numeric.
            logical = "duration"
        elif is_decimal or is_float or is_arrow_integer or pd.api.types.is_numeric_dtype(series.dtype):
            logical = "numeric"
        elif isinstance(series.dtype, (pd.CategoricalDtype, pd.IntervalDtype)):
            # Native interval bins are grouping labels without a dtype conversion.
            logical = "categorical"
        elif isinstance(series.dtype, pd.PeriodDtype):
            # Native Period columns represent calendar intervals rather than
            # point timestamps or entity identifiers.
            logical = "unknown"
            date_evidence = Evidence(
                "period_dtype",
                "Column has a pandas Period dtype",
                {"dtype": str(series.dtype)},
            )
        elif (
            series.dtype == object
            or pd.api.types.is_string_dtype(series.dtype)
            or is_sparse_object
        ):
            values = series.dropna()
            if is_sparse_object:
                # Sparse object columns hold the same labels as dense ones.
                values = pd.Series(cast(pd.arrays.SparseArray, values.array).to_dense(), dtype=object)
            kind = "empty" if values.empty else pd.api.types.infer_dtype(values, skipna=False)
            is_decimal = kind == "decimal" or (
                kind == "mixed-integer" and _has_decimal_and_integer_values(values)
            )
            is_float = kind in {"floating", "mixed-integer-float"}
            if kind == "empty":
                logical = "unknown"
            elif kind == "boolean":
                logical = "boolean"
            elif is_decimal or kind in {"integer", "floating", "mixed-integer-float"}:
                logical = "numeric"
            elif kind == "string":
                logical = "text"
            elif kind == "timedelta":
                # Object-stored timedeltas are elapsed durations, not text labels.
                logical = "duration"
            elif kind == "period":
                # Object-stored Period values are calendar bins, not text labels.
                logical = "unknown"
            else:
                first_type = type(values.iloc[0])
                logical = "text" if issubclass(first_type, str) and all(type(value) is first_type for value in values) else "unknown"
            if logical in {"text", "unknown"}:
                date_evidence = date_like_evidence(values, kind, distinct)
        else:
            logical = "unknown"
        obs = ColumnObservation(
            str(name),
            series,
            missing,
            distinct,
            logical,
            date_evidence=date_evidence,
            distinct_count_exact=distinct_count_exact,
            fallback_counts=fallback_counts,
            is_decimal=is_decimal,
            is_float=is_float,
        )
        self.observations[name] = obs
        return obs
