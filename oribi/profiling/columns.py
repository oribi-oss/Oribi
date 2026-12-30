"""Statistics for observed columns."""

import math
import warnings
from collections import Counter
from collections.abc import Iterable
from datetime import date, datetime, time, timedelta, timezone
from decimal import Context, Decimal, localcontext
from fractions import Fraction
from heapq import nsmallest
from itertools import groupby
from numbers import Integral
from sys import float_info
from typing import Any, cast
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from ..models.profile import StatisticsContext
from .observations import ColumnObservation


def _snapshot_top_value(value: Any, copies: dict[int, Any]) -> Any:
    """Detach containers and array buffers without copying arbitrary Python objects."""
    kind = type(value)
    if (kind is np.ndarray and value.dtype.kind in "biufcMm") or kind is np.ma.MaskedArray:
        # MaskedArray.copy() detaches both data and mask. Keeping the original
        # mask would let a later edit reveal a value in an existing report.
        identity = id(value)
        if identity not in copies:
            copies[identity] = value.copy()
        return copies[identity]
    if kind is tuple:
        # A tuple is immutable but can hold a mutable list or dict; rebuild it
        # with each item detached so a later edit to the source cannot reach
        # into an exported snapshot (issue #47 covered bare list and dict cells).
        return tuple(_snapshot_top_value(item, copies) for item in value)
    if kind is not list and kind is not dict and kind is not bytearray and kind is not set:
        return value

    identity = id(value)
    if identity in copies:
        return copies[identity]

    # Byte buffers and sets can change in place. Copy the built-in container
    # once, preserving shared references without invoking subclass copy hooks.
    if kind is bytearray or kind is set:
        copies[identity] = value.copy()
        return copies[identity]

    # Register the copy before visiting children so cycles keep their shape.
    if kind is list:
        items: list[Any] = []
        copies[identity] = items
        items.extend(_snapshot_top_value(item, copies) for item in value)
        return items

    entries: dict[Any, Any] = {}
    copies[identity] = entries
    entries.update((key, _snapshot_top_value(item, copies)) for key, item in value.items())
    return entries


# Pandas nullable indexes can yield NumPy scalars instead of Python scalars.
_INTEGER_TYPES = {id(int)} | {
    id(pd.api.types.pandas_dtype(dtype).type)
    for dtype in ("int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64", "longlong", "ulonglong")
}
_PANDAS_SCALARS = tuple(pd.api.types.pandas_dtype(dtype).type for dtype in (
    "bool", "float16", "float32", "float64", "longdouble", "complex64", "complex128",
    "clongdouble", "bytes", "datetime64", "timedelta64",
))
# Key the whitelist by type identity so custom metaclasses cannot influence it.
_SCALAR_TYPES = {
    id(kind): f"{kind.__module__}.{kind.__qualname__}"
    for kind in (bool, float, complex, bytes, Decimal, date, timedelta, pd.Timedelta, pd.Period, *_PANDAS_SCALARS)
}


def _stable_value_key(value: Any) -> tuple[str, Any]:
    """Order known values first. Opaque objects tie in pandas count order."""
    kind = type(value)
    if issubclass(kind, str):
        return "builtins.str", str.__str__(value)
    if id(kind) in _INTEGER_TYPES:
        return "builtins.int", int(value)
    if kind is Fraction:
        return "fractions.Fraction", (value.numerator, value.denominator)
    type_name = _SCALAR_TYPES.get(id(kind))
    if type_name is not None:
        return type_name, repr(value)
    if kind is pd.Timestamp:
        return "pandas.Timestamp", str(value.asm8)
    if kind is pd.Interval:
        return "pandas.Interval", (_stable_value_key(value.left), _stable_value_key(value.right), value.closed)
    if kind is datetime or kind is time:
        tz_type = type(value.tzinfo)
        if value.tzinfo is None or tz_type is timezone or tz_type is ZoneInfo:
            return f"datetime.{kind.__name__}", value.isoformat()
    if kind is tuple or kind is frozenset:
        keys = tuple(_stable_value_key(item) for item in value)
        return f"builtins.{kind.__name__}", tuple(sorted(keys)) if kind is frozenset else keys
    return "~", ""


def _top_values(counts: pd.Series, limit: int) -> tuple[tuple[Any, int], ...]:
    """Select by frequency first and rank only ties that can affect the result."""
    if len(counts) <= max(32, limit):
        ordered = sorted(
            ((value, int(count)) for value, count in counts.items() if count > 0),
            key=lambda item: (-item[1], _stable_value_key(item[0])),
        )
        return tuple(ordered[:limit])

    # There are usually few distinct frequencies even for very wide ties.
    frequencies = counts.value_counts(sort=False).sort_index(ascending=False)
    cutoff = frequencies.index[int(frequencies.cumsum().searchsorted(limit))]
    if cutoff == 0:
        return _top_values(counts[counts > 0], limit)

    ranked: list[tuple[Any, int]] = []
    ties = counts.index
    if len(frequencies) > 1:
        leaders = counts[counts > cutoff].sort_values(ascending=False, kind="stable")
        for count, group in groupby(leaders.items(), key=lambda item: item[1]):
            values = [value for value, _ in group]
            if len(values) > 1:
                values.sort(key=_stable_value_key)
            ranked.extend((value, int(count)) for value in values)
        ties = counts.index[counts == cutoff]
    value_index = ties.categories if isinstance(ties, pd.CategoricalIndex) else ties
    key = str.__str__ if value_index.inferred_type == "string" else _stable_value_key
    ranked.extend((value, int(cutoff)) for value in nsmallest(limit - len(ranked), ties, key=key))
    return tuple(ranked)


def _mean_without_overflow(sample: pd.Series) -> float:
    """Mean of finite float64 values that stays finite when the sum overflows.

    The plain reduction is kept whenever it stays finite. Only when adding the
    observations overflows first, rescale by the largest magnitude so the
    intermediate sum is bounded by the observation count instead.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        result = float(sample.mean())
    if math.isfinite(result):
        return result
    peak = max((abs(float(value)) for value in sample), default=0.0)
    if peak == 0.0:
        return 0.0
    return float((sample / peak).mean()) * peak


def _median_without_overflow(sample: pd.Series) -> float:
    """Median of finite float64 values that stays finite on huge inputs.

    The plain reduction is kept whenever it stays finite. Only when averaging
    the two middle values overflows first, halve each middle value before
    adding them so the midpoint cannot overflow.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        result = float(sample.median())
    if math.isfinite(result):
        return result
    ordered = sorted(float(value) for value in sample)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return ordered[middle - 1] / 2.0 + ordered[middle] / 2.0


def _float_quartiles_without_overflow(sample: pd.Series) -> dict[str, float]:
    """Interpolate between finite endpoints without overflowing their difference."""
    ordered = sorted(float(value) for value in sample)
    quartiles: dict[str, float] = {}
    for numerator in (1, 2, 3):
        index, remainder = divmod((len(ordered) - 1) * numerator, 4)
        lower = ordered[index]
        value = lower
        if remainder:
            upper = ordered[index + 1]
            weight = remainder / 4
            distance = upper - lower
            if not math.isfinite(distance):
                # Opposite signs and a difference too large for float64.
                value = (1 - weight) * lower + weight * upper
            elif weight < 0.5:
                value = lower + weight * distance
            else:
                value = upper - (1 - weight) * distance
        quartiles[str(numerator / 4)] = value
    return quartiles


def _float_sample_deviation(sample: pd.Series) -> float:
    """Preserve sample standard deviation when its intermediate variance is out of range."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=RuntimeWarning, message="overflow encountered")
        result = float(sample.std())

    # Subnormal variances lose precision before the square root; a zero
    # result may also be an underflow instead of a truly constant sample.
    if math.isfinite(result) and result >= math.sqrt(float_info.min):
        return result
    peak = max(abs(float(sample.min())), abs(float(sample.max())))
    if peak == 0:
        return 0.0

    # Scale by an exact power of two (including for subnormal inputs), then
    # translate before reduction to preserve close values at a large offset.
    _, exponent = math.frexp(peak)
    scaled = sample.map(lambda value: math.ldexp(float(value), -exponent))
    scaled_deviation = float((scaled - scaled.iloc[0]).std())
    try:
        return math.ldexp(scaled_deviation, exponent)
    except OverflowError:
        return math.inf


def _float_sample_skewness(sample: pd.Series) -> float | None:
    """Preserve sample skewness for finite float64 values across shifts and scales."""
    minimum = float(cast(Any, sample.min()))
    maximum = float(cast(Any, sample.max()))
    peak = max(abs(minimum), abs(maximum))
    if peak == 0.0 or maximum == minimum:
        return None

    # Always rescale by exact powers of two and translate before calling
    # pandas .skew() so small intermediate moments cannot round to 0.0, extreme
    # values cannot overflow/underflow, and large offsets retain precision.
    _, exponent = math.frexp(peak)
    scaled = sample.map(lambda value: math.ldexp(float(cast(Any, value)), -exponent))
    origin = float(cast(Any, scaled.min()))
    centered = scaled - origin
    spread_peak = float(cast(Any, centered.max()))
    if spread_peak == 0.0:
        return None
    _, spread_exponent = math.frexp(spread_peak)
    normalized = centered.map(lambda value: math.ldexp(float(cast(Any, value)), -spread_exponent))
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", category=RuntimeWarning, message="(overflow|invalid value) encountered"
        )
        rescaled = normalized.skew()
    if pd.isna(rescaled) or not math.isfinite(float(cast(Any, rescaled))):
        return None
    return float(cast(Any, rescaled))


def _interpolate_quartile(ordered: list[int], scale: int, quartile: int) -> float:
    """Interpolate exact scaled integers at an integer multiple of one quarter."""
    index, remainder = divmod((len(ordered) - 1) * quartile, 4)
    lower = ordered[index] * 4
    if remainder:
        lower += (ordered[index + 1] - ordered[index]) * remainder
    return float(Fraction(lower, 4 * scale))


# Digits below 1e-400 are far under half the smallest float64 subnormal, so
# they only matter for exact rounding ties in mean, median, deviation and quantiles.
# ponytail: rounded away to bound the common denominator; exact ties at that scale
# are not preserved, and skewness is withheld when the rounding is visible in the
# spread (for example, a column whose values all sit near 1e-400).
_MIN_DECIMAL_EXPONENT = -400
_DECIMAL_FLOOR = Decimal(f"1e{_MIN_DECIMAL_EXPONENT}")
_MAX_DECIMAL_DENOMINATOR = 10 ** -_MIN_DECIMAL_EXPONENT
# Rounding errors this many orders below the spread cannot move float64 skewness.
_SKEWNESS_SPREAD_DIGITS = 20


def _decimal_statistics(decimals: list[Decimal], include_quantiles: bool) -> tuple[dict[str, Any], bool]:
    # Put every value over one common denominator so sums, ordering and
    # interpolation stay exact in Python integers. Fixed-scale currency has a
    # single denominator, so this costs one C call and one multiply per value.
    ratios: list[tuple[int, int] | None] = [
        value.as_integer_ratio() if value.adjusted() >= _MIN_DECIMAL_EXPONENT else None
        for value in decimals
    ]
    # A tiny value or a long coefficient would make its denominator every row's
    # scale. Round just those values; finite inputs are below 1e309, so 800
    # digits always hold the result.
    deep = [
        index for index, ratio in enumerate(ratios)
        if ratio is None or ratio[1] > _MAX_DECIMAL_DENOMINATOR
    ]
    rounding_changed_values = False
    if deep:
        with localcontext(Context(prec=800)):
            for index in deep:
                rounded = decimals[index].quantize(_DECIMAL_FLOOR)
                rounding_changed_values |= rounded != decimals[index]
                ratios[index] = rounded.as_integer_ratio()
    exact_ratios = cast(list[tuple[int, int]], ratios)
    denominators = {denominator for _, denominator in exact_ratios}
    scale = math.lcm(*denominators)
    exact = sorted(numerator * (scale // denominator) for numerator, denominator in exact_ratios)
    del ratios, exact_ratios  # Free one tuple per row before building the float sample.
    origin = exact[0]
    # Translate and scale by the exact span so a large offset cannot round
    # away small differences before float64 dispersion is computed.
    span = exact[-1] - origin or 1
    centered = pd.Series(np.fromiter(((value - origin) / span for value in exact), dtype="float64", count=len(exact)))
    deviation = None
    if len(exact) > 1:
        # The span can exceed float64 even when the deviation is representable.
        try:
            deviation = float(Fraction(_float_sample_deviation(centered)) * Fraction(span, scale))
        except OverflowError:
            pass
    median = _interpolate_quartile(exact, scale, 2)
    values: dict[str, Any] = {
        "minimum": min(decimals),
        "maximum": max(decimals),
        "mean": float(Fraction(sum(exact), len(exact) * scale)),
        "median": median,
        "standard_deviation": deviation,
    }
    if include_quantiles:
        values["quantiles"] = {
            "0.25": _interpolate_quartile(exact, scale, 1),
            "0.5": median,
            "0.75": _interpolate_quartile(exact, scale, 3),
        }
    # Skewness is scale-free, so values snapped to the rounding grid can report a
    # confident but wrong shape. Withhold it unless the spread dwarfs that grid.
    skewness_reliable = not rounding_changed_values or (
        span * 10 ** -(_MIN_DECIMAL_EXPONENT + _SKEWNESS_SPREAD_DIGITS) >= scale
    )
    if len(exact) >= 3 and centered.nunique() > 1 and skewness_reliable:
        values["skewness"] = _float_sample_skewness(centered)
    fractional = denominators != {1} or any(
        decimals[index] != decimals[index].to_integral_value() for index in deep
    )
    return values, fractional


def _integers_beyond_fixed_width(values: pd.Series) -> list[int] | None:
    """Return object-backed integers that pandas can only convert to float64.

    ``pd.to_numeric`` keeps integer objects exact while they fit one of int64
    or uint64. Outside those ranges it returns float64, which collapses
    neighbouring values at magnitudes of 2**53 and above.
    """
    if isinstance(values.dtype, pd.SparseDtype):
        # Sparse object columns hold the same integers as dense ones.
        values = cast(Any, values).sparse.to_dense()
    if values.dtype != object:
        return None
    if not all(isinstance(value, Integral) and not isinstance(value, bool) for value in values):
        return None
    integers = [int(value) for value in values]
    lowest, highest = min(integers), max(integers)
    if -(1 << 63) <= lowest and highest < (1 << 63):
        return None
    if 0 <= lowest and highest < (1 << 64):
        return None
    return integers


def _exact_integer_statistics(integers: list[int], include_quantiles: bool) -> dict[str, Any]:
    """Summarise Python integers without first rounding them to float64."""
    exact = sorted(integers)
    origin = exact[0]
    # Translate and scale by the exact span, as for Decimal values, so a large
    # offset cannot round away small differences before float64 dispersion.
    span = exact[-1] - origin or 1
    centered = pd.Series(
        np.fromiter(((value - origin) / span for value in exact), dtype="float64", count=len(exact))
    )

    def representable(result: Any) -> float | None:
        # A center or spread at or beyond 2**1024 has no float64 value.
        try:
            return float(result())
        except OverflowError:
            return None

    median = representable(lambda: _interpolate_quartile(exact, 1, 2))
    values: dict[str, Any] = {
        "minimum": exact[0],
        "maximum": exact[-1],
        "mean": representable(lambda: Fraction(sum(exact), len(exact))),
        "median": median,
        "standard_deviation": (
            representable(lambda: Fraction(_float_sample_deviation(centered)) * span)
            if len(exact) > 1 else None
        ),
        "zero_count": sum(value == 0 for value in exact),
        "negative_count": sum(value < 0 for value in exact),
    }
    if include_quantiles:
        values["quantiles"] = {
            "0.25": representable(lambda: _interpolate_quartile(exact, 1, 1)),
            "0.5": median,
            "0.75": representable(lambda: _interpolate_quartile(exact, 1, 3)),
        }
    if len(exact) >= 3 and centered.nunique() > 1:
        values["skewness"] = _float_sample_skewness(centered)
    return values


def _integer_exceeds_float64(value: Any) -> bool:
    """Compare Python integers directly, without converting them to float."""
    return isinstance(value, int) and not -float_info.max <= value <= float_info.max


def _object_counts(values: Iterable[Any]) -> pd.Series:
    """Count object values under an object index, in order of first appearance.

    ``Series.value_counts`` builds its index by inference, and older pandas
    raises ``OverflowError`` there for an integer beyond the float64 range.
    """
    counts = Counter(values)
    return pd.Series(list(counts.values()), index=pd.Index(list(counts), dtype=object), dtype="int64")


def _verify_int64_sum(sample: pd.Series) -> bool:
    """Check each sign separately to cover every possible accumulation order."""
    limit = 1 << 63
    positive, negative = 0, 0
    for value in sample:
        integer = int(value)
        if integer > 0:
            positive += integer
            if positive >= limit:
                return False
        else:
            negative += integer
            if negative < -limit:
                return False
    return True


def signed_float64_terms_may_overflow(terms: int, max_magnitude: float) -> bool:
    """Conservatively check whether summing ``terms`` floats of ``max_magnitude`` can overflow float64."""
    if terms <= 1 or max_magnitude <= 0.0:
        return False
    safe_limit = float_info.max / (1.0 + (terms - 1) * float_info.epsilon)
    return max_magnitude > safe_limit / terms


def verify_float64_sum(values: Iterable[Any]) -> bool:
    """Check each sign separately so cancellation cannot hide a float64 partial overflow."""
    positives: list[float] = []
    negatives: list[float] = []
    for raw in values:
        if pd.isna(raw):
            continue
        value = float(raw)
        if not math.isfinite(value):
            return False
        if value > 0.0:
            positives.append(value)
        elif value < 0.0:
            negatives.append(-value)
    for bucket in (positives, negatives):
        if len(bucket) <= 1:
            continue
        # Scale by an exact power of two so math.fsum cannot hit its internal
        # intermediate overflow above float_info.max / 2 on safe sums.
        try:
            scaled_subtotal = math.fsum(v * 0.25 for v in bucket)
        except OverflowError:
            return False
        if not math.isfinite(scaled_subtotal):
            return False
        safe_scaled_limit = (float_info.max * 0.25) / (1.0 + (len(bucket) - 1) * float_info.epsilon)
        if scaled_subtotal > safe_scaled_limit:
            return False
    return True


def profile_column(
    obs: ColumnObservation, row_count: int, top_k: int, include_quantiles: bool,
) -> tuple[StatisticsContext, bool, int]:
    """Return public statistics, the fractional-value signal and the non-finite count."""
    s = obs.series
    denom = row_count or 1
    non_null = s.dropna()
    values: dict[str, Any] = {}
    has_fractional_values = False
    non_finite_count = 0
    contributor_count: int | None = None
    if obs.is_decimal and len(non_null):
        original = [value if isinstance(value, Decimal) else Decimal(int(value)) for value in non_null]
        decimals = [value for value in original if math.isfinite(value)]
        obs.finite_count = len(decimals)
        non_finite_count = len(non_null) - obs.finite_count
        if non_finite_count and obs.fallback_counts is None and any(
            _integer_exceeds_float64(value) for value in non_null
        ):
            obs.fallback_counts = (_object_counts(non_null), True)
        contributor_count = obs.finite_count
        if decimals:
            values, has_fractional_values = _decimal_statistics(decimals, include_quantiles)
            if not isinstance(s.dtype, pd.ArrowDtype):
                # Object-backed bounds have always been float64; keep that public contract.
                values["minimum"] = float(values["minimum"])
                values["maximum"] = float(values["maximum"])
        values.update(
            zero_count=sum(value == 0 for value in original),
            negative_count=sum(value < 0 for value in original),
        )
    elif (
        obs.logical_type == "numeric"
        and len(non_null)
        and (integers := _integers_beyond_fixed_width(non_null)) is not None
    ):
        # Every value is an exact integer, so none is non-finite or fractional.
        obs.finite_count = len(integers)
        values = _exact_integer_statistics(integers, include_quantiles)
        if obs.fallback_counts is None:
            # Top values and cardinality read these counts in place of
            # value_counts(), which older pandas cannot index for such integers.
            obs.fallback_counts = (_object_counts(integers), True)
    elif obs.logical_type == "numeric" and len(non_null):
        numeric_series = (
            cast(Any, non_null).sparse.to_dense()
            if isinstance(non_null.dtype, pd.SparseDtype)
            else non_null
        )
        if numeric_series.dtype == object and obs.is_float:
            # Even errors="coerce" can raise on an oversized Python int. Use
            # signed infinities only for reductions, keeping the original keys.
            adjusted = None
            for position, value in enumerate(numeric_series):
                if not _integer_exceeds_float64(value):
                    continue
                if adjusted is None:
                    adjusted = numeric_series.to_numpy(copy=True)
                adjusted[position] = -math.inf if value < 0 else math.inf
            if adjusted is not None:
                if obs.fallback_counts is None:
                    obs.fallback_counts = (_object_counts(numeric_series), True)
                numeric_series = pd.Series(adjusted, index=numeric_series.index, dtype=object)
        numeric = pd.to_numeric(numeric_series, errors="coerce").dropna()
        if len(numeric):
            def finite_or_none(value: Any) -> float | None:
                if pd.isna(value):
                    return None
                result = float(value)
                return result if math.isfinite(result) else None

            # Pandas' mean/median/std/skew emit a RuntimeWarning and can yield
            # NaN when the series holds infinities (e.g. nanops computes
            # (avg - values) ** 2 over inf). Compute the moment statistics on
            # the finite subset so no warning is raised; infinities are simply
            # excluded rather than turning the whole statistic into NaN.
            finite = numeric[numeric.map(math.isfinite)]
            obs.finite_count = len(finite)
            non_finite_count = len(numeric) - len(finite)
            contributor_count = len(finite)
            # Reductions run in float64: narrow dtypes overflow on intermediate
            # values. Squaring a float16 deviation from a large mean, or
            # interpolating between float16 quantiles, can yield inf/NaN even
            # when the input values and the correct result are finite. Every
            # supported float value is exactly representable in float64.
            sample = (
                finite.astype("float64")
                if pd.api.types.is_float_dtype(finite.dtype)
                else finite
            )
            if pd.api.types.is_float_dtype(finite.dtype):
                # Use the already-filtered finite values; Arrow-backed Series
                # do not implement modulo.
                has_fractional_values = bool(((sample.to_numpy() % 1) != 0).any())
            minimum = finite.min() if len(finite) else None
            maximum = finite.max() if len(finite) else None
            dispersion_sample = sample
            if minimum is not None and maximum is not None and pd.api.types.is_integer_dtype(sample.dtype):
                magnitude = max(abs(int(minimum)), abs(int(maximum)))
                if magnitude * len(sample) >= 2**63:
                    obs.int64_sum_verified = _verify_int64_sum(sample)
                if magnitude >= 2**53:
                    # Translate in Python integers before float conversion to
                    # preserve small differences and avoid fixed-width overflow.
                    origin = int(minimum)
                    dispersion_sample = sample.map(lambda value: float(int(value) - origin))
            elif (
                minimum is not None
                and maximum is not None
                and non_finite_count == 0
                and pd.api.types.is_float_dtype(sample.dtype)
            ):
                float_magnitude = max(abs(float(minimum)), abs(float(maximum)))
                if signed_float64_terms_may_overflow(len(sample), float_magnitude):
                    obs.float64_sum_verified = verify_float64_sum(sample)
            if len(sample) and pd.api.types.is_float_dtype(sample.dtype):
                # Mean and median add observations before dividing, so a sum
                # of huge finite values can overflow even when the center is
                # representable. Keep the plain reductions for every other
                # dtype, where the float64 conversion cannot overflow.
                mean = finite_or_none(_mean_without_overflow(sample))
                median = finite_or_none(_median_without_overflow(sample))
            else:
                mean = finite_or_none(sample.mean()) if len(sample) else None
                median = finite_or_none(sample.median()) if len(sample) else None
            deviation = None
            if len(sample) > 1:
                if pd.api.types.is_float_dtype(sample.dtype):
                    deviation = finite_or_none(_float_sample_deviation(sample))
                else:
                    deviation = finite_or_none(dispersion_sample.std())
            values.update(
                minimum=minimum,
                maximum=maximum,
                mean=mean,
                median=median,
                standard_deviation=deviation,
            )
            values["zero_count"] = int((numeric == 0).sum())
            values["negative_count"] = int((numeric < 0).sum())
            if include_quantiles:
                quantile_sample = sample
                if len(sample) and isinstance(sample.iloc[0], Decimal):
                    # Decimal interpolation cannot multiply by floating-point weights.
                    quantile_sample = sample.astype("float64")
                elif (
                    minimum is not None
                    and maximum is not None
                    and pd.api.types.is_signed_integer_dtype(sample.dtype)
                ):
                    itemsize = getattr(sample.dtype, "itemsize", 8)
                    signed_limit = 1 << (itemsize * 8 - 1)
                    # Interpolation subtracts the endpoints in the input dtype.
                    if int(maximum) - int(minimum) >= signed_limit:
                        quantile_sample = sample.astype("float64")
                if (
                    minimum is not None
                    and maximum is not None
                    and pd.api.types.is_float_dtype(sample.dtype)
                    and not math.isfinite(float(maximum) - float(minimum))
                ):
                    values["quantiles"] = _float_quartiles_without_overflow(sample)
                else:
                    values["quantiles"] = (
                        {str(q): finite_or_none(v) for q, v in quantile_sample.quantile([.25, .5, .75]).items()}
                        if len(sample) else {}
                    )
            if len(sample) >= 3 and sample.nunique() > 1:
                if pd.api.types.is_float_dtype(sample.dtype):
                    values["skewness"] = _float_sample_skewness(sample)
                else:
                    # Cubed deviations may still be unrepresentable. Keep the
                    # existing skewness result without warning about its intermediates.
                    with warnings.catch_warnings():
                        warnings.filterwarnings(
                            "ignore", category=RuntimeWarning, message="(overflow|invalid value) encountered"
                        )
                        values["skewness"] = finite_or_none(dispersion_sample.skew())
    elif obs.logical_type == "temporal" and len(non_null):
        values["minimum"] = non_null.min()
        values["maximum"] = non_null.max()
        values["date_range"] = f"{values['minimum']} to {values['maximum']}"
    if top_k > 0 and len(non_null) and (obs.logical_type in {"text", "categorical", "boolean", "unknown", "duration"} or obs.distinct_count <= top_k * 4):
        if obs.fallback_counts is not None:
            fallback, original_values = obs.fallback_counts
            counts = fallback if original_values else None
        else:
            try:
                counts = non_null.value_counts(sort=False, dropna=True)
            except (TypeError, ValueError):
                counts = None
        if counts is not None:
            ranked = _top_values(counts, top_k)
            values["top_values"] = tuple((_snapshot_top_value(k, {}), count) for k, count in ranked)
            values["top_frequencies"] = tuple(count for _, count in ranked)
    statistics = StatisticsContext(
        missing_count=obs.missing_count,
        missing_rate=obs.missing_count / denom,
        distinct_count=obs.distinct_count,
        distinct_rate=obs.distinct_count / denom,
        contributor_count=contributor_count,
        **values,
    )
    return statistics, has_fractional_values, non_finite_count
