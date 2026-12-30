import json
import math
import tracemalloc
import warnings
from decimal import Decimal
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest

from oribi import ProfileOptions, inspect


@pytest.mark.parametrize(
    ("readings", "expected"),
    [
        ([-1e308, 1e308], {"0.25": -5e307, "0.5": 0.0, "0.75": 5e307}),
        ([-1e308, 5e-324, 5e-324, 1e308], {"0.25": -2.5e307, "0.5": 5e-324, "0.75": 2.5e307}),
        ([-4.0, 2.0], {"0.25": -2.5, "0.5": -1.0, "0.75": 0.5}),
    ],
    ids=["wide-signed", "wide-with-subnormal-middle", "ordinary-signed"],
)
def test_float_quartiles_match_finite_linear_interpolation(readings, expected):
    frame = pd.DataFrame({"reading": readings})
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        stats = inspect(frame).get_column("reading").statistics

    assert stats.quantiles == pytest.approx(expected)
    assert stats.quantiles["0.5"] == stats.median
    assert not any("overflow encountered in subtract" in str(w.message) for w in recorded)
    disabled = inspect(frame, options=ProfileOptions(include_quantiles=False)).get_column("reading")
    assert disabled.statistics.quantiles == {}


@pytest.mark.parametrize("dtype", ["int8", "Int8", "int64", "Int64"])
def test_signed_integer_quantiles_do_not_overflow(dtype):
    bits = int(dtype[3:])
    lower = -(2 ** (bits - 1))
    upper = 2 ** (bits - 2)
    frame = pd.DataFrame({"amount": pd.Series([lower, upper], dtype=dtype)})

    stats = inspect(frame).get_column("amount").statistics

    assert stats.quantiles == pytest.approx({
        str(q): lower + q * (upper - lower) for q in (0.25, 0.5, 0.75)
    })


@pytest.mark.parametrize("dtype,base", [("Int64", 0), ("Int64", -(2**62)), ("UInt64", 2**63)])
@pytest.mark.parametrize("step", [0, 1])
def test_integer_dispersion_is_independent_of_offset(dtype, base, step):
    amounts = pd.Series([base, None, base + step, base + 2 * step], dtype=dtype)
    column = inspect(pd.DataFrame({"amount": amounts})).get_column("amount")
    assert column.statistics.standard_deviation == pytest.approx(step)
    assert int(column.statistics.minimum) == base
    assert int(column.statistics.maximum) == base + 2 * step
    if step:
        assert "constant_numeric_values" not in {item.code for item in column.semantic.evidence}


@pytest.mark.parametrize("repeat", [1, 2])
def test_decimal_prices_have_numeric_statistics_and_measure_semantics(repeat):
    values = [Decimal("1.01"), Decimal("2.02"), Decimal("3.03")]
    frame = pd.DataFrame({"price": pd.Series(values * repeat + [None], dtype=object)})
    original = frame.copy()
    column = inspect(frame).get_column("price")
    stats = column.statistics

    assert column.dtype == "object"
    assert column.logical_type == "numeric"
    assert column.semantic.role == "measure"
    assert any(e.code == "decimal_values" for e in column.semantic.evidence)
    assert stats.missing_count == 1
    assert stats.distinct_count == 3
    assert stats.minimum == pytest.approx(1.01)
    assert stats.maximum == pytest.approx(3.03)
    assert stats.mean == pytest.approx(2.02)
    assert stats.median == pytest.approx(2.02)
    assert stats.quantiles["0.5"] == pytest.approx(2.02)
    assert dict(stats.top_values) == dict.fromkeys(values, repeat)
    pd.testing.assert_frame_equal(frame, original)
    assert all(type(value) is Decimal for value in frame["price"].dropna())


def test_arrow_decimal_quartiles_preserve_profile_values():
    pa = pytest.importorskip("pyarrow")
    amounts = [Decimal("1.25"), Decimal("2.50"), Decimal("3.75")]
    dtype = pd.ArrowDtype(pa.decimal128(6, 2))
    frame = pd.DataFrame({"amount": pd.Series([*amounts, None], dtype=dtype)})
    original = frame.copy()
    disabled = inspect(frame, options=ProfileOptions(include_quantiles=False)).get_column("amount")
    assert disabled.statistics.mean == 2.5
    assert not disabled.statistics.quantiles

    object_frame = pd.DataFrame({"amount": pd.Series([*amounts, None], dtype=object)})
    expected = inspect(object_frame).get_column("amount").statistics.quantiles
    column = inspect(frame).get_column("amount")
    stats = column.statistics
    assert stats.quantiles == expected == {"0.25": 1.875, "0.5": 2.5, "0.75": 3.125}
    for profile in (column, disabled):
        assert profile.dtype == str(dtype)
        assert profile.logical_type == "numeric"
        assert profile.statistics.missing_count == 1
        assert isinstance(profile.statistics.minimum, Decimal)
        assert isinstance(profile.statistics.maximum, Decimal)
        assert profile.statistics.minimum == amounts[0]
        assert profile.statistics.maximum == amounts[-1]
        assert dict(profile.statistics.top_values) == dict.fromkeys(amounts, 1)
        assert all(isinstance(value, Decimal) for value, _ in profile.statistics.top_values)
    pd.testing.assert_frame_equal(frame, original)


def test_repeated_arrow_decimal_amounts_match_object_measures():
    pa = pytest.importorskip("pyarrow")
    dtype = pd.ArrowDtype(pa.decimal128(10, 2))
    fares = [Decimal(value) for value in ("9.30", "7.90", "14.90", "9.30")]
    arrow_frame = pd.DataFrame({"fare_amount": pd.Series([*fares, None], dtype=dtype)})
    object_frame = pd.DataFrame({"fare_amount": pd.Series([*fares, None], dtype=object)})

    arrow_context = inspect(arrow_frame)
    object_context = inspect(object_frame)
    arrow_column = arrow_context.get_column("fare_amount")
    object_column = object_context.get_column("fare_amount")

    assert arrow_column.semantic.role == object_column.semantic.role == "measure"
    assert [metric.name for metric in arrow_context.metrics] == [
        metric.name for metric in object_context.metrics
    ] == ["total_fare_amount"]
    assert arrow_column.dtype == str(dtype)
    assert arrow_frame["fare_amount"].dtype == dtype
    assert arrow_column.statistics.quantiles == object_column.statistics.quantiles


@pytest.mark.parametrize("storage", ["object", "arrow"])
@pytest.mark.parametrize("origin", ["0", "1234567890123456789012345678"])
def test_decimal_moments_preserve_fractional_steps(origin, storage):
    amounts = [Decimal(f"{origin}.{cents}") for cents in ("01", "02", "03", "04")]
    dtype = object if storage == "object" else pd.ArrowDtype(pytest.importorskip("pyarrow").decimal128(30, 2))
    frame = pd.DataFrame({"amount": pd.Series([*amounts, None], dtype=dtype)})

    result = inspect(frame)
    column = result.get_column("amount")
    stats = column.statistics
    assert column.semantic.role == "measure"
    assert any(metric.name == "total_amount" for metric in result.metrics)

    # Object-backed bounds keep their float64 contract; Arrow bounds stay exact.
    bound = float if storage == "object" else Decimal
    assert stats.minimum == bound(amounts[0]) and type(stats.minimum) is bound
    assert stats.maximum == bound(amounts[-1]) and type(stats.maximum) is bound
    assert stats.standard_deviation == pytest.approx(math.sqrt(1 / 6000))
    assert stats.skewness == pytest.approx(0)
    assert stats.mean == stats.median == float(Decimal(f"{origin}.025"))
    assert stats.quantiles == pytest.approx({
        "0.25": float(Decimal(f"{origin}.0175")),
        "0.5": float(Decimal(f"{origin}.025")),
        "0.75": float(Decimal(f"{origin}.0325")),
    })
    assert stats.missing_count == 1
    assert stats.zero_count == stats.negative_count == 0
    assert set(dict(stats.top_values)) == set(amounts)


def test_decimal_dispersion_survives_an_offset_much_larger_than_its_span():
    offset = "1" + "0" * 300
    fractional_prefix = "0" * 99
    values = [Decimal(f"{offset}.{fractional_prefix}{step}") for step in (1, 2, 3, 4)]
    result = inspect(pd.DataFrame({"amount": pd.Series(values, dtype=object)}))
    column = result.get_column("amount")

    assert column.statistics.minimum == column.statistics.maximum == 1e300
    assert column.statistics.standard_deviation == pytest.approx(math.sqrt(5 / 3) * 1e-100, abs=0)
    assert column.statistics.skewness == pytest.approx(0)
    assert column.semantic.role == "measure"
    assert any(metric.name == "total_amount" for metric in result.metrics)


@pytest.mark.parametrize("storage", ["object", "arrow"])
def test_decimal_quartiles_interpolate_before_rounding(storage):
    values = [Decimal("9007199254740994.75"), Decimal("9007199254740992.50")]
    dtype = object if storage == "object" else pd.ArrowDtype(pytest.importorskip("pyarrow").decimal128(18, 2))
    frame = pd.DataFrame({"amount": pd.Series(values, dtype=dtype)})
    stats = inspect(frame).get_column("amount").statistics

    expected = {
        "0.25": float(Decimal("9007199254740993.0625")),
        "0.5": float(Decimal("9007199254740993.625")),
        "0.75": float(Decimal("9007199254740994.1875")),
    }
    assert stats.quantiles == expected
    assert stats.quantiles["0.5"] == stats.median
    without_quantiles = inspect(frame, options=ProfileOptions(include_quantiles=False))
    assert without_quantiles.get_column("amount").statistics.median == expected["0.5"]
    assert without_quantiles.get_column("amount").statistics.quantiles == {}


@pytest.mark.parametrize(("values", "expected", "upper_quartile"), [
    (["-1e308", "0", "1e308"], 1e308, 5e307),
    (["-1e308", "1e308"], math.sqrt(2) * 1e308, 5e307),
    (["-1.7e308", "1.7e308"], None, 8.5e307),
])
def test_decimal_dispersion_is_restored_without_converting_the_span_to_float(values, expected, upper_quartile):
    frame = pd.DataFrame({"amount": pd.Series([Decimal(value) for value in values], dtype=object)})
    stats = inspect(frame).get_column("amount").statistics
    if expected is None:
        assert stats.standard_deviation is None
    else:
        assert stats.standard_deviation == pytest.approx(expected)
    assert stats.quantiles == {"0.25": -upper_quartile, "0.5": 0.0, "0.75": upper_quartile}


def test_numeric_quantiles_without_finite_values_are_empty():
    frame = pd.DataFrame({"amount": [float("-inf"), float("inf"), None]})
    column = inspect(frame).get_column("amount")
    assert column.statistics.quantiles == {}


@pytest.mark.parametrize("fill_value", [None, False])
def test_sparse_object_flags_match_dense_with_implicit_values(fill_value):
    values = [True, False, None, True, False]
    sparse = pd.Series(pd.arrays.SparseArray(values, dtype=pd.SparseDtype(object, fill_value)))
    dense = pd.Series(values, dtype=object)

    actual = inspect(pd.DataFrame({"is_active": sparse})).get_column("is_active")
    expected = inspect(pd.DataFrame({"is_active": dense})).get_column("is_active")

    assert actual.dtype == str(sparse.dtype)
    assert actual.logical_type == expected.logical_type == "boolean"
    assert actual.semantic == expected.semantic
    assert actual.semantic.role == "boolean"
    assert actual.recommendations == expected.recommendations
    assert actual.statistics == expected.statistics


def test_decimal_numeric_moments_exclude_infinities():
    series = pd.Series(
        [Decimal("-Infinity"), Decimal("1.5"), Decimal("2.5"), Decimal("Infinity"), Decimal("NaN")],
        dtype=object,
    )
    column = inspect(pd.DataFrame({"price": series})).get_column("price")

    assert column.logical_type == "numeric"
    assert column.statistics.missing_count == 1
    assert column.statistics.minimum == pytest.approx(1.5)
    assert column.statistics.maximum == pytest.approx(2.5)
    assert column.statistics.mean == pytest.approx(2.0)


def test_object_decimal_values_beyond_float_range_keep_existing_counts():
    tiny, huge = Decimal("1e-100000000"), Decimal("1e100000000")
    frame = pd.DataFrame({"amount": pd.Series([tiny, Decimal("1.5"), Decimal("2.5"), huge], dtype=object)})
    column = inspect(frame).get_column("amount")
    assert column.statistics.minimum == 0.0
    assert column.statistics.maximum == 2.5
    assert column.statistics.zero_count == 0
    assert column.statistics.mean == pytest.approx(4 / 3)
    assert any(w.code == "non_finite_measure_values" for w in column.warnings)


def test_mixed_decimal_and_numeric_string_stays_non_numeric():
    series = pd.Series([Decimal("1.01"), "2.02", None], dtype=object)
    column = inspect(pd.DataFrame({"price": series})).get_column("price")

    assert column.logical_type == "unknown"
    assert column.semantic.role != "measure"
    assert column.statistics.mean is None
    assert column.statistics.missing_count == 1


@pytest.mark.parametrize(
    "middle",
    [
        pytest.param(0, id="zero-int"),
        pytest.param(2, id="python-int"),
        pytest.param(-2, id="negative-int"),
        pytest.param(np.int64(2), id="numpy-int64"),
    ],
)
def test_mixed_decimal_and_integer_values_match_decimal_control(middle):
    frame = pd.DataFrame(
        {"amount": pd.Series([Decimal("1.25"), middle, Decimal("3.75"), None], dtype=object)}
    )
    original = frame.copy()
    control = pd.DataFrame(
        {
            "amount": pd.Series(
                [Decimal("1.25"), Decimal(int(middle)), Decimal("3.75"), None],
                dtype=object,
            )
        }
    )

    column = inspect(frame).get_column("amount")
    expected = inspect(control).get_column("amount")
    stats = column.statistics
    expected_stats = expected.statistics

    assert column.dtype == "object"
    assert column.logical_type == expected.logical_type == "numeric"
    assert column.semantic == expected.semantic
    assert column.semantic.role == "measure"
    assert column.recommendations == expected.recommendations
    assert stats.missing_count == expected_stats.missing_count == 1
    assert stats.distinct_count == expected_stats.distinct_count == 3
    assert stats.zero_count == expected_stats.zero_count
    assert stats.minimum == pytest.approx(expected_stats.minimum)
    assert stats.maximum == pytest.approx(expected_stats.maximum)
    assert stats.mean == pytest.approx(expected_stats.mean)
    assert stats.median == pytest.approx(expected_stats.median)
    assert stats.standard_deviation == pytest.approx(expected_stats.standard_deviation)
    assert stats.quantiles == pytest.approx(expected_stats.quantiles)
    assert any(type(sample) is type(middle) and sample == middle for sample, _ in stats.top_values)
    pd.testing.assert_frame_equal(frame, original)
    assert [type(value) for value in frame["amount"].iloc[:3]] == [Decimal, type(middle), Decimal]
    assert frame["amount"].iloc[3] is None


@pytest.mark.parametrize(
    "values",
    [
        pytest.param([Decimal("1.25"), True, None], id="decimal-bool"),
        pytest.param([Decimal("1.25"), False, None], id="decimal-false"),
        pytest.param([Decimal("1.25"), 2, True, None], id="decimal-int-bool"),
        pytest.param([Decimal("1.25"), 2, np.bool_(False), None], id="decimal-int-numpy-bool"),
        pytest.param([Decimal("1.25"), "2", None], id="decimal-string"),
        pytest.param([Decimal("1.25"), 2, "3.75", None], id="decimal-int-string"),
    ],
)
def test_mixed_decimal_with_strings_or_booleans_stays_non_numeric(values):
    frame = pd.DataFrame({"amount": pd.Series(values, dtype=object)})
    column = inspect(frame).get_column("amount")

    assert column.dtype == "object"
    assert column.logical_type == "unknown"
    assert column.semantic.role != "measure"
    assert column.statistics.mean is None
    assert column.statistics.missing_count == 1


def test_large_integer_bounds_keep_exact_precision():
    values = [2**53 + 1, 2**53 + 3]
    context = inspect(pd.DataFrame({"value": values}))
    statistics = context.to_dict(include_values=True)["columns"][0]["statistics"]
    assert statistics["minimum"] == values[0]
    assert statistics["maximum"] == values[1]


@pytest.mark.parametrize(
    "dtype,readings",
    [
        (np.float16, np.array([-65000, 65000], dtype=np.float16)),
        (np.float32, np.array([-3e38, 3e38], dtype=np.float32)),
    ],
)
def test_narrow_float_statistics_do_not_overflow(dtype, readings):
    # Squaring a deviation from a large mean overflows the narrow dtype even
    # though every input and every correct statistic is finite.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        narrow = inspect(pd.DataFrame({"revenue": readings})).get_column("revenue").statistics
        wide = (
            inspect(pd.DataFrame({"revenue": readings.astype(np.float64)}))
            .get_column("revenue")
            .statistics
        )

    assert narrow.mean == wide.mean
    assert narrow.standard_deviation == pytest.approx(wide.standard_deviation)
    assert narrow.quantiles == pytest.approx(wide.quantiles)


@pytest.mark.parametrize(
    "values,center",
    [
        pytest.param([9e307, 1e308], 9.5e307, id="positive-large"),
        pytest.param([-1e308, -9e307], -9.5e307, id="negative-large"),
        pytest.param([1.5, 2.5], 2.0, id="ordinary"),
    ],
)
def test_large_finite_float_mean_and_median_stay_finite(values, center):
    # Quantiles stay disabled so the median cannot borrow the 50th percentile.
    column = inspect(
        pd.DataFrame({"amount": values}),
        options=ProfileOptions(include_quantiles=False),
    ).get_column("amount")

    assert column.statistics.mean == pytest.approx(center)
    assert column.statistics.median == pytest.approx(center)
    assert column.statistics.quantiles == {}


def test_large_finite_float_statistics_exclude_missing_and_non_finite():
    values = [9e307, 1e308, None, float("inf"), float("nan")]
    column = inspect(
        pd.DataFrame({"amount": values}),
        options=ProfileOptions(include_quantiles=False),
    ).get_column("amount")

    assert column.statistics.mean == pytest.approx(9.5e307)
    assert column.statistics.median == pytest.approx(9.5e307)
    assert column.statistics.missing_count == 2


@pytest.mark.parametrize("dtype,base", [("Int64", -(2**63)), ("UInt64", 2**63)])
def test_nullable_integer_skew_with_large_adjacent_values(dtype, base):
    values = pd.Series([base + 1, base + 2, base + 3], dtype=dtype)
    control = pd.Series([1, 2, 3], dtype=dtype)
    column = inspect(pd.DataFrame({"amount": values})).get_column("amount")
    expected = inspect(pd.DataFrame({"amount": control})).get_column("amount")
    statistics = column.statistics

    assert int(statistics.minimum) == base + 1
    assert int(statistics.maximum) == base + 3
    assert statistics.standard_deviation == pytest.approx(expected.statistics.standard_deviation)
    assert statistics.skewness == pytest.approx(expected.statistics.skewness)
    assert statistics.skewness == pytest.approx(0.0)
    assert all(w.code != "high_skew" for w in column.warnings)


def test_nullable_integer_finite_skew_preserves_warning():
    values = pd.Series([1, 2, 3, 4, 5, 6, 7, 100], dtype="Int64")
    column = inspect(pd.DataFrame({"amount": values})).get_column("amount")

    assert column.statistics.skewness == pytest.approx(values.skew())
    assert any(w.code == "high_skew" for w in column.warnings)


@pytest.mark.parametrize(
    ("dtype", "base"),
    [
        pytest.param("Int64", 2**53, id="Int64-pos-2p53"),
        pytest.param("Int64", 2**62, id="Int64-pos-2p62"),
        pytest.param("Int64", -(2**62), id="Int64-neg-2p62"),
        pytest.param("Int64", -(2**63), id="Int64-min-int64"),
        pytest.param("UInt64", 2**63, id="UInt64-pos-2p63"),
        pytest.param("UInt64", 2**64 - 5, id="UInt64-near-max"),
    ],
)
@pytest.mark.parametrize(
    ("offsets", "expected_tail"),
    [
        pytest.param([0] * 30 + [1, 2, 3, 4], "large values", id="right-skew"),
        pytest.param([0, 1, 2, 3] + [4] * 30, "small values", id="left-skew"),
    ],
)
@pytest.mark.parametrize(
    "missing_tail",
    [
        pytest.param([], id="no-nulls"),
        pytest.param([pd.NA, pd.NA], id="with-nulls"),
    ],
)
def test_nullable_large_offset_integer_skewness_and_warning_match_control(
    dtype, base, offsets, expected_tail, missing_tail
):
    shifted = pd.Series([base + n for n in offsets] + missing_tail, dtype=dtype)
    control = pd.Series(list(offsets) + missing_tail, dtype=dtype)

    context = inspect(pd.DataFrame({"revenue": shifted}))
    expected_context = inspect(pd.DataFrame({"revenue": control}))
    column = context.get_column("revenue")
    expected = expected_context.get_column("revenue")
    stats = column.statistics
    expected_stats = expected.statistics

    assert column.semantic.role == expected.semantic.role == "measure"
    assert int(stats.minimum) == base + min(offsets)
    assert int(stats.maximum) == base + max(offsets)
    serialized_stats = context.to_dict(include_values=True)["columns"][0]["statistics"]
    assert serialized_stats["minimum"] == base + min(offsets)
    assert serialized_stats["maximum"] == base + max(offsets)
    assert stats.missing_count == expected_stats.missing_count == len(missing_tail)
    assert stats.missing_rate == pytest.approx(expected_stats.missing_rate)
    assert stats.distinct_count == expected_stats.distinct_count == 5
    assert stats.distinct_rate == pytest.approx(expected_stats.distinct_rate)
    assert stats.zero_count == 0
    assert stats.negative_count == (len(offsets) if base < 0 else 0)
    assert stats.mean is not None
    assert stats.median is not None
    assert set(stats.quantiles) == {"0.25", "0.5", "0.75"}
    assert [(int(val), count) for val, count in stats.top_values] == [
        (base + int(val), count) for val, count in expected_stats.top_values
    ]
    assert stats.top_frequencies == expected_stats.top_frequencies
    assert stats.standard_deviation == pytest.approx(expected_stats.standard_deviation)
    assert stats.skewness == pytest.approx(expected_stats.skewness)

    warning = next(w for w in column.warnings if w.code == "high_skew")
    expected_warning = next(w for w in expected.warnings if w.code == "high_skew")
    assert warning in context.warnings
    assert warning.severity == expected_warning.severity == "low"
    assert warning.message == expected_warning.message
    assert expected_tail in warning.implication
    assert warning.implication == expected_warning.implication
    assert warning.recommendation == expected_warning.recommendation
    assert warning.evidence[0].details["skewness"] == pytest.approx(
        expected_warning.evidence[0].details["skewness"]
    )
    if expected_tail == "large values":
        total_metric = next(m for m in context.metrics if m.name == "total_revenue")
        assert any("highly skewed" in caveat for caveat in total_metric.caveats)
    assert "Highly skewed measure" in context.to_markdown()
    assert f"revenue has skewness {stats.skewness:.2f}." in context.to_context()


@pytest.mark.parametrize(
    ("series", "control_series", "expected_min", "expected_max"),
    [
        pytest.param(
            pd.Series([2**62 + n for n in [0] * 30 + [1, 2, 3, 4]], dtype="int64"),
            pd.Series([0] * 30 + [1, 2, 3, 4], dtype="int64"),
            2**62,
            2**62 + 4,
            id="int64-pos",
        ),
        pytest.param(
            pd.Series([-(2**62) + n for n in [0] * 30 + [1, 2, 3, 4]], dtype="int64"),
            pd.Series([0] * 30 + [1, 2, 3, 4], dtype="int64"),
            -(2**62),
            -(2**62) + 4,
            id="int64-neg",
        ),
        pytest.param(
            pd.Series([-(2**63) + n for n in [0, 1, 2, 3] + [4] * 30], dtype="int64"),
            pd.Series([0, 1, 2, 3] + [4] * 30, dtype="int64"),
            -(2**63),
            -(2**63) + 4,
            id="int64-min-left-skew",
        ),
        pytest.param(
            pd.Series([2**63 + n for n in [0] * 30 + [1, 2, 3, 4]], dtype="uint64"),
            pd.Series([0] * 30 + [1, 2, 3, 4], dtype="uint64"),
            2**63,
            2**63 + 4,
            id="uint64-pos",
        ),
        pytest.param(
            pd.Series([(2**64 - 5) + n for n in [0] * 30 + [1, 2, 3, 4]], dtype="uint64"),
            pd.Series([0] * 30 + [1, 2, 3, 4], dtype="uint64"),
            2**64 - 5,
            2**64 - 1,
            id="uint64-near-max",
        ),
        pytest.param(
            pd.Series(
                pd.arrays.SparseArray(
                    [2**62 + n for n in [0] * 30 + [1, 2, 3, 4]],
                    fill_value=2**62,
                )
            ),
            pd.Series([0] * 30 + [1, 2, 3, 4], dtype="int64"),
            2**62,
            2**62 + 4,
            id="sparse-int64-pos",
        ),
        pytest.param(
            pd.Series([2**62 + n for n in [0] * 30 + [1, 2, 3, 4]] + [None], dtype=object),
            pd.Series([0] * 30 + [1, 2, 3, 4] + [None], dtype=object),
            2**62,
            2**62 + 4,
            id="object-int-pos",
        ),
        pytest.param(
            pd.Series([2**63 + n for n in [0] * 30 + [1, 2, 3, 4]] + [None], dtype=object),
            pd.Series([0] * 30 + [1, 2, 3, 4] + [None], dtype=object),
            2**63,
            2**63 + 4,
            id="object-uint-pos",
        ),
    ],
)
def test_ordinary_sparse_and_object_large_offset_integers_preserve_skewness(
    series, control_series, expected_min, expected_max
):
    no_quantiles = ProfileOptions(include_quantiles=False)
    column = inspect(pd.DataFrame({"revenue": series}), options=no_quantiles).get_column("revenue")
    expected = inspect(
        pd.DataFrame({"revenue": control_series}), options=no_quantiles
    ).get_column("revenue")

    assert column.semantic.role == "measure"
    assert int(column.statistics.minimum) == expected_min
    assert int(column.statistics.maximum) == expected_max
    assert dict(column.statistics.quantiles) == {}
    assert column.statistics.standard_deviation == pytest.approx(
        expected.statistics.standard_deviation
    )
    assert column.statistics.skewness == pytest.approx(expected.statistics.skewness)
    assert any(w.code == "high_skew" for w in column.warnings)


@pytest.mark.parametrize(
    ("dtype", "base", "supports_na"),
    [
        ("int64", 2**62, False),
        ("int64", -(2**62), False),
        ("uint64", 2**63, False),
        ("Int64", 2**62, True),
        ("Int64", -(2**63), True),
        ("UInt64", 2**63, True),
    ],
)
def test_large_offset_integer_constant_short_and_symmetric_controls(dtype, base, supports_na):
    na_tail = [pd.NA, pd.NA] if supports_na else []

    constant = pd.Series([base, base, base] + na_tail, dtype=dtype)
    constant_col = inspect(pd.DataFrame({"revenue": constant})).get_column("revenue")
    assert int(constant_col.statistics.minimum) == base
    assert int(constant_col.statistics.maximum) == base
    assert constant_col.statistics.standard_deviation == pytest.approx(0.0)
    assert constant_col.statistics.skewness is None
    assert all(w.code != "high_skew" for w in constant_col.warnings)

    single = pd.Series([base] + na_tail, dtype=dtype)
    single_col = inspect(pd.DataFrame({"revenue": single})).get_column("revenue")
    assert int(single_col.statistics.minimum) == base
    assert int(single_col.statistics.maximum) == base
    assert single_col.statistics.standard_deviation is None
    assert single_col.statistics.skewness is None
    assert all(w.code != "high_skew" for w in single_col.warnings)

    pair = pd.Series([base, base + 2] + na_tail, dtype=dtype)
    pair_col = inspect(pd.DataFrame({"revenue": pair})).get_column("revenue")
    assert int(pair_col.statistics.minimum) == base
    assert int(pair_col.statistics.maximum) == base + 2
    assert pair_col.statistics.standard_deviation == pytest.approx(math.sqrt(2.0))
    assert pair_col.statistics.skewness is None
    assert all(w.code != "high_skew" for w in pair_col.warnings)

    symmetric = pd.Series([base + n for n in (0, 1, 2, 3, 4)] + na_tail, dtype=dtype)
    symmetric_control = pd.Series([0, 1, 2, 3, 4] + na_tail, dtype=dtype)
    symmetric_col = inspect(pd.DataFrame({"revenue": symmetric})).get_column("revenue")
    symmetric_expected = inspect(pd.DataFrame({"revenue": symmetric_control})).get_column("revenue")
    assert int(symmetric_col.statistics.minimum) == base
    assert int(symmetric_col.statistics.maximum) == base + 4
    assert symmetric_col.statistics.standard_deviation == pytest.approx(
        symmetric_expected.statistics.standard_deviation
    )
    assert symmetric_col.statistics.skewness == pytest.approx(0.0)
    assert symmetric_col.statistics.skewness == pytest.approx(
        symmetric_expected.statistics.skewness
    )
    assert all(w.code != "high_skew" for w in symmetric_col.warnings)


def test_insufficient_finite_observations_with_infinities_and_nulls_omit_skewness():
    inf_pair = pd.Series([float("inf"), 1.0, 2.0, float("-inf")], dtype="float64")
    inf_col = inspect(pd.DataFrame({"revenue": inf_pair})).get_column("revenue")
    assert inf_col.statistics.minimum == pytest.approx(1.0)
    assert inf_col.statistics.maximum == pytest.approx(2.0)
    assert inf_col.statistics.skewness is None
    assert all(w.code != "high_skew" for w in inf_col.warnings)

    all_na = pd.Series([pd.NA, pd.NA, pd.NA], dtype="Int64")
    all_na_col = inspect(pd.DataFrame({"revenue": all_na})).get_column("revenue")
    assert all_na_col.statistics.skewness is None
    assert all(w.code != "high_skew" for w in all_na_col.warnings)


def test_finite_float_rescaling_preserves_skewness_and_warning():
    base = [10.0] * 8 + [15.0, 100.0]
    baseline = inspect(pd.DataFrame({"concentration": base})).get_column("concentration")
    assert baseline.statistics.skewness == pytest.approx(3.144579, rel=1e-5)
    assert any(w.code == "high_skew" for w in baseline.warnings)

    # Includes moderately small scales like 1e-10 where unscaled pandas .skew()
    # rounds small intermediate moments to 0.0 instead of underflowing to NaN.
    for scale in (1e-10, 1e-150, 1e150, 1e-250, 1e250):
        frame = pd.DataFrame({"concentration": [value * scale for value in base]})
        column = inspect(frame).get_column("concentration")
        assert column.statistics.skewness == pytest.approx(baseline.statistics.skewness)
        assert [w.code for w in column.warnings] == [w.code for w in baseline.warnings]

    # Large common offsets relative to spread preserve skewness and warning too.
    shifted = inspect(pd.DataFrame({"concentration": [1e9 + value for value in base]})).get_column(
        "concentration"
    )
    assert shifted.statistics.skewness == pytest.approx(baseline.statistics.skewness, rel=1e-5)
    assert [w.code for w in shifted.warnings] == [w.code for w in baseline.warnings]

    # Constant, <3 finite, and symmetric controls remain unchanged at extreme scales.
    for scale in (1e-10, 1e-150, 1e150):
        const_col = inspect(pd.DataFrame({"x": [10.0 * scale] * 4})).get_column("x")
        assert const_col.statistics.skewness is None
        assert all(w.code != "high_skew" for w in const_col.warnings)

        short_col = inspect(pd.DataFrame({"x": [10.0 * scale, 20.0 * scale, float("inf")]})).get_column("x")
        assert short_col.statistics.skewness is None
        assert all(w.code != "high_skew" for w in short_col.warnings)

        sym_col = inspect(pd.DataFrame({"x": [n * scale for n in (1.0, 2.0, 3.0, 4.0, 5.0)]})).get_column("x")
        assert sym_col.statistics.skewness == pytest.approx(0.0)
        assert all(w.code != "high_skew" for w in sym_col.warnings)


@pytest.mark.parametrize("values,mean", [([1, 2, 3, pd.NA], 2.0), ([1.5, 2.5, pd.NA], 2.0), ([1, 3.0, pd.NA], 2.0)])
def test_numeric_object_values_with_missing_data_are_profiled(values, mean):
    column = inspect(pd.DataFrame({"amount": pd.Series(values, dtype=object)})).columns[0]
    assert column.logical_type == "numeric"
    assert column.statistics.missing_count == 1
    assert column.statistics.mean == mean
    assert column.statistics.minimum == min(v for v in values if v is not pd.NA)


@pytest.mark.parametrize("values", [
    [True, False, pd.NA], [1, True, pd.NA], ["1", "2", pd.NA],
    [1, "2", pd.NA], [1.0, "x", pd.NA], [1 + 2j, pd.NA],
    [pd.NA, None], list(range(101)) + ["late text", pd.NA],
])
def test_object_controls_do_not_enter_numeric_statistics(values):
    column = inspect(pd.DataFrame({"amount": pd.Series(values, dtype=object)})).columns[0]
    assert column.logical_type != "numeric"
    assert column.statistics.mean is None


def test_numeric_and_temporal_profile(sales_frame):
    context = inspect(sales_frame)
    revenue = next(c for c in context.columns if c.name == "revenue")
    dates = next(c for c in context.columns if c.name == "order_date")
    assert revenue.statistics.minimum == -2
    assert revenue.statistics.negative_count == 1
    assert revenue.statistics.zero_count == 1
    assert dates.logical_type == "temporal"
    assert dates.statistics.minimum.year == 2024


def test_missing_duplicates_and_empty():
    frame = pd.DataFrame({"x": [1, 1, None], "label": ["a", "a", "b"]})
    context = inspect(frame)
    assert context.profile.duplicate_row_count == 1
    assert context.columns[0].statistics.missing_count == 1
    empty = inspect(pd.DataFrame({"x": pd.Series(dtype="float64")}))
    assert empty.profile.row_count == 0
    assert empty.columns[0].statistics.distinct_count == 0


def test_all_null_and_mixed_columns():
    context = inspect(pd.DataFrame({"empty": [None, None], "mixed": ["a", 1]}))
    assert context.columns[0].logical_type == "unknown"
    assert context.columns[0].statistics.missing_rate == 1
    assert context.columns[1].logical_type == "unknown"


def _temporal_warnings(values):
    context = inspect(pd.DataFrame({"event_time": pd.to_datetime(values)}))
    column = next(c for c in context.columns if c.name == "event_time")
    return context, column, [w for w in column.warnings if w.code == "potential_temporal_gap"]


def test_regular_daily_series_with_gap_has_cadence_and_interval_evidence():
    context, _, warnings = _temporal_warnings(["2026-01-01", "2026-01-02", "2026-01-04", "2026-01-05"])
    assert len(warnings) == 1
    evidence = warnings[0].evidence[0]
    assert evidence.details["cadence"] == "1 day"
    assert evidence.details["expected_timestamps"] == ("2026-01-03T00:00:00",)
    assert evidence.details["observed_before"] == "2026-01-02T00:00:00"
    assert evidence.details["observed_after"] == "2026-01-04T00:00:00"
    assert warnings[0] in context.warnings


def test_multiple_missing_intervals_are_reported():
    _, _, warnings = _temporal_warnings(["2026-01-01", "2026-01-02", "2026-01-06", "2026-01-07"])
    assert warnings[0].evidence[0].details["missing_intervals"] == 3


def test_weekly_cadence_is_supported():
    _, _, warnings = _temporal_warnings(["2026-01-05", "2026-01-12", "2026-01-26", "2026-02-02"])
    assert warnings[0].evidence[0].details["cadence"] == "7 days"


def test_temporal_gap_warning_preserves_nanosecond_cadence():
    _, _, warnings = _temporal_warnings(pd.to_datetime([0, 5, 10, 20, 25], unit="ns"))
    (warning,) = warnings
    (evidence,) = warning.evidence
    cadence = "0 days 00:00:00.000000005"

    assert evidence.details["cadence"] == cadence
    assert f"{cadence} cadence" in warning.message
    assert evidence.details["missing_intervals"] == 1
    assert evidence.details["expected_timestamps"] == ("1970-01-01T00:00:00.000000015",)


def test_irregular_series_does_not_generate_gap_warning():
    _, _, warnings = _temporal_warnings(["2026-01-01", "2026-01-03", "2026-01-08", "2026-01-09", "2026-01-17", "2026-01-25"])
    assert warnings == []


@pytest.mark.parametrize(
    ("cadence", "last_delta", "expected_missing"),
    [(1, 2**53 + 1, [2**53]), (2, 2**54 + 1, [])],
    ids=["exact-multiple", "non-multiple"],
)
def test_temporal_gap_warning_uses_exact_interval_arithmetic(cadence, last_delta, expected_missing):
    offsets = [0, cadence, 2 * cadence, 3 * cadence, 3 * cadence + last_delta]
    context, _, _ = _temporal_warnings(pd.to_datetime(offsets, unit="ns"))
    missing = [
        warning.evidence[0].details["missing_intervals"]
        for warning in context.warnings
        if warning.code == "potential_temporal_gap"
    ]
    assert missing == expected_missing


def test_duplicates_do_not_distort_cadence_and_gap():
    _, column, warnings = _temporal_warnings(["2026-01-01", "2026-01-01", "2026-01-02", "2026-01-03", "2026-01-05", "2026-01-05"])
    assert len(warnings) == 1
    assert warnings[0].evidence[0].details["expected_timestamps"] == ("2026-01-04T00:00:00",)
    assert column.statistics.minimum == pd.Timestamp("2026-01-01")
    assert column.statistics.maximum == pd.Timestamp("2026-01-05")


def test_short_and_ambiguous_series_do_not_generate_gap_warning():
    _, _, short = _temporal_warnings(["2026-01-01", "2026-01-03", "2026-01-05"])
    _, _, ambiguous = _temporal_warnings(["2026-01-01", "2026-01-02", "2026-01-03", "2026-01-05", "2026-01-07"])
    assert short == []
    assert ambiguous == []


def test_overflowing_timestamp_interval_skips_gap_detection_and_preserves_bounds():
    stamps = np.array(
        ["1680-01-01", "1680-01-02", "2250-01-01", "2250-01-02"],
        dtype="datetime64[ns]",
    )
    context = inspect(pd.DataFrame({"stamp": stamps}))
    column = context.columns[0]

    assert context.profile.row_count == 4
    assert column.logical_type == "temporal"
    assert column.statistics.minimum == pd.Timestamp("1680-01-01")
    assert column.statistics.maximum == pd.Timestamp("2250-01-02")
    assert not any(w.code == "potential_temporal_gap" for w in column.warnings)
    assert not any(w.code == "potential_temporal_gap" for w in context.warnings)


def test_timezone_aware_and_nullable_dtypes_profile():
    frame = pd.DataFrame({
        "at": pd.date_range("2026-01-01", periods=4, freq="D", tz="UTC"),
        "count": pd.Series([1, None, 3, 4], dtype="Int64"),
        "active": pd.Series([True, None, False, True], dtype="boolean"),
        "category": pd.Series(["a", "b", "a", "c"], dtype="category"),
    })
    context = inspect(frame)
    columns = {column.name: column for column in context.columns}
    assert columns["at"].logical_type == "temporal"
    assert columns["at"].statistics.minimum.tz is not None
    assert columns["count"].statistics.missing_count == 1
    assert columns["active"].logical_type == "boolean"
    assert columns["category"].logical_type == "categorical"


def test_high_cardinality_categorical_column_has_warning():
    frame = pd.DataFrame({"group": pd.Series([f"g{i}" for i in range(110)], dtype="category")})
    context = inspect(frame)
    group = context.columns[0]
    assert group.logical_type == "categorical"
    assert any(w.code == "high_cardinality_category" for w in group.warnings)


@pytest.mark.parametrize("top_k", [0, 4])
def test_unhashable_object_distinct_count_matches_cardinality(top_k):
    values = pd.Series([[1], "[1]", [2], "[2]"], dtype=object)
    context = inspect(pd.DataFrame({"metadata": values}), options=ProfileOptions(top_k=top_k))
    column = context.get_column("metadata")

    assert column.statistics.distinct_count == column.cardinality.unique_count == 4
    if top_k:
        samples = column.statistics.top_values
        assert len(samples) == 4
        assert all(frequency == 1 for _, frequency in samples)
        assert all(any(type(sample) is type(value) and sample == value for sample, _ in samples)
                   for value in values)
    else:
        assert column.statistics.top_values == ()


def test_unhashable_object_counts_fall_back_when_pandas_value_counts_fails(monkeypatch):
    value_counts = pd.Series.value_counts

    def reject_lists(series, *args, **kwargs):
        if any(isinstance(value, list) for value in series):
            raise TypeError("cannot count list values")
        return value_counts(series, *args, **kwargs)

    monkeypatch.setattr(pd.Series, "value_counts", reject_lists)
    values = pd.Series([[1], "[1]", [2], "[2]"], dtype=object)
    column = inspect(pd.DataFrame({"metadata": values})).get_column("metadata")

    assert column.statistics.distinct_count == column.cardinality.unique_count == 2
    assert column.statistics.top_values == ()


def test_unused_categories_are_excluded_from_top_values():
    frame = pd.DataFrame({"category": pd.Series(["a"], dtype=pd.CategoricalDtype(categories=["a", "b", "c"]))})
    column = next(c for c in inspect(frame).columns if c.name == "category")
    assert column.statistics.top_values == (("a", 1),)
    assert column.statistics.top_frequencies == (1,)


@pytest.mark.parametrize("values", [
    ["beta", "alpha", "beta", "alpha"],
    ["alpha", "beta", "alpha", "beta"],
])
def test_top_value_ties_are_independent_of_row_order(values):
    column = inspect(pd.DataFrame({"category": values}), options=ProfileOptions(top_k=1)).columns[0]
    assert column.statistics.top_values == (("alpha", 2),)
    assert column.statistics.top_frequencies == (2,)


def test_top_k_tied_categories_keep_limit_and_counts():
    frame = pd.DataFrame({
        "category": pd.Series(["beta", "alpha", "beta", "alpha"], dtype="category"),
    })
    column = inspect(frame, options=ProfileOptions(top_k=2)).columns[0]
    assert column.statistics.top_values == (("alpha", 2), ("beta", 2))
    assert column.statistics.top_frequencies == (2, 2)


@pytest.mark.parametrize("error", [RuntimeError, ValueError])
@pytest.mark.parametrize("extra_values", [0, 40])
def test_unrepresentable_values_do_not_break_top_k(error, extra_values):
    class Opaque:
        def __repr__(self):
            raise error("representation unavailable")

    opaque = Opaque()
    values = ["common", "common", opaque, *range(extra_values), None]
    column = inspect(pd.DataFrame({"category": values}), options=ProfileOptions(top_k=1)).columns[0]
    assert column.statistics.top_values == (("common", 2),)
    assert column.statistics.top_frequencies == (2,)

    selected = inspect(pd.DataFrame({"category": [opaque, opaque, "common"]})).columns[0]
    value, count = selected.statistics.top_values[0]
    assert value is opaque
    assert count == 2


def test_opaque_representation_collisions_use_count_order_after_supported_values():
    class Opaque:
        def __repr__(self):
            return "same representation"

    a, b = Opaque(), Opaque()
    for first, second in ((a, b), (b, a)):
        frame = pd.DataFrame({"category": pd.Categorical(
            [a, b, a, b, "text", "text"], categories=[first, second, "text"],
        )})
        stats = inspect(frame, options=ProfileOptions(top_k=2)).columns[0].statistics
        assert stats.top_values[0] == ("text", 2)
        assert stats.top_values[1][0] is first
        assert stats.top_frequencies == (2, 2)


def test_supported_mixed_values_have_stable_ties():
    left, right = frozenset({"a", "x"}), frozenset({"b", "x"})
    values = [right, "1", 1, left, right, "1", 1, left, None]
    expected = ((left, 2), (right, 2), (1, 2), ("1", 2))
    for ordering in (values, values[::-1]):
        stats = inspect(pd.DataFrame({"mixed": pd.Series(ordering, dtype=object)})).columns[0].statistics
        assert stats.top_values == expected
        assert stats.missing_count == 1


@pytest.mark.parametrize(("dtype", "values"), [
    ("Int64", [1, 0]), ("UInt64", [1, 0]), ("Float64", [1.0, 0.0]), ("boolean", [True, False]),
])
def test_nullable_scalar_ties_have_stable_order(dtype, values):
    for ordering in (values, values[::-1]):
        frame = pd.DataFrame({"value": pd.Series(ordering * 2 + [None], dtype=dtype)})
        stats = inspect(frame, options=ProfileOptions(top_k=1)).columns[0].statistics
        assert stats.top_values == ((values[1], 2),)


def test_interval_category_ties_have_stable_order():
    left, right = pd.Interval(0, 1), pd.Interval(1, 2)
    for categories in ([right, left], [left, right]):
        frame = pd.DataFrame({"band": pd.Categorical(categories * 2, categories=categories)})
        stats = inspect(frame, options=ProfileOptions(top_k=1)).columns[0].statistics
        assert stats.top_values == ((left, 2),)


@pytest.mark.parametrize("leaders", [[], ["winner"] * 3])
def test_bounded_top_k_handles_clear_leaders_and_large_categorical_ties(leaders):
    labels = [f"label_{i:03d}" for i in range(500)]
    values = labels[::-1] + leaders + [None]
    categories = ["unused", "winner", *labels]
    expected = (("winner", 3),) if leaders else ()
    expected += tuple((label, 1) for label in labels[:4 - len(expected)])
    for rows, order in ((values, categories), (values[::-1], categories[::-1])):
        frame = pd.DataFrame({"category": pd.Categorical(rows, categories=order)})
        stats = inspect(frame, options=ProfileOptions(top_k=4)).columns[0].statistics
        assert stats.top_values == expected
        assert stats.top_frequencies == tuple(count for _, count in expected)


def test_top_k_ignores_many_unused_categories_at_zero_frequency_cutoff():
    frame = pd.DataFrame({"category": pd.Categorical(
        ["second", None, "first"], categories=[*(str(i) for i in range(80)), "second", "first"],
    )})
    stats = inspect(frame).columns[0].statistics
    assert stats.top_values == (("first", 1), ("second", 1))
    assert stats.top_frequencies == (1, 1)


def test_temporal_gap_warning_is_serialized():
    context, _, warnings = _temporal_warnings(["2026-01-01", "2026-01-02", "2026-01-04", "2026-01-05"])
    assert warnings[0] in context.warnings
    serialized = context.to_dict()
    assert any(warning["code"] == "potential_temporal_gap" for warning in serialized["warnings"])


def test_many_temporal_gaps_are_bounded_and_omissions_reported():
    dates = pd.date_range("2026-01-01", periods=400, freq="D")
    frame = pd.DataFrame({"event_time": dates[[i for i in range(400) if i % 4 != 3]]})
    context = inspect(frame, options=ProfileOptions(max_gap_warnings=3))
    warnings = [w for w in context.columns[0].warnings if w.code == "potential_temporal_gap"]
    assert len(warnings) == 3
    assert warnings[-1].evidence[0].details["gaps_omitted"] == 96
    assert "96 additional gap(s) omitted" in warnings[-1].message
    assert len([w for w in context.warnings if w.code == "potential_temporal_gap"]) == 3


def test_small_number_of_temporal_gaps_keeps_detailed_output():
    dates = pd.date_range("2026-01-01", periods=12, freq="D")
    frame = pd.DataFrame({"event_time": dates[[i for i in range(12) if i not in (3, 7)]]})
    warnings = [w for w in inspect(frame).columns[0].warnings if w.code == "potential_temporal_gap"]
    assert len(warnings) == 2
    assert all("gaps_omitted" not in w.evidence[0].details for w in warnings)
    assert all(len(w.evidence[0].details["expected_timestamps"]) == 1 for w in warnings)


@pytest.mark.parametrize("numpy_limit", [
    np.int64(np.iinfo("int64").max),
    np.uint64(np.iinfo("uint64").max),
    np.int8(64),
])
def test_numpy_integer_top_k_and_relationship_limits_match_python_int_without_overflow(numpy_limit):
    frame = pd.DataFrame({
        "customer_id": ["c1", "c1", "c2", "c2"],
        "order_id": ["o1", "o2", "o3", "o4"],
        "revenue": [1.25, 2.75, 3.25, 4.5],
    })

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        expected = inspect(
            frame,
            options=ProfileOptions(top_k=int(numpy_limit), max_relationships=int(numpy_limit)),
        )
        actual = inspect(
            frame,
            options=ProfileOptions(top_k=numpy_limit, max_relationships=numpy_limit),
        )

    assert len(actual.get_column("revenue").statistics.top_values) == 4
    assert actual.get_column("revenue").statistics == expected.get_column("revenue").statistics
    assert actual.relationships == expected.relationships
    assert actual.to_dict(include_values=True) == expected.to_dict(include_values=True)


@pytest.mark.parametrize("numpy_limit", [
    np.int64(np.iinfo("int64").max),
    np.uint64(np.iinfo("uint64").max),
    np.int8(127),
])
def test_large_numpy_max_gap_examples_retains_same_examples_as_python_int(numpy_limit):
    frame = pd.DataFrame({
        "event_time": pd.to_datetime([
            "2026-01-01",
            "2026-01-02",
            "2026-01-03",
            "2026-01-08",
            "2026-01-09",
        ]),
    })

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        expected = inspect(frame, options=ProfileOptions(max_gap_examples=int(numpy_limit)))
        actual = inspect(frame, options=ProfileOptions(max_gap_examples=numpy_limit))

    actual_details = actual.get_column("event_time").warnings[0].evidence[0].details
    expected_details = expected.get_column("event_time").warnings[0].evidence[0].details
    assert len(actual_details["expected_timestamps"]) == 4
    assert actual_details["examples_omitted"] == 0
    assert actual_details == expected_details
    assert actual.to_dict(include_values=True) == expected.to_dict(include_values=True)


def _column(values, name="value"):
    return inspect(pd.DataFrame({name: values})).columns[0]


def test_high_cardinality_text_columns_warn():
    notes = _column([f"note {i} about the order" for i in range(300)], "notes")
    tags = _column([f"tag{i % 150}" for i in range(300)], "tags")
    for column, distinct in ((notes, 300), (tags, 150)):
        assert column.logical_type == "text"
        warning = next(w for w in column.warnings if w.code == "high_cardinality_text")
        assert warning.evidence[0].details["distinct_count"] == distinct
        assert warning.evidence[0].details["non_missing_count"] == 300
        assert warning.evidence[0].details["uniqueness_ratio"] == distinct / 300


def test_high_cardinality_text_ignores_missing_values_in_evidence():
    column = _column([f"comment {i}" for i in range(120)] + [None] * 30, "comment")
    warning = next(w for w in column.warnings if w.code == "high_cardinality_text")
    assert warning.evidence[0].details["non_missing_count"] == 120
    assert warning.evidence[0].details["uniqueness_ratio"] == 1.0


def test_low_cardinality_text_and_identifiers_do_not_warn():
    city = _column([f"city{i % 5}" for i in range(300)], "city")
    assert city.semantic.role == "dimension"
    assert not any(w.code == "high_cardinality_text" for w in city.warnings)
    at_threshold = _column([f"v{i}" for i in range(100)] * 2)
    assert not any(w.code == "high_cardinality_text" for w in at_threshold.warnings)
    order_id = _column([f"ORD-{i:05d}" for i in range(300)], "order_id")
    assert order_id.semantic.role == "identifier"
    assert not any(w.code == "high_cardinality_text" for w in order_id.warnings)


def test_categorical_high_cardinality_warning_is_unchanged():
    group = _column(pd.Series([f"g{i}" for i in range(110)], dtype="category"), "group")
    codes = [w.code for w in group.warnings]
    assert "high_cardinality_category" in codes
    assert "high_cardinality_text" not in codes


def test_sparse_timedelta_profiles_like_dense_with_missing_values():
    elapsed = pd.to_timedelta([1, None, 2, 1], unit="D")
    sparse = pd.arrays.SparseArray(elapsed)
    dense_column = inspect(pd.DataFrame({"elapsed": elapsed})).columns[0]
    sparse_column = inspect(pd.DataFrame({"elapsed": sparse})).columns[0]

    assert sparse_column.dtype == str(sparse.dtype)
    assert sparse_column.logical_type == dense_column.logical_type == "duration"
    assert sparse_column.semantic.role == dense_column.semantic.role == "unknown"
    assert sparse_column.statistics.mean is None
    assert sparse_column.statistics.missing_count == 1
    assert sparse_column.statistics.top_values == dense_column.statistics.top_values


def test_sparse_float_column_profiles_and_preserves_dtype():
    amount = pd.arrays.SparseArray([0.0, 1.0, 2.0, 3.0])
    sparse_column = inspect(pd.DataFrame({"amount": amount})).columns[0]
    dense_column = inspect(pd.DataFrame({"amount": [0.0, 1.0, 2.0, 3.0]})).columns[0]

    assert sparse_column.dtype == str(amount.dtype)
    assert sparse_column.logical_type == "numeric"
    assert sparse_column.statistics.mean == 1.5
    assert sparse_column.statistics.median == 1.5
    assert sparse_column.statistics == dense_column.statistics
    assert sparse_column.semantic == dense_column.semantic


@pytest.mark.parametrize("values", [
    pd.arrays.SparseArray([0.0, 1.0, 2.0, 3.0], fill_value=0.0),
    pd.arrays.SparseArray([0.0, None, 2.0, 3.0]),
    pd.arrays.SparseArray([0.0, float("nan"), 2.0, 3.0], fill_value=0.0),
    pd.arrays.SparseArray([0, 1, 2, 3]),
    pd.arrays.SparseArray([1, -2, 1, 4, 1], fill_value=1),
    pd.arrays.SparseArray([0.0, float("inf"), 2.0, 3.0], fill_value=0.0),
    pd.Series([0.0, 1.0, 2.0, 3.0], dtype="float64"),
    pd.Series([0, 1, 2, 3], dtype="int64"),
])
def test_sparse_and_dense_numeric_columns_match_dense_statistics(values):
    series = pd.Series(values)
    dense_series = series.sparse.to_dense() if isinstance(series.dtype, pd.SparseDtype) else series
    actual = inspect(pd.DataFrame({"amount": series})).columns[0]
    expected = inspect(pd.DataFrame({"amount": dense_series})).columns[0]

    assert actual.dtype == str(series.dtype)
    assert actual.logical_type == "numeric"
    assert actual.statistics == expected.statistics
    assert actual.semantic == expected.semantic

@pytest.mark.parametrize("top_k", [0, 4])
def test_unhashable_object_frequency_scan_is_shared(monkeypatch, top_k):
    value_counts = pd.Series.value_counts
    scans = 0

    def count_list_scans(series, *args, **kwargs):
        nonlocal scans
        if any(isinstance(value, list) for value in series):
            scans += 1
        return value_counts(series, *args, **kwargs)

    monkeypatch.setattr(pd.Series, "value_counts", count_list_scans)
    values = pd.Series([[1], "[1]", [2], "[2]"], dtype=object)
    column = inspect(
        pd.DataFrame({"metadata": values}), options=ProfileOptions(top_k=top_k),
    ).get_column("metadata")

    assert column.statistics.distinct_count == column.cardinality.unique_count == 4
    assert len(column.statistics.top_values) == top_k
    assert scans == 1


@pytest.mark.parametrize("scale", [1e200, 1e-200, 1e-160, 2.0])
def test_float_sample_standard_deviation_preserves_wide_exponent_range(scale):
    frame = pd.DataFrame({"reading": [0.0, scale, 2 * scale]})
    options = ProfileOptions(include_quantiles=False)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        column = inspect(frame, options=options).get_column("reading")

    assert column.statistics.standard_deviation == pytest.approx(scale, rel=1e-12, abs=0)
    assert "constant_numeric_values" not in {e.code for e in column.semantic.evidence}


@pytest.mark.parametrize(("values", "expected"), [([1e200, 1e200], 0.0), ([1e-200], None)])
def test_extreme_float_deviation_retains_constant_and_single_observation_behavior(values, expected):
    options = ProfileOptions(include_quantiles=False)
    col = inspect(pd.DataFrame({"reading": values}), options=options).get_column("reading")
    assert col.statistics.standard_deviation == expected


@pytest.mark.parametrize(
    "values",
    [["east", "east", "west", None], [True, False, True, None]],
    ids=["strings", "booleans"],
)
def test_sparse_object_column_profiles_like_dense_with_missing_values(values):
    dense = pd.Series(values, dtype=object)
    sparse = pd.arrays.SparseArray(values, dtype=pd.SparseDtype(object))
    dense_column = inspect(pd.DataFrame({"region": dense})).columns[0]
    sparse_column = inspect(pd.DataFrame({"region": sparse})).columns[0]

    assert sparse_column.dtype == str(sparse.dtype)
    assert sparse_column.logical_type == dense_column.logical_type != "unknown"
    assert sparse_column.semantic.role == dense_column.semantic.role
    assert sparse_column.statistics.missing_count == dense_column.statistics.missing_count == 1
    assert [r.operation for r in sparse_column.recommendations] == [
        r.operation for r in dense_column.recommendations
    ]


def test_object_decimal_bounds_keep_numeric_export_contract():
    frame = pd.DataFrame({"amount": [Decimal("0.10"), Decimal("0.20"), Decimal("0.30")]})
    context = inspect(frame)
    stats = context.get_column("amount").statistics
    assert type(stats.minimum) is float and type(stats.maximum) is float
    for exported in (
        context.to_dict(include_values=True)["columns"][0]["statistics"],
        json.loads(context.to_json(include_values=True))["columns"][0]["statistics"],
    ):
        assert (exported["minimum"], exported["maximum"]) == (0.1, 0.3)


def test_object_decimal_aggregates_round_subnormal_results_exactly():
    frame = pd.DataFrame({"x": [Decimal("2e-324"), Decimal("4e-324")]})
    stats = inspect(frame, options=ProfileOptions(include_quantiles=True)).get_column("x").statistics
    # The exact mean and median, 3e-324, round to the smallest subnormal.
    assert stats.mean == stats.median == 5e-324


def test_long_decimal_coefficient_does_not_scale_every_row():
    long_value = Decimal("1." + "0" * 20_000 + "1")
    frame = pd.DataFrame({"amount": [Decimal("12.34")] * 20_000 + [long_value]})
    tracemalloc.start()
    try:
        column = inspect(frame).get_column("amount")
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    # Scaling every row to the long value's denominator peaked near 170 MB.
    assert peak < 50_000_000
    assert column.statistics.minimum == 1.0
    assert column.statistics.median == 12.34
    assert column.semantic.role == "measure"


def _exact_sample_skewness(values):
    exact = [Fraction(value) for value in values]
    n = len(exact)
    mean = sum(exact) / n
    m2 = sum((value - mean) ** 2 for value in exact) / n
    m3 = sum((value - mean) ** 3 for value in exact) / n
    # Keep the scale-free ratio exact: tiny moments underflow float64 on their own.
    return math.copysign(math.sqrt(m3 ** 2 / m2 ** 3), m3) * math.sqrt(n * (n - 1)) / (n - 2)


@pytest.mark.parametrize("values", [
    pytest.param([Decimal(f"{k}e-401") for k in (3, 4, 6, 9, 12, 20, 40, 70, 90, 100)], id="straddles-floor"),
    pytest.param([Decimal(f"{k}e-500") for k in (1, 2, 3, 4, 10, 30)], id="below-floor"),
    pytest.param([Decimal("1." + "0" * 449 + str(k)) for k in (1, 2, 3, 4, 9)], id="offset-steps-below-floor"),
])
def test_decimal_skewness_is_withheld_when_rounding_hides_the_shape(values):
    # Digits below 1e-400 are rounded away to bound work. Skewness is scale-free,
    # so report none rather than the shape of the rounding grid.
    stats = inspect(pd.DataFrame({"x": pd.Series(values, dtype=object)})).get_column("x").statistics
    assert stats.skewness is None
    assert stats.distinct_count == len(values)


@pytest.mark.parametrize("values", [
    pytest.param([Decimal("1." + "0" * 389 + str(k)) for k in (1, 2, 3, 4, 9)], id="offset-steps-above-floor"),
    pytest.param([Decimal("1e-500"), Decimal(1), Decimal(2), Decimal(10)], id="tiny-value-in-wide-spread"),
])
def test_decimal_skewness_survives_when_rounding_is_below_the_spread(values):
    stats = inspect(pd.DataFrame({"x": pd.Series(values, dtype=object)})).get_column("x").statistics
    assert stats.skewness == pytest.approx(_exact_sample_skewness(values), rel=1e-12)


def test_object_integers_beyond_numpy_range_keep_exact_bounds_and_spread():
    n = 2**64
    frame = pd.DataFrame({"revenue": pd.Series([n, n + 1, n + 2], dtype=object)})

    stats = inspect(frame).get_column("revenue").statistics

    assert stats.distinct_count == 3
    assert (stats.minimum, stats.maximum) == (n, n + 2)
    assert stats.standard_deviation == 1.0
    assert stats.skewness == 0.0
    assert isinstance(stats.mean, float) and stats.mean == float(n + 1)
    assert isinstance(stats.median, float) and stats.median == float(n + 1)
    assert dict(stats.quantiles) == {"0.25": float(n), "0.5": float(n + 1), "0.75": float(n + 2)}
    assert (stats.zero_count, stats.negative_count) == (0, 0)


@pytest.mark.parametrize(
    "base",
    [
        pytest.param(2**64, id="above-uint64"),
        pytest.param(2**80, id="far-above-uint64"),
        pytest.param(-(2**63) - 40, id="below-int64"),
        pytest.param(-(2**70), id="far-below-int64"),
    ],
)
@pytest.mark.parametrize(
    "offsets",
    [
        pytest.param([0] * 30 + [1, 2, 3, 4], id="right-skew"),
        pytest.param([0, 1, 2, 3] + [4] * 30, id="left-skew"),
    ],
)
@pytest.mark.parametrize("missing_tail", [[], [None, None]], ids=["no-nulls", "with-nulls"])
def test_object_integers_beyond_numpy_range_match_small_offset_control(base, offsets, missing_tail):
    shifted = pd.Series([base + n for n in offsets] + missing_tail, dtype=object)
    control = pd.Series(list(offsets) + missing_tail, dtype=object)

    column = inspect(pd.DataFrame({"revenue": shifted})).get_column("revenue")
    expected = inspect(pd.DataFrame({"revenue": control})).get_column("revenue")
    stats, expected_stats = column.statistics, expected.statistics

    assert column.semantic.role == expected.semantic.role == "measure"
    assert (stats.minimum, stats.maximum) == (base + min(offsets), base + max(offsets))
    assert stats.missing_count == expected_stats.missing_count == len(missing_tail)
    assert stats.distinct_count == expected_stats.distinct_count
    assert stats.standard_deviation == pytest.approx(expected_stats.standard_deviation)
    assert stats.skewness == pytest.approx(expected_stats.skewness)
    assert stats.median == float(base + int(expected_stats.median))
    assert stats.negative_count == (len(offsets) if base < 0 else 0)
    assert {w.code for w in column.warnings} >= {w.code for w in expected.warnings}


def test_object_integers_mixing_negative_and_above_int64_stay_exact():
    values = [-(2**63) - 1, -3, 0, np.int64(5), np.uint64(2**63), 2**64 + 7, None]
    frame = pd.DataFrame({"balance": pd.Series(values, dtype=object)})

    stats = inspect(frame).get_column("balance").statistics
    observed = [int(value) for value in values if value is not None]

    assert type(stats.minimum) is int and type(stats.maximum) is int
    assert (stats.minimum, stats.maximum) == (-(2**63) - 1, 2**64 + 7)
    assert (stats.missing_count, stats.zero_count, stats.negative_count) == (1, 1, 2)
    assert stats.mean == float(Fraction(sum(observed), len(observed)))
    assert stats.median == 2.5
    assert stats.quantiles["0.25"] == -2.25
    assert stats.quantiles["0.75"] == float(Fraction(3 * 2**63 + 5, 4))
    assert stats.standard_deviation == pytest.approx(
        pd.Series([float(value) for value in observed]).std()
    )


def test_object_integers_beyond_float64_range_withhold_only_unrepresentable_results():
    huge = 10**400
    frame = pd.DataFrame({"revenue": pd.Series([1, 2, 3, huge], dtype=object)})

    context = inspect(frame)
    stats = context.get_column("revenue").statistics

    assert (stats.minimum, stats.maximum) == (1, huge)
    # The default top-value path counts these values too; older pandas raised
    # OverflowError while inferring the index of value_counts().
    assert dict(stats.top_values) == {1: 1, 2: 1, 3: 1, huge: 1}
    assert stats.mean is None
    assert stats.standard_deviation is None
    assert stats.median == 2.5
    assert dict(stats.quantiles) == {"0.25": 1.75, "0.5": 2.5, "0.75": None}
    json.loads(context.to_json())
    assert context.to_markdown() and context.to_context()


@pytest.mark.parametrize(
    ("series", "bound_type"),
    [
        pytest.param(pd.Series([2**62, 2**62 + 1, 2**62 + 2], dtype="int64"), np.integer, id="int64"),
        pytest.param(pd.Series([2**63, 2**63 + 1, 2**63 + 2], dtype="uint64"), np.integer, id="uint64"),
        pytest.param(pd.Series([2**62, 2**62 + 1, 2**62 + 2, pd.NA], dtype="Int64"), np.integer, id="Int64"),
        pytest.param(pd.Series([2**63, 2**63 + 1, 2**63 + 2, pd.NA], dtype="UInt64"), np.integer, id="UInt64"),
        pytest.param(pd.Series([2**62, 2**62 + 1, 2**62 + 2, None], dtype=object), np.integer, id="object-int64"),
        pytest.param(pd.Series([2**63, 2**63 + 1, 2**63 + 2, None], dtype=object), np.integer, id="object-uint64"),
        pytest.param(pd.Series([2**64, 2**64 + 1.5, 2**64 + 4], dtype=object), float, id="object-int-and-float"),
        pytest.param(pd.Series([2.0**64, 2.0**64, 2.0**65], dtype="float64"), float, id="float64"),
    ],
)
def test_fixed_width_and_non_integral_columns_keep_their_numeric_path(series, bound_type):
    stats = inspect(pd.DataFrame({"revenue": series})).get_column("revenue").statistics

    assert isinstance(stats.minimum, bound_type) and isinstance(stats.maximum, bound_type)
    assert type(stats.minimum) is not int
    if bound_type is np.integer:
        assert int(stats.maximum) - int(stats.minimum) == 2
        assert stats.standard_deviation == 1.0


@pytest.mark.parametrize("arrow_type", ["int64", "uint64"])
def test_arrow_integers_keep_their_numeric_path(arrow_type):
    pa = pytest.importorskip("pyarrow")
    base = 2**62 if arrow_type == "int64" else 2**63
    series = pd.Series([base, base + 1, base + 2, None], dtype=pd.ArrowDtype(getattr(pa, arrow_type)()))

    stats = inspect(pd.DataFrame({"revenue": series})).get_column("revenue").statistics

    assert (int(stats.minimum), int(stats.maximum)) == (base, base + 2)
    assert stats.standard_deviation == 1.0



def test_object_integers_beyond_numpy_range_keep_top_value_ranking():
    n = 2**64
    values = [n + 2, n, n, n + 1, n + 1, n + 1, None]
    frame = pd.DataFrame({"revenue": pd.Series(values, dtype=object)})

    stats = inspect(frame).get_column("revenue").statistics

    assert stats.top_values == ((n + 1, 3), (n, 2), (n + 2, 1))
    assert stats.top_frequencies == (3, 2, 1)
    assert all(type(value) is int for value, _ in stats.top_values)


def test_sparse_object_integers_beyond_numpy_range_keep_exact_bounds_and_spread():
    n = 2**64
    dense = pd.Series([n, n + 1, n + 2, None], dtype=object)
    sparse = pd.Series(pd.arrays.SparseArray(dense))
    assert isinstance(sparse.dtype, pd.SparseDtype)

    stats = inspect(pd.DataFrame({"revenue": sparse})).get_column("revenue").statistics
    expected = inspect(pd.DataFrame({"revenue": dense})).get_column("revenue").statistics

    assert (stats.minimum, stats.maximum) == (n, n + 2)
    assert stats.standard_deviation == 1.0
    assert stats.missing_count == 1
    assert (stats.mean, stats.median, dict(stats.quantiles)) == (
        expected.mean,
        expected.median,
        dict(expected.quantiles),
    )


def test_mixed_object_numeric_overflowing_negative_integer_preserves_counts_warnings_and_metric_caveats():
    huge_negative = -(10**400)
    frame = pd.DataFrame({"amount": pd.Series([1.5, 2.5, huge_negative], dtype=object)})

    context = inspect(frame)
    column = context.get_column("amount")
    stats = column.statistics

    assert column.logical_type == "numeric"
    assert column.semantic.role == "measure"
    assert stats.missing_count == 0
    assert stats.distinct_count == 3
    assert stats.minimum == pytest.approx(1.5)
    assert stats.maximum == pytest.approx(2.5)
    assert stats.mean == pytest.approx(2.0)
    assert stats.median == pytest.approx(2.0)
    assert stats.zero_count == 0
    assert stats.negative_count == 1
    assert dict(stats.top_values) == {1.5: 1, 2.5: 1, huge_negative: 1}
    assert frame["amount"].iloc[2] == huge_negative

    non_finite_warning = next(w for w in column.warnings if w.code == "non_finite_measure_values")
    assert non_finite_warning in context.warnings
    assert non_finite_warning.evidence[0].details["non_finite_count"] == 1

    negative_warning = next(w for w in column.warnings if w.code == "negative_measure_values")
    assert negative_warning in context.warnings
    assert negative_warning.evidence[0].details["negative_count"] == 1
    assert any(e.code == "negative_numeric_values" for e in column.semantic.evidence)

    total = next(m for m in context.metrics if m.name == "total_amount")
    assert any("non-finite values" in caveat for caveat in total.caveats)
    assert any("negative values" in caveat for caveat in total.caveats)
    # Only two values contributed, so the default export withholds the mean.
    assert json.loads(context.to_json())["columns"][0]["statistics"]["mean"] is None
    exported = json.loads(context.to_json(include_values=True))["columns"][0]["statistics"]
    assert [huge_negative, 1] in exported["top_values"]
    assert context.to_markdown() and context.to_context()


def test_mixed_object_numeric_overflowing_integers_combine_with_infinities_nulls_and_ratios():
    positive_only = inspect(
        pd.DataFrame({"amount": pd.Series([1.5, 2.5, 10**400], dtype=object)})
    ).get_column("amount")
    assert positive_only.statistics.zero_count == 0
    assert positive_only.statistics.negative_count == 0
    positive_non_finite = next(
        w for w in positive_only.warnings if w.code == "non_finite_measure_values"
    )
    assert positive_non_finite.evidence[0].details["non_finite_count"] == 1
    assert all(w.code != "negative_measure_values" for w in positive_only.warnings)

    combined = inspect(
        pd.DataFrame(
            {
                "amount": pd.Series(
                    [1.5, 2.5, 0, None, float("-inf"), -(10**400), 10**400], dtype=object
                )
            }
        )
    ).get_column("amount")
    assert combined.statistics.missing_count == 1
    assert combined.statistics.distinct_count == 6
    assert combined.cardinality.unique_count == combined.cardinality.observed_count == 6
    assert dict(combined.statistics.top_values) == {
        1.5: 1, 2.5: 1, 0: 1, float("-inf"): 1, -(10**400): 1, 10**400: 1,
    }
    assert combined.statistics.minimum == pytest.approx(0.0)
    assert combined.statistics.maximum == pytest.approx(2.5)
    assert combined.statistics.zero_count == 1
    assert combined.statistics.negative_count == 2
    combined_non_finite = next(
        w for w in combined.warnings if w.code == "non_finite_measure_values"
    )
    assert combined_non_finite.evidence[0].details["non_finite_count"] == 3
    combined_negative = next(
        w for w in combined.warnings if w.code == "negative_measure_values"
    )
    assert combined_negative.evidence[0].details["negative_count"] == 2

    all_non_finite = inspect(
        pd.DataFrame({"amount": pd.Series([float("inf"), -(10**400)], dtype=object)})
    ).get_column("amount")
    assert all_non_finite.statistics.missing_count == 0
    assert all_non_finite.statistics.minimum is None
    assert all_non_finite.statistics.maximum is None
    assert all_non_finite.statistics.mean is None
    assert all_non_finite.statistics.zero_count == 0
    assert all_non_finite.statistics.negative_count == 1
    all_nf_warning = next(
        w for w in all_non_finite.warnings if w.code == "non_finite_measure_values"
    )
    assert all_nf_warning.evidence[0].details["non_finite_count"] == 2
    assert any(w.code == "negative_measure_values" for w in all_non_finite.warnings)

    dense = pd.Series([1.5, 2.5, -(10**400), None], dtype=object)
    sparse = pd.Series(pd.arrays.SparseArray(dense))
    assert isinstance(sparse.dtype, pd.SparseDtype)
    sparse_col = inspect(pd.DataFrame({"amount": sparse})).get_column("amount")
    dense_col = inspect(pd.DataFrame({"amount": dense})).get_column("amount")
    assert sparse_col.statistics.missing_count == dense_col.statistics.missing_count == 1
    assert sparse_col.statistics.negative_count == dense_col.statistics.negative_count == 1
    assert sparse_col.statistics.top_values == dense_col.statistics.top_values
    assert {w.code for w in sparse_col.warnings} == {w.code for w in dense_col.warnings}

    finite_ratio_ctx = inspect(
        pd.DataFrame(
            {"revenue": pd.Series([10.0, 20.0, 30.0], dtype=object), "profit": [2.0, 4.0, 6.0]}
        )
    )
    assert any(m.name == "profit_margin" for m in finite_ratio_ctx.metrics)

    overflow_ratio_ctx = inspect(
        pd.DataFrame(
            {
                "revenue": pd.Series([10.0, 20.0, -(10**400)], dtype=object),
                "profit": [2.0, 4.0, 6.0],
            }
        )
    )
    assert all(m.name != "profit_margin" for m in overflow_ratio_ctx.metrics)


def test_mixed_object_numeric_overflow_compatibility_controls():
    representable = inspect(
        pd.DataFrame({"amount": pd.Series([1.5, 2.5, -(10**308)], dtype=object)})
    ).get_column("amount")
    assert representable.statistics.minimum == pytest.approx(-1e308)
    assert representable.statistics.maximum == pytest.approx(2.5)
    assert representable.statistics.negative_count == 1
    assert all(w.code != "non_finite_measure_values" for w in representable.warnings)
    assert any(w.code == "negative_measure_values" for w in representable.warnings)

    inf_col = inspect(
        pd.DataFrame({"amount": pd.Series([1.5, 2.5, float("-inf")], dtype=object)})
    ).get_column("amount")
    overflow_col = inspect(
        pd.DataFrame({"amount": pd.Series([1.5, 2.5, -(10**400)], dtype=object)})
    ).get_column("amount")
    assert overflow_col.statistics.minimum == inf_col.statistics.minimum
    assert overflow_col.statistics.maximum == inf_col.statistics.maximum
    assert overflow_col.statistics.mean == inf_col.statistics.mean
    assert overflow_col.statistics.median == inf_col.statistics.median
    assert overflow_col.statistics.standard_deviation == inf_col.statistics.standard_deviation
    assert overflow_col.statistics.zero_count == inf_col.statistics.zero_count == 0
    assert overflow_col.statistics.negative_count == inf_col.statistics.negative_count == 1
    assert {w.code for w in overflow_col.warnings} == {w.code for w in inf_col.warnings} == {
        "non_finite_measure_values",
        "negative_measure_values",
    }

    missing_col = inspect(
        pd.DataFrame({"amount": pd.Series([1.5, 2.5, None], dtype=object)})
    ).get_column("amount")
    assert missing_col.statistics.missing_count == 1
    assert missing_col.statistics.negative_count == 0
    assert all(
        w.code not in {"non_finite_measure_values", "negative_measure_values"}
        for w in missing_col.warnings
    )

    pure_int_col = inspect(
        pd.DataFrame({"amount": pd.Series([1, 2, -(10**400)], dtype=object)})
    ).get_column("amount")
    assert pure_int_col.statistics.minimum == -(10**400)
    assert type(pure_int_col.statistics.minimum) is int
    assert pure_int_col.statistics.maximum == 2
    assert pure_int_col.statistics.negative_count == 1
    assert all(w.code != "non_finite_measure_values" for w in pure_int_col.warnings)
    assert any(w.code == "negative_measure_values" for w in pure_int_col.warnings)

    decimal_col = inspect(
        pd.DataFrame(
            {"amount": pd.Series([Decimal("1.5"), Decimal("2.5"), -(10**400)], dtype=object)}
        )
    ).get_column("amount")
    assert decimal_col.statistics.minimum == pytest.approx(1.5)
    assert decimal_col.statistics.maximum == pytest.approx(2.5)
    assert decimal_col.statistics.negative_count == 1
    assert (-(10**400), 1) in decimal_col.statistics.top_values
    assert {w.code for w in decimal_col.warnings} == {
        "non_finite_measure_values",
        "negative_measure_values",
    }
