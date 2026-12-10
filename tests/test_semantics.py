import pandas as pd
import pytest

from oribi import ProfileOptions, inspect


@pytest.mark.parametrize("name", ["pickup_date", "pickup_date_id", "pickupDateID", "pickup_date_key"])
@pytest.mark.parametrize("nullable", [False, True])
def test_python_date_values_keep_temporal_role_under_identifier_names(name, nullable):
    from datetime import date

    values = [date(2023, 1, 1), date(2022, 12, 31), date(2022, 10, 24), date(2022, 10, 25)]
    frame = pd.DataFrame({name: pd.Series(values + ([None] if nullable else []), dtype=object)})
    context = inspect(frame)
    column = context.get_column(name)
    assert column.semantic.role == "temporal"
    assert "temporal_object_values" in {item.code for item in column.semantic.evidence}
    assert column.dtype == "object"
    assert frame[name].dtype == object
    assert column.statistics.missing_count == int(nullable)
    assert not any(key.kind == "single" for key in context.candidate_keys)


def test_native_datetime_and_integer_ids_keep_their_roles():
    frame = pd.DataFrame({
        "pickup_date_id": pd.date_range("2023-01-01", periods=4),
        "trip_id": [101, 102, 103, 104],
    })
    context = inspect(frame)
    assert context.get_column("pickup_date_id").semantic.role == "temporal"
    assert context.get_column("trip_id").semantic.role == "identifier"
    assert [key.columns for key in context.candidate_keys if key.kind == "single"] == [("trip_id",)]


def test_roles_have_evidence(sales_frame):
    context = inspect(sales_frame)
    roles = {c.name: c.semantic for c in context.columns}
    assert roles["order_id"].role == "identifier"
    assert roles["revenue"].role == "measure"
    assert roles["order_date"].role == "temporal"
    assert roles["order_id"].evidence


@pytest.mark.parametrize(("dtype", "values", "missing_count", "evidence_code"), [
    ("object", [True, False, None, True], 1, "boolean_values"),
    ("bool", [True, False, True, False], 0, "boolean_dtype"),
    ("boolean", [True, False, None, True], 1, "boolean_dtype"),
])
def test_boolean_flags_keep_stored_dtype(dtype, values, missing_count, evidence_code):
    import pandas as pd

    frame = pd.DataFrame({"is_active": pd.Series(values, dtype=dtype)})
    original = frame.copy()
    column = inspect(frame).get_column("is_active")

    assert column.dtype == dtype
    assert column.logical_type == column.semantic.role == "boolean"
    assert column.statistics.missing_count == missing_count
    codes = {e.code for e in column.semantic.evidence}
    assert codes & {"boolean_dtype", "boolean_values"} == {evidence_code}
    pd.testing.assert_frame_equal(frame, original)


@pytest.mark.parametrize("values", [
    pytest.param([True, False, None, True, "true"], id="bool-string"),
    pytest.param([True, False, None, True, 1], id="bool-int"),
    pytest.param([None, None], id="all-missing"),
])
def test_object_flags_without_a_boolean_domain_remain_unknown(values):
    import pandas as pd

    frame = pd.DataFrame({"is_active": pd.Series(values, dtype=object)})
    column = inspect(frame).get_column("is_active")

    assert column.logical_type == column.semantic.role == "unknown"


def test_numeric_low_cardinality_can_be_dimension():
    context = inspect(__import__("pandas").DataFrame({"rating": [1, 2, 1, 3, 2]}))
    assert context.columns[0].semantic.role == "dimension"


def test_unique_numeric_business_measure_stays_a_measure():
    import pandas as pd

    context = inspect(pd.DataFrame({"revenue": [10.0, 20.0, 35.0, 80.0]}))
    column = context.columns[0]
    assert column.semantic.role == "measure"
    assert {r.operation for r in column.recommendations} >= {"SUM", "MEAN", "MEDIAN"}


def test_unique_integer_revenue_and_amount_stay_measures():
    import pandas as pd

    for name in ("revenue", "amount"):
        column = inspect(pd.DataFrame({name: [10, 20, 35, 80]})).columns[0]
        assert column.semantic.role == "measure"
        assert "name_measure_hint" in {e.code for e in column.semantic.evidence}


def test_numeric_identifier_name_outweighs_numeric_measure_type():
    import pandas as pd

    context = inspect(pd.DataFrame({"customer_id": [101, 102, 103, 104]}))
    assert context.columns[0].semantic.role == "identifier"


@pytest.mark.parametrize("dtype", ["float64", "Float32"])
def test_fractional_identifiers_do_not_depend_on_sample_limit(dtype):
    import pandas as pd

    frame = pd.DataFrame({"sensor_id": pd.Series([1.25, 2.5, 3.75, 4.5], dtype=dtype)})
    columns = [
        inspect(frame, options=ProfileOptions(top_k=limit)).get_column("sensor_id")
        for limit in (0, 1, 10)
    ]

    assert columns[0].semantic == columns[1].semantic == columns[2].semantic
    assert columns[0].semantic.role == "unknown"
    assert "non_identifier_numeric_domain" in {e.code for e in columns[0].semantic.evidence}
    assert columns[0].statistics.top_values == ()
    assert columns[0].statistics.top_frequencies == ()


def test_fractional_identifier_with_arrow_float_dtype():
    import pandas as pd

    pytest.importorskip("pyarrow")
    frame = pd.DataFrame({"sensor_id": pd.Series([1.0, 2.0, 3.25, None], dtype="float64[pyarrow]")})
    column = inspect(frame, options=ProfileOptions(top_k=0)).get_column("sensor_id")

    assert column.semantic.role == "unknown"
    assert "non_identifier_numeric_domain" in {e.code for e in column.semantic.evidence}


@pytest.mark.parametrize("dtype", ["float32[pyarrow]", "float64[pyarrow]"])
@pytest.mark.parametrize(("last_value", "role"), [(3.0, "identifier"), (3.25, "unknown")])
def test_arrow_float_identifier_inference_checks_all_observations(dtype, last_value, role):
    pytest.importorskip("pyarrow")
    frame = pd.DataFrame({
        "sensor_id": pd.Series([1.0, 1.0, 1.0, 2.0, None, last_value], dtype=dtype),
    })

    column = inspect(frame, options=ProfileOptions(top_k=1)).get_column("sensor_id")

    assert column.logical_type == "numeric"
    assert column.dtype == str(frame["sensor_id"].dtype)
    assert column.statistics.maximum == last_value
    assert column.statistics.top_values == ((1.0, 3),)
    assert column.semantic.role == role
    evidence = {item.code for item in column.semantic.evidence}
    assert ("non_identifier_numeric_domain" in evidence) == (role == "unknown")


def test_fractional_identifier_value_outside_top_sample_still_counts():
    import pandas as pd

    frame = pd.DataFrame({"sensor_id": [1.0, 1.0, 1.0, 2.0, 3.25]})
    column = inspect(frame, options=ProfileOptions(top_k=1)).get_column("sensor_id")

    assert column.statistics.top_values == ((1.0, 3),)
    assert column.semantic.role == "unknown"
    assert "non_identifier_numeric_domain" in {e.code for e in column.semantic.evidence}


@pytest.mark.parametrize("dtype", ["Int64", "Float64"])
def test_integer_identifiers_still_work_when_top_samples_are_disabled(dtype):
    import pandas as pd

    frame = pd.DataFrame({"sensor_id": pd.Series([1, 2, 3, 4], dtype=dtype)})
    column = inspect(frame, options=ProfileOptions(top_k=0)).get_column("sensor_id")

    assert column.semantic.role == "identifier"
    assert "non_identifier_numeric_domain" not in {e.code for e in column.semantic.evidence}
    assert column.statistics.top_values == ()
    assert column.statistics.top_frequencies == ()


def test_reusable_code_is_eligible_for_relationship_detection():
    import pandas as pd

    frame = pd.DataFrame({"store_code": ["a", "a", "b", "b"], "store_name": ["East", "East", "West", "West"]})
    context = inspect(frame)
    assert context.columns[0].semantic.role == "identifier"
    assert any(r.source_column == "store_code" and r.target_column == "store_name" for r in context.relationships)


def test_ambiguous_unique_numeric_column_remains_unknown():
    import pandas as pd

    context = inspect(pd.DataFrame({"score": [11, 17, 23, 41]}))
    assert context.columns[0].semantic.role == "unknown"


def test_short_numeric_measure_name_is_enough_for_measure_inference():
    import pandas as pd

    context = inspect(pd.DataFrame({"amount": [2.0, 4.5, 8.0]}))
    assert context.columns[0].semantic.role == "measure"


def test_short_unique_integer_revenue_and_amount_are_measures():
    import pandas as pd

    for name in ("revenue", "amount", "sales", "net_profit", "category_revenue", "bucket_amount", "revenue_by_category"):
        context = inspect(pd.DataFrame({name: [10, 20, 35]}))
        column = context.columns[0]
        assert column.semantic.role == "measure"
        evidence_codes = {e.code for e in column.semantic.evidence}
        assert "name_measure_hint" in evidence_codes
        assert "low_cardinality_numeric" not in evidence_codes
        assert {r.operation for r in column.recommendations} >= {"SUM", "MEAN", "MEDIAN"}
        assert any(rel.kind == "measure_at_grain" for rel in column.relationships)

    nullable = inspect(pd.DataFrame({"revenue": pd.Series([10, 20, 35, None], dtype="Int64")})).columns[0]
    assert nullable.semantic.role == "measure"


@pytest.mark.parametrize("name", ["amount_band", "amount_band_v2", "revenue_bucket_version_3"])
def test_repeated_integer_amount_band_keeps_dimension_role_and_relationships(name):
    import pandas as pd

    frame = pd.DataFrame({
        "order_id": [1, 2, 3, 4, 5, 6],
        name: [1, 1, 2, 2, 3, 3],
        "band_label": ["low", "low", "mid", "mid", "high", "high"],
    })
    context = inspect(frame)
    band = next(c for c in context.columns if c.name == name)
    assert band.semantic.role == "dimension"
    evidence_codes = {e.code for e in band.semantic.evidence}
    assert "low_cardinality_numeric" in evidence_codes
    assert "name_measure_hint" not in evidence_codes
    assert any(rel.kind == "groups_observations" for rel in band.relationships)
    assert any(
        rel.kind == "one_to_many" and rel.source_column == name and rel.target_column == "order_id"
        for rel in context.relationships
    )
    source, target = sorted((name, "band_label"))
    assert any(rel.kind == "functional_dependency" and rel.source_column == source and rel.target_column == target
               for rel in context.relationships)


@pytest.mark.parametrize(("name", "dtype"), [
    ("amount_band_v2", "Int64"), ("amount_percentile", "Int64"),
    ("profit_rank_v3", "Float64"), ("sales_category_code_v1", "Int64"),
])
def test_numeric_labels_and_ranks_do_not_acquire_measure_guidance(name, dtype):
    import pandas as pd

    # A percentile rank is an ordinal value, even when it includes "amount".
    context = inspect(pd.DataFrame({name: pd.Series([10, 20, 35, None], dtype=dtype)}))
    column = context.columns[0]
    assert column.semantic.role in {"dimension", "identifier", "unknown"}
    assert "name_measure_hint" not in {e.code for e in column.semantic.evidence}
    assert not any(rel.kind == "measure_at_grain" for rel in column.relationships)
    assert not any(rec.operation == "SUM" and rec.disposition != "not_applicable" for rec in column.recommendations)
    for rendered in (context.to_markdown(), context.to_context()):
        assert not any("SUM" in line for line in rendered.splitlines()
                       if line.startswith(("- Recommended aggregations:", "Aggregations:")))


def test_repeated_integer_measure_name_does_not_erase_grouping_evidence():
    import pandas as pd

    context = inspect(pd.DataFrame({"order_id": range(6), "amount": [1, 1, 2, 2, 3, 3]}))
    column = context.columns[1]
    assert column.semantic.role == "dimension"
    assert any(rel.kind == "groups_observations" for rel in column.relationships)


def test_identifier_precedence_and_misleading_substring_controls():
    import pandas as pd

    for name in ("revenue_id", "amount_key", "amount_code"):
        column = inspect(pd.DataFrame({name: [101, 102, 103, 104]})).columns[0]
        assert column.semantic.role == "identifier"
        assert "name_measure_hint" not in {e.code for e in column.semantic.evidence}

    for name in ("amount_code", "store_code"):
        column = inspect(pd.DataFrame({name: [101, 102, 103]})).columns[0]
        assert column.semantic.role == "unknown"

    low_diversity_id = inspect(pd.DataFrame({"revenue_id": [1, 2] * 50})).columns[0]
    assert low_diversity_id.semantic.role == "dimension"

    for name, values in (
        ("paramount", [10, 20, 35, 80]),
        ("amounted", [10, 20, 35, 80]),
        ("nonrevenue", [10, 20, 35, 80]),
        ("amount_band", [1, 2, 3, 4]),
    ):
        column = inspect(pd.DataFrame({name: values})).columns[0]
        assert column.semantic.role == "unknown"

    short_repeated = inspect(pd.DataFrame({"rating": [1, 1, 2]})).columns[0]
    assert short_repeated.semantic.role == "dimension"

    short_unnamed = inspect(pd.DataFrame({"rating": [1, 2, 3]})).columns[0]
    assert short_unnamed.semantic.role == "dimension"


def test_identifier_guardrails_discount_float_negative_and_constant_values():
    import pandas as pd

    frame = pd.DataFrame({
        "invoice_no": list(range(101, 105)),
        "amount_id": [12.5, 24.75, 38.25, 51.0],
        "negative_id": [-101, -102, -103, -104],
        "constant_id": list(range(42, 43)) * 4,
    })
    context = inspect(frame)
    by_name = {col.name: col for col in context.columns}

    assert by_name["invoice_no"].semantic.role == "identifier"

    assert by_name["amount_id"].semantic.role != "identifier"
    assert "non_identifier_numeric_domain" in {e.code for e in by_name["amount_id"].semantic.evidence}

    assert by_name["negative_id"].semantic.role == "unknown"
    assert "non_identifier_numeric_domain" in {e.code for e in by_name["negative_id"].semantic.evidence}

    assert by_name["constant_id"].semantic.role != "identifier"
    assert "constant_numeric_values" in {e.code for e in by_name["constant_id"].semantic.evidence}
    assert not any(r.operation == "COUNT DISTINCT" and r.disposition == "recommended" for r in by_name["constant_id"].recommendations)


def test_conflicting_and_borderline_numeric_signals_remain_conservative():
    import pandas as pd

    frame = pd.DataFrame({
        "borderline_seq": list(range(1, 10)) + list(range(1, 2)),
        "constant_float": [3.14] * 10,
        "signed_code": [-1, 0, 1, -1, 0, 1, -1, 0, 1, -1],
    })
    context = inspect(frame)
    by_name = {col.name: col for col in context.columns}

    borderline = by_name["borderline_seq"]
    assert borderline.semantic.role == "unknown"
    assert "high_integer_uniqueness" in {e.code for e in borderline.semantic.evidence}

    const_float = by_name["constant_float"]
    assert const_float.semantic.role == "unknown"
    assert "constant_numeric_values" in {e.code for e in const_float.semantic.evidence}

    assert by_name["signed_code"].semantic.role == "dimension"
    assert not any(r.operation in {"SUM", "MEAN"} and r.disposition == "recommended" for r in by_name["signed_code"].recommendations)


def test_camelcase_and_acronym_identifier_names():
    import pandas as pd

    from oribi.reasoning.semantic import column_name_words

    values = [1, 1, 2, 2, 3, 3, 4]
    for name in ("customerId", "customerID", "customer_id"):
        column = inspect(pd.DataFrame({name: values})).get_column(name)
        assert column.semantic.role == "identifier"
        assert "name_identifier_hint" in {e.code for e in column.semantic.evidence}
        assert any(r.operation == "COUNT DISTINCT" and r.disposition == "recommended" for r in column.recommendations)
        assert any(r.operation == "SUM" and r.disposition == "not_applicable" for r in column.recommendations)
        assert any(r.operation == "MEAN" and r.disposition == "not_applicable" for r in column.recommendations)

    paid_column = inspect(pd.DataFrame({"paid": values})).get_column("paid")
    assert "name_identifier_hint" not in {e.code for e in paid_column.semantic.evidence}
    assert paid_column.semantic.role != "identifier"

    assert column_name_words("customerId") == ["customer", "id"]
    assert column_name_words("customerID") == ["customer", "id"]
    assert column_name_words("customer_id") == ["customer", "id"]
    assert column_name_words("paid") == ["paid"]
    assert column_name_words("amount_band_v2") == ["amount", "band"]
    assert column_name_words("revenue_bucket_version_3") == ["revenue", "bucket"]
    assert column_name_words("profit_rank_v3") == ["profit", "rank"]
    assert column_name_words("sales_category_code_v1") == ["sales", "category", "code"]


@pytest.mark.parametrize("categorical", [False, True], ids=["native", "categorical"])
def test_distinct_interval_bins_recommend_grouping_without_entity_metrics(categorical):
    import pandas as pd

    bins = pd.arrays.IntervalArray.from_breaks([0, 10, 20, 30])
    values = pd.Categorical(bins) if categorical else bins
    frame = pd.DataFrame({"price_band": values})
    expected = frame.copy()

    context = inspect(frame)
    column = context.get_column("price_band")

    assert column.dtype == str(values.dtype)
    assert column.logical_type == column.semantic.role == "categorical"
    assert "categorical_dtype" in {e.code for e in column.semantic.evidence}
    advice = {(rec.operation, rec.disposition) for rec in column.recommendations}
    assert ("GROUP BY", "recommended") in advice
    assert ("COUNT DISTINCT", "useful") in advice
    assert not context.metrics
    pd.testing.assert_frame_equal(frame, expected)


@pytest.mark.parametrize("categorical", [False, True], ids=["native", "categorical"])
def test_repeated_interval_bins_count_only_observed_non_missing_values(categorical):
    import pandas as pd

    bins = pd.IntervalIndex.from_breaks([0.0, 10.0, 20.0, 30.0], closed="left")
    labels = [bins[1], bins[0], None, bins[0]]
    values = pd.Categorical(labels, categories=bins) if categorical else pd.arrays.IntervalArray(labels)
    column = inspect(pd.DataFrame({"price_band": values})).get_column("price_band")

    assert column.dtype == str(values.dtype)
    assert column.statistics.missing_count == 1
    assert column.statistics.distinct_count == 2
    assert column.categories is not None
    assert column.categories.values == ((bins[0], 2), (bins[1], 1))
    assert column.categories.is_complete


def test_distinct_period_column_gets_temporal_role_without_becoming_identifier_or_grain():
    import pandas as pd

    periods = pd.period_range("2024-01", periods=8, freq="M")
    frame = pd.DataFrame({"month": periods})
    expected = frame.copy()
    context = inspect(frame)
    column = context.get_column("month")

    assert column.dtype == str(periods.dtype)
    assert column.semantic.role == "temporal"
    evidence = next(e for e in column.semantic.evidence if e.code == "period_dtype")
    assert evidence.details == {"dtype": str(periods.dtype)}
    assert column.statistics.date_range is None
    assert not context.candidate_keys
    assert context.grain.status == "undetermined"
    assert context.grain.columns == ()
    assert not any(w.code == "potential_temporal_gap" for w in context.warnings)
    pd.testing.assert_frame_equal(frame, expected)


def test_repeated_and_missing_periods_never_create_period_key_or_gap_warning():
    import pandas as pd

    frame = pd.DataFrame({
        "month": pd.Series(
            [
                pd.Period("2024-01", "M"),
                pd.Period("2024-01", "M"),
                pd.Period("2024-02", "M"),
                pd.Period("2024-03", "M"),
                pd.NaT,
                pd.Period("2024-05", "M"),
                pd.Period("2024-06", "M"),
            ],
            dtype="period[M]",
        ),
        "region": ["north", "south", "north", "south", "north", "south", "north"],
    })
    context = inspect(frame)
    column = context.get_column("month")

    assert column.semantic.role == "temporal"
    assert any(e.code == "period_dtype" for e in column.semantic.evidence)
    assert column.statistics.date_range is None
    assert not any("month" in key.columns for key in context.candidate_keys)
    assert context.grain.status == "undetermined"
    assert not any(w.code == "potential_temporal_gap" for w in context.warnings)


def test_real_record_id_still_establishes_grain_alongside_period_column():
    import pandas as pd

    frame = pd.DataFrame({
        "record_id": list(range(1, 9)),
        "month": pd.period_range("2024-01", periods=8, freq="M"),
        "revenue": [100.0, 120.0, 115.0, 140.0, 130.0, 150.0, 160.0, 175.0],
    })
    context = inspect(frame)
    month = context.get_column("month")
    record_id = context.get_column("record_id")

    assert month.semantic.role == "temporal"
    assert any(e.code == "period_dtype" for e in month.semantic.evidence)
    assert record_id.semantic.role == "identifier"
    assert context.grain.status == "estimated"
    assert context.grain.columns == ("record_id",)
    assert [key.columns for key in context.candidate_keys] == [("record_id",)]


@pytest.mark.parametrize("as_object", [False, True], ids=["native", "object"])
def test_object_backed_periods_match_native_role_and_grain(as_object):
    import pandas as pd

    periods = pd.period_range("2025-01", periods=4, freq="M")
    series = pd.Series(periods, dtype=object) if as_object else pd.Series(periods)
    frame = pd.DataFrame({"month": series})
    expected = frame.copy()
    context = inspect(frame)
    column = context.get_column("month")

    assert column.dtype == ("object" if as_object else str(periods.dtype))
    assert column.semantic.role == "temporal"
    assert any(e.code == "period_dtype" for e in column.semantic.evidence)
    assert column.statistics.date_range is None
    assert not context.candidate_keys
    assert context.grain.status == "undetermined"
    assert context.grain.columns == ()
    assert not any(w.code == "potential_temporal_gap" for w in context.warnings)
    pd.testing.assert_frame_equal(frame, expected)


def test_object_periods_with_missing_values_stay_temporal_without_gap():
    import pandas as pd

    frame = pd.DataFrame({
        "month": pd.Series(
            [
                pd.Period("2025-01", "M"),
                pd.Period("2025-01", "M"),
                pd.Period("2025-02", "M"),
                None,
                pd.Period("2025-04", "M"),
            ],
            dtype=object,
        ),
        "region": ["north", "south", "north", "south", "north"],
    })
    context = inspect(frame)
    column = context.get_column("month")

    assert column.dtype == "object"
    assert column.semantic.role == "temporal"
    assert column.statistics.missing_count == 1
    assert column.statistics.date_range is None
    assert not any("month" in key.columns for key in context.candidate_keys)
    assert context.grain.status == "undetermined"
    assert not any(w.code == "potential_temporal_gap" for w in context.warnings)


def test_mixed_period_and_string_objects_do_not_take_period_path():
    import pandas as pd

    frame = pd.DataFrame({
        "month": pd.Series(
            [pd.Period("2025-01", "M"), "2025-02", pd.Period("2025-03", "M")],
            dtype=object,
        ),
    })
    column = inspect(frame).get_column("month")

    assert column.dtype == "object"
    assert column.semantic.role != "temporal"
    assert not any(e.code == "period_dtype" for e in column.semantic.evidence)


def test_object_period_column_does_not_block_record_id_grain():
    import pandas as pd

    frame = pd.DataFrame({
        "record_id": list(range(1, 9)),
        "month": pd.Series(pd.period_range("2025-01", periods=8, freq="M"), dtype=object),
        "revenue": [100.0, 120.0, 115.0, 140.0, 130.0, 150.0, 160.0, 175.0],
    })
    context = inspect(frame)
    month = context.get_column("month")
    record_id = context.get_column("record_id")

    assert month.dtype == "object"
    assert month.semantic.role == "temporal"
    assert any(e.code == "period_dtype" for e in month.semantic.evidence)
    assert record_id.semantic.role == "identifier"
    assert context.grain.status == "estimated"
    assert context.grain.columns == ("record_id",)
    assert [key.columns for key in context.candidate_keys] == [("record_id",)]


@pytest.mark.parametrize("values", [[], [None, None], [5.0]])
def test_float64_insufficient_observations_do_not_claim_zero_dispersion(values):
    import pandas as pd

    if not values:
        series = pd.Series([], dtype="Float64")
    else:
        series = pd.Series(values, dtype="Float64")
    column = inspect(pd.DataFrame({"value": series})).columns[0]

    assert column.statistics.standard_deviation is None
    assert "constant_numeric_values" not in {e.code for e in column.semantic.evidence}


def test_float64_two_equal_observations_retain_zero_dispersion_claim():
    import pandas as pd

    column = inspect(pd.DataFrame({"value": pd.Series([5.0, 5.0], dtype="Float64")})).columns[0]

    assert column.statistics.standard_deviation == 0
    assert "constant_numeric_values" in {e.code for e in column.semantic.evidence}


@pytest.mark.parametrize(
    "name",
    [
        "duration_id",
        "elapsedId",
        "duration_key",
        "duration_code",
        "duration_no",
        "duration_number",
        "id",
    ],
)
@pytest.mark.parametrize("sparse", [False, True], ids=["native", "sparse"])
def test_id_like_duration_names_keep_ordinary_duration_semantics(name, sparse):
    import pandas as pd

    raw = pd.to_timedelta([1, 1, None, 3] if sparse else [1, 1, 2, 3], unit="h")
    values = pd.arrays.SparseArray(raw) if sparse else raw
    context = inspect(pd.DataFrame({name: values}))
    control = inspect(pd.DataFrame({"elapsed": values}))

    column = context.get_column(name)
    elapsed = control.get_column("elapsed")

    assert column.dtype == elapsed.dtype == str(values.dtype)
    assert column.logical_type == elapsed.logical_type == "duration"
    assert column.semantic == elapsed.semantic
    assert column.semantic.role == "unknown"
    assert column.semantic.confidence == 0.0
    assert column.semantic.evidence == ()
    assert column.recommendations == elapsed.recommendations == ()
    assert [w.code for w in column.warnings] == [w.code for w in elapsed.warnings]
    assert "non_unique_identifier" not in {w.code for w in column.warnings}
    assert column.relationships == elapsed.relationships
    assert context.candidate_keys == control.candidate_keys == ()
    assert context.grain == control.grain


@pytest.mark.parametrize("missing", [None, float("nan"), "NaT"], ids=["none", "nan", "nat"])
@pytest.mark.parametrize("scalar", ["python", "pandas"])
def test_object_backed_durations_with_missing_values_match_native_durations(scalar, missing):
    from datetime import timedelta

    import pandas as pd

    make = timedelta if scalar == "python" else pd.Timedelta
    gap = pd.NaT if missing == "NaT" else missing
    values = [make(seconds=506), make(seconds=379), gap, make(seconds=765)]
    stored = pd.Series(values, dtype="object")
    context = inspect(pd.DataFrame({"trip_duration_id": stored}))
    native = inspect(pd.DataFrame({"trip_duration_id": pd.to_timedelta(stored)}))

    column = context.get_column("trip_duration_id")
    control = native.get_column("trip_duration_id")

    assert column.dtype == "object"
    assert column.logical_type == control.logical_type == "duration"
    assert column.statistics.missing_count == control.statistics.missing_count == 1
    assert column.semantic == control.semantic
    assert column.semantic.role == "unknown"
    assert column.recommendations == control.recommendations == ()
    assert [w.code for w in column.warnings] == [w.code for w in control.warnings]
    assert context.candidate_keys == native.candidate_keys == ()
    assert context.grain == native.grain
    assert context.metrics == native.metrics == ()


def test_mixed_object_values_are_not_inferred_as_durations():
    from datetime import timedelta

    import pandas as pd

    values = pd.Series([timedelta(seconds=1), "unknown", timedelta(seconds=2)], dtype="object")
    context = inspect(pd.DataFrame({"elapsed": values}))

    assert context.get_column("elapsed").logical_type == "unknown"


def test_id_like_temporal_and_integer_controls_keep_expected_roles():
    import pandas as pd

    frame = pd.DataFrame(
        {
            "order_id": [1, 1, 2, 3],
            "constant_tag_id": ["only"] * 4,
            "settlement_id": pd.date_range("2026-01-01", periods=4, freq="D"),
            "duration_id": pd.to_timedelta([1, 2, 3, 4], unit="h"),
        }
    )
    context = inspect(frame)
    order_id = context.get_column("order_id")
    constant_tag_id = context.get_column("constant_tag_id")
    settlement_id = context.get_column("settlement_id")
    duration_id = context.get_column("duration_id")

    assert order_id.logical_type == "numeric"
    assert order_id.semantic.role == "identifier"
    assert "name_identifier_hint" in {e.code for e in order_id.semantic.evidence}
    assert any(
        rec.operation == "COUNT DISTINCT" and rec.disposition == "recommended"
        for rec in order_id.recommendations
    )

    assert constant_tag_id.semantic.role == "dimension"
    assert "name_identifier_hint" not in {e.code for e in constant_tag_id.semantic.evidence}

    assert settlement_id.logical_type == "temporal"
    assert settlement_id.semantic.role == "temporal"
    assert "name_identifier_hint" not in {e.code for e in settlement_id.semantic.evidence}

    assert duration_id.logical_type == "duration"
    assert duration_id.semantic.role == "unknown"
    assert duration_id.recommendations == ()


@pytest.mark.parametrize(
    "values",
    [
        pytest.param([1.25, 2.5, 3.75], id="complete"),
        pytest.param([1.25, None, 3.75], id="with-missing"),
        pytest.param([1.0, None, 2.0, 3.0], id="whole-valued-with-missing"),
        pytest.param([1, None, 2.5, 3], id="mixed-integers-and-floats"),
    ],
)
def test_object_floats_match_float64_measure_semantics(values):
    import pandas as pd

    object_ctx = inspect(pd.DataFrame({"reading": pd.Series(values, dtype="object")}))
    float_ctx = inspect(pd.DataFrame({"reading": pd.Series(values, dtype="float64")}))
    object_col = object_ctx.get_column("reading")
    float_col = float_ctx.get_column("reading")

    assert object_col.dtype == "object"
    assert float_col.dtype == "float64"
    assert object_col.logical_type == float_col.logical_type == "numeric"
    assert object_col.semantic.role == float_col.semantic.role == "measure"
    assert object_col.semantic == float_col.semantic
    assert object_col.statistics.missing_count == float_col.statistics.missing_count == values.count(None)
    assert object_ctx.grain.columns == float_ctx.grain.columns == ()
    assert object_col.additivity == float_col.additivity == "uncertain"
    assert object_col.recommendations == float_col.recommendations
    assert object_ctx.metrics == float_ctx.metrics == ()


def test_object_integers_keep_dimension_role():
    import pandas as pd

    column = inspect(pd.DataFrame({"reading": pd.Series([1, 2, 3], dtype="object")})).get_column("reading")

    assert column.dtype == "object"
    assert column.logical_type == "numeric"
    assert column.semantic.role == "dimension"


def test_numeric_strings_keep_text_role():
    import pandas as pd

    column = inspect(pd.DataFrame({"reading": pd.Series(["1.25", "2.5", "3.75"], dtype="object")})).get_column("reading")

    assert column.dtype == "object"
    assert column.logical_type == "text"
    assert column.semantic.role == "unknown"
