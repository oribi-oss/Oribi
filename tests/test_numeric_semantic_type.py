import json
from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

from oribi import InvalidInputError, inspect


def test_same_numeric_values_can_have_different_meanings_without_losing_roles():
    values = [1, 2, 3, 4]
    frame = pd.DataFrame({name: values for name in (
        "latitude", "longitude", "household_count", "district_id", "mean_income", "opaque",
    )})

    context = inspect(frame)
    expected = {
        "latitude": "latitude",
        "longitude": "longitude",
        "household_count": "count",
        "district_id": "identifier",
        "mean_income": "summary_statistic",
        "opaque": None,
    }
    assert {name: context.get_column(name).semantic.semantic_type for name in expected} == expected
    assert context.get_column("district_id").semantic.role == "identifier"
    assert context.get_column("mean_income").semantic.role == "measure"
    assert all(context.get_column(name).logical_type == "numeric" for name in expected)
    assert all(context.get_column(name).semantic.semantic_type_evidence for name in expected if expected[name])

    exported = context.to_dict()
    assert json.loads(context.to_json()) == exported
    by_name = {column["name"]: column for column in exported["columns"]}
    assert by_name["household_count"]["semantic"]["semantic_type"] == "count"
    assert by_name["district_id"]["semantic"]["role"] == "identifier"
    assert "semantic type: count" in context.to_markdown().lower()
    assert "semantic type: count" in context.to_context().lower()


def test_source_declarations_support_opaque_columns_without_changing_the_role():
    frame = pd.DataFrame({name: [1, 2, 3, 4] for name in ("a", "b", "c", "d")})
    frame.attrs["oribi_semantic_types"] = {
        "a": "count", "b": "identifier", "c": "latitude", "d": "summary_statistic",
    }
    declared = inspect(frame)
    plain = inspect(pd.DataFrame({name: frame[name].tolist() for name in frame.columns}))

    for name, meaning in frame.attrs["oribi_semantic_types"].items():
        semantic = declared.get_column(name).semantic
        assert semantic.semantic_type == meaning
        assert semantic.role == plain.get_column(name).semantic.role
        assert "semantic_type_declared" in {item.code for item in semantic.semantic_type_evidence}
    frame.attrs["oribi_semantic_types"]["a"] = "identifier"
    assert declared.get_column("a").semantic.semantic_type == "count"


@pytest.mark.parametrize("values", [
    [1, 2, 2.5, 4],
    [1, 2, -3, 4],
    [1, 2, np.inf, 4],
    [1, 2, None, None],
    [1, 1, 1, 1],
])
def test_invalid_or_sparse_count_values_leave_the_type_unresolved(values):
    frame = pd.DataFrame({"item_count": values})
    frame.attrs["oribi_semantic_types"] = {"item_count": "count"}
    assert inspect(frame).get_column("item_count").semantic.semantic_type is None


def test_conflicting_hints_and_invalid_declarations_remain_unresolved():
    frame = pd.DataFrame({
        "event_count_id": list(range(20)),
        "region_code": [0, 1, 2, 0] * 5,
        "event_id": list(range(20)),
        "item_count": list(range(20)),
    })
    frame.attrs["oribi_semantic_types"] = {
        "event_count_id": "count", "event_id": "count", "item_count": "unsupported",
    }
    context = inspect(frame)
    for name in frame.columns:
        assert context.get_column(name).semantic.semantic_type is None
    assert {item.code for item in context.get_column("event_count_id").semantic.semantic_type_evidence} == {
        "semantic_type_conflict",
    }
    assert {item.code for item in context.get_column("item_count").semantic.semantic_type_evidence} == {
        "semantic_type_unsupported",
    }


def test_coordinate_names_need_a_valid_matching_axis_and_bounds():
    frame = pd.DataFrame({
        "station_latitude": [1.0, 2.0, 3.0, 4.0],
        "station_longitude": [1.0, 2.0, 3.0, 181.0],
        "other_latitude": [1.0, 2.0, 3.0, 4.0],
    })
    context = inspect(frame)
    assert all(context.get_column(name).semantic.semantic_type is None for name in frame.columns)


def test_count_like_codes_and_misleading_names_do_not_supply_a_type():
    frame = pd.DataFrame({
        "state_count": [0, 1, 2, 0] * 5,
        "county": list(range(20)),
        "latitude_error": list(range(20)),
        "count_unit_price": list(range(20)),
        "id_amount": list(range(20)),
    })
    context = inspect(frame)
    assert all(context.get_column(name).semantic.semantic_type is None for name in frame.columns)

    small = inspect(pd.DataFrame({"state_count": [0, 1, 0, 1]}))
    assert small.get_column("state_count").semantic.semantic_type is None


def test_matching_axes_require_joint_observations():
    frame = pd.DataFrame({
        "lat": [1, 2, 3, None],
        "lon": [None, 1, 2, 3],
    })
    context = inspect(frame)
    assert context.get_column("lat").semantic.semantic_type is None
    assert context.get_column("lon").semantic.semantic_type is None


def test_bounds_and_nullable_counts_are_supported():
    frame = pd.DataFrame({
        "station_lat_deg": pd.array([-90, 0, 90, None], dtype="Float64"),
        "station_lon_deg": pd.array([-180, 0, 180, None], dtype="Float64"),
        "unit_count": pd.array([0, 1, 2, None], dtype="Int64"),
    })
    context = inspect(frame)
    assert context.get_column("station_lat_deg").semantic.semantic_type == "latitude"
    assert context.get_column("station_lon_deg").semantic.semantic_type == "longitude"
    assert context.get_column("unit_count").semantic.semantic_type == "count"
    codes = {e.code for e in context.get_column("station_lat_deg").semantic.semantic_type_evidence}
    assert {"semantic_type_name_hint", "semantic_type_axis_range", "semantic_type_axis_pair"} <= codes


def test_fractional_decimal_counts_are_not_rounded_to_whole_values():
    frame = pd.DataFrame({"item_count": [Decimal("1"), Decimal("2"), Decimal("3.0000000000000001")]})
    assert inspect(frame).get_column("item_count").semantic.semantic_type is None


def test_existing_summary_declaration_supports_an_opaque_column():
    frame = pd.DataFrame({"x": [3, 4, 5]})
    frame.attrs["oribi_summary_statistics"] = {"x": {"statistic": "mean"}}
    context = inspect(frame)
    assert context.get_column("x").semantic.semantic_type == "summary_statistic"
    assert context.get_column("x").semantic.role == "measure"
    assert "semantic_type_declared" in {e.code for e in context.get_column("x").semantic.semantic_type_evidence}


def test_conflicting_summary_declarations_do_not_get_a_numeric_type():
    frame = pd.DataFrame({"x": [3, 4, 5]})
    frame.attrs["oribi_summary_statistics"] = {"x": {"statistic": "mean"}}
    frame.attrs["oribi_semantic_types"] = {"x": "count"}
    assert inspect(frame).get_column("x").semantic.semantic_type is None


def test_qualifying_label_words_do_not_override_explicit_or_quantitative_types():
    frame = pd.DataFrame({name: [1, 2, 3, 4] for name in (
        "product_code", "class_count", "error_code_count", "mean_class_size", "category_code",
    )})
    original = inspect(frame)
    frame.attrs["oribi_semantic_types"] = {"product_code": "identifier", "class_count": "count"}
    context = inspect(frame)
    expected = {
        "product_code": "identifier", "class_count": "count", "error_code_count": "count",
        "mean_class_size": "summary_statistic", "category_code": None,
    }
    for name, meaning in expected.items():
        actual = context.get_column(name)
        previous = original.get_column(name)
        assert actual.semantic.semantic_type == meaning
        assert (actual.semantic.role, actual.semantic.confidence, actual.semantic.evidence) == (
            previous.semantic.role, previous.semantic.confidence, previous.semantic.evidence,
        )
        assert actual.recommendations == previous.recommendations
    assert context.metrics == original.metrics


def test_summary_source_declarations_allow_two_distinct_observations():
    frame = pd.DataFrame({"x": [3, 4, 3]})
    frame.attrs["oribi_summary_statistics"] = {"x": {"statistic": "mean"}}
    semantic = inspect(frame).get_column("x").semantic
    assert semantic.semantic_type == "summary_statistic"
    assert "semantic_type_declared" in {e.code for e in semantic.semantic_type_evidence}


def test_four_repeated_codes_are_not_name_only_counts_or_identifiers():
    frame = pd.DataFrame({name: [0, 1, 2, 3] * 10 for name in ("state_count", "state_id", "state_key")})
    context = inspect(frame)
    assert all(context.get_column(name).semantic.semantic_type is None for name in frame.columns)
    frame.attrs["oribi_semantic_types"] = {"state_id": "identifier"}
    assert inspect(frame).get_column("state_id").semantic.semantic_type == "identifier"


def test_rendered_types_distinguish_declarations_hints_and_conflicts():
    frame = pd.DataFrame({name: [1, 2, 3, 4] for name in ("item_count", "field", "event_count_id")})
    frame.attrs["oribi_semantic_types"] = {"field": "count", "event_count_id": "count"}
    context = inspect(frame)
    for rendered in (context.to_markdown(), context.to_context()):
        assert "semantic type: count (name hint)" in rendered
        assert "semantic type: count (declared)" in rendered
        assert "semantic type unresolved (conflicting signals)" in rendered
        assert "role confidence" in rendered


def test_incompatible_declarations_report_rejection_evidence():
    frame = pd.DataFrame({"invalid_count": [-1, 1, 2], "word": ["a", "b", "c"]})
    frame.attrs["oribi_semantic_types"] = {"invalid_count": "count", "word": "count"}
    context = inspect(frame)
    for name in frame.columns:
        semantic = context.get_column(name).semantic
        assert semantic.semantic_type is None
        assert "semantic_type_incompatible" in {e.code for e in semantic.semantic_type_evidence}


def test_decimal_latitude_outside_bounds_is_not_rounded_into_range():
    frame = pd.DataFrame({
        "latitude": [Decimal("0"), Decimal("1"), Decimal("90.0000000000000001")],
        "longitude": [Decimal("0"), Decimal("1"), Decimal("2")],
    })
    context = inspect(frame)
    assert context.get_column("latitude").semantic.semantic_type is None
    assert context.get_column("longitude").semantic.semantic_type is None


def test_invalid_summary_metadata_does_not_validate_an_explicit_type():
    frame = pd.DataFrame({"x": [1, 2, 3]})
    frame.attrs["oribi_summary_statistics"] = {"x": {"statistic": "unsupported"}}
    frame.attrs["oribi_semantic_types"] = {"x": "count"}
    semantic = inspect(frame).get_column("x").semantic
    assert semantic.semantic_type is None
    assert "semantic_type_unsupported" in {e.code for e in semantic.semantic_type_evidence}


def test_conflicting_summary_declaration_is_detected_before_support_thresholds():
    frame = pd.DataFrame({"x": [1, 2, 1]})
    frame.attrs["oribi_summary_statistics"] = {"x": {"statistic": "mean"}}
    frame.attrs["oribi_semantic_types"] = {"x": "count"}
    semantic = inspect(frame).get_column("x").semantic
    assert semantic.semantic_type is None
    assert "semantic_type_conflict" in {e.code for e in semantic.semantic_type_evidence}


def test_non_mapping_type_metadata_is_ignored():
    frame = pd.DataFrame({"item_count": [1, 2, 3]})
    frame.attrs["oribi_semantic_types"] = ["count"]
    assert inspect(frame).get_column("item_count").semantic.semantic_type == "count"


def test_housing_shaped_names_remain_conservative_about_opaque_totals():
    frame = pd.DataFrame({
        "latitude": [34.0, 35.0, 36.0, 37.0],
        "longitude": [-120.0, -121.0, -122.0, -123.0],
        "population": [100, 200, 300, 400],
        "households": [50, 60, 70, 80],
        "total_rooms": [100, 200, 300, 400],
        "total_bedrooms": [10, 20, 30, 40],
        "housing_median_age": [5, 10, 15, 20],
        "median_income": [1.1, 2.2, 3.3, 4.4],
        "median_house_value": [100, 200, 300, 400],
    })
    context = inspect(frame)
    assert context.get_column("latitude").semantic.semantic_type == "latitude"
    assert context.get_column("longitude").semantic.semantic_type == "longitude"
    assert context.get_column("population").semantic.semantic_type == "count"
    assert context.get_column("median_income").semantic.semantic_type == "summary_statistic"
    assert context.get_column("housing_median_age").semantic.semantic_type == "summary_statistic"
    assert context.get_column("median_house_value").semantic.semantic_type == "summary_statistic"
    assert context.get_column("households").semantic.semantic_type is None
    assert context.get_column("total_rooms").semantic.semantic_type is None
    assert context.get_column("total_bedrooms").semantic.semantic_type is None


def test_long_opaque_numeric_columns_remain_unresolved():
    context = inspect(pd.DataFrame({"x1": range(100), "x2": np.linspace(-80, 80, 100)}))
    assert all(column.semantic.semantic_type is None for column in context.columns)


@pytest.mark.parametrize("statistic", ["mean", "unsupported"])
def test_coordinate_pair_does_not_use_a_conflicting_or_invalid_source_axis(statistic):
    frame = pd.DataFrame({"latitude": [1, 2, 3], "longitude": [1, 2, 3]})
    frame.attrs["oribi_summary_statistics"] = {"longitude": {"statistic": statistic}}
    context = inspect(frame)
    assert context.get_column("latitude").semantic.semantic_type is None
    assert context.get_column("longitude").semantic.semantic_type is None


@pytest.mark.parametrize("declaration", [pd.NA, np.array(["longitude", "latitude"])], ids=["pd.NA", "array"])
def test_coordinate_pair_reports_unsupported_companion_declarations(declaration):
    frame = pd.DataFrame({"latitude": [1.1, 2.2, 3.3], "longitude": [4.4, 5.5, 6.6]})
    frame.attrs["oribi_semantic_types"] = {"longitude": declaration}

    context = inspect(frame)

    assert context.get_column("latitude").semantic.semantic_type is None
    longitude = context.get_column("longitude").semantic
    assert longitude.semantic_type is None
    assert {item.code for item in longitude.semantic_type_evidence} == {"semantic_type_unsupported"}


def test_head_words_distinguish_counts_of_ids_and_ids_of_counts():
    frame = pd.DataFrame({name: [1, 2, 3, 4] for name in (
        "user_id_count", "event_count_id", "count_unit_price", "avg_item_count",
    )})
    frame.attrs["oribi_semantic_types"] = {"count_unit_price": "summary_statistic"}
    context = inspect(frame)
    assert context.get_column("user_id_count").semantic.semantic_type == "count"
    assert context.get_column("event_count_id").semantic.semantic_type == "identifier"
    assert context.get_column("count_unit_price").semantic.semantic_type == "summary_statistic"
    summary_count = context.get_column("avg_item_count").semantic
    assert summary_count.semantic_type is None
    assert "semantic_type_conflict" in {e.code for e in summary_count.semantic_type_evidence}
    frame.attrs["oribi_semantic_types"]["user_id_count"] = "count"
    assert inspect(frame).get_column("user_id_count").semantic.semantic_type == "count"


@pytest.mark.parametrize("values,code", [
    ([1, 2, np.inf, 4], "semantic_type_incompatible"),
    ([1, 1, 1, 1], "semantic_type_insufficient"),
    ([1, 2, None, None], "semantic_type_insufficient"),
])
def test_declared_type_rejection_reasons_match_observations(values, code):
    frame = pd.DataFrame({"field": values})
    frame.attrs["oribi_semantic_types"] = {"field": "count"}
    semantic = inspect(frame).get_column("field").semantic
    assert semantic.semantic_type is None
    assert code in {e.code for e in semantic.semantic_type_evidence}


@pytest.mark.parametrize("repetitions,expected", [(2, "identifier"), (3, None), (5, None)])
def test_repeated_code_threshold_and_source_override(repetitions, expected):
    frame = pd.DataFrame({"state_id": [0, 1, 2, 3] * repetitions})
    assert inspect(frame).get_column("state_id").semantic.semantic_type == expected
    frame.attrs["oribi_semantic_types"] = {"state_id": "identifier"}
    assert inspect(frame).get_column("state_id").semantic.semantic_type == "identifier"


@pytest.mark.parametrize("name", ["item_count", "latitude", "longitude"])
def test_complex_numeric_candidates_keep_the_existing_public_input_error(name):
    frame = pd.DataFrame({name: [1 + 2j, 2 + 3j, 3 + 4j]})
    with pytest.raises(InvalidInputError, match="Complex-valued column"):
        inspect(frame)


def test_rejected_type_does_not_displace_temporal_basis_at_the_same_budget():
    frame = pd.DataFrame({"date": ["2024-01-01", "2024-01-02", "2024-01-03"]})
    baseline = inspect(frame)
    basis = next(e.statement for e in baseline.get_column("date").semantic.evidence
                 if e.code == "iso_temporal_values")
    budget = next(size for size in range(100, 2000) if basis in baseline.to_context(max_chars=size))
    frame.attrs["oribi_semantic_types"] = {"date": "count"}
    declared = inspect(frame)
    assert basis in declared.to_context(max_chars=budget)
    assert "semantic type unresolved (incompatible values)" in declared.to_context(max_chars=8000)


@pytest.mark.parametrize("statistic", ["mean", "median", "percentile", "min", "max"])
def test_summary_type_accepts_the_existing_source_statistic_vocabulary(statistic):
    frame = pd.DataFrame({"field": [1, 2, 3]})
    frame.attrs["oribi_summary_statistics"] = {"field": {"statistic": statistic}}
    semantic = inspect(frame).get_column("field").semantic
    assert semantic.semantic_type == "summary_statistic"
    assert any(e.code == "summary_statistic" and e.details["statistic"] == statistic for e in semantic.evidence)


def test_name_inference_preserves_roles_and_downstream_guidance(monkeypatch):
    import oribi.api as api

    frame = pd.DataFrame({
        "latitude": [1, 2, 3, 4], "longitude": [1, 2, 3, 4],
        "user_id_count": [1, 2, 3, 4], "median_income": [1, 2, 3, 4],
    })
    result = inspect(frame)
    monkeypatch.setattr(api, "infer_numeric_types", lambda observations, stats, semantics, declared, summaries: semantics)
    baseline = inspect(frame)
    for name in frame.columns:
        current = result.get_column(name)
        previous = baseline.get_column(name)
        assert (current.semantic.role, current.semantic.confidence, current.semantic.evidence) == (
            previous.semantic.role, previous.semantic.confidence, previous.semantic.evidence,
        )
        assert current.recommendations == previous.recommendations
    assert (result.metrics, result.grain, result.candidate_keys, result.relationships) == (
        baseline.metrics, baseline.grain, baseline.candidate_keys, baseline.relationships,
    )


@pytest.mark.parametrize("prefix", [
    "error", "err", "residual", "bias", "sigma", "rmse", "delta", "diff", "std", "stddev", "var",
    "accuracy", "num", "n", "has", "is", "missing", "accel", "acceleration", "vel", "velocity",
    "speed", "angular", "rate", "d", "sd", "se",
])
def test_qualified_axis_prefixes_do_not_create_coordinate_pairs(prefix):
    frame = pd.DataFrame({f"{prefix}_lat": [1, 2, 3, 4], f"{prefix}_lon": [1, 2, 3, 4]})
    context = inspect(frame)
    assert all(context.get_column(name).semantic.semantic_type is None for name in frame.columns)


@pytest.mark.parametrize("latitudes,longitudes", [
    ([0, 1] * 20, [0, 1] * 20),
    (list(range(20)), [0, 1] * 10),
    ([0, 1, 2, 3] * 5, [0, 1, 2, 3] * 5),
])
def test_binary_or_repeated_code_axis_cannot_support_a_coordinate_pair(latitudes, longitudes):
    frame = pd.DataFrame({"lat": latitudes, "lon": longitudes})
    context = inspect(frame)
    assert context.get_column("lat").semantic.semantic_type is None
    assert context.get_column("lon").semantic.semantic_type is None


def test_coordinate_source_metadata_can_override_a_code_shape_guard():
    frame = pd.DataFrame({"lat": [0, 1] * 20, "lon": [0, 1] * 20})
    frame.attrs["oribi_semantic_types"] = {"lat": "latitude", "lon": "longitude"}
    context = inspect(frame)
    assert context.get_column("lat").semantic.semantic_type == "latitude"
    assert context.get_column("lon").semantic.semantic_type == "longitude"


@pytest.mark.parametrize("attribute", ["oribi_semantic_types", "oribi_summary_statistics"])
def test_explicit_summary_of_count_describes_the_result(attribute):
    frame = pd.DataFrame({"avg_item_count": [1.5, 2.5, 3.5]})
    frame.attrs[attribute] = {"avg_item_count": (
        "summary_statistic" if attribute == "oribi_semantic_types" else {"statistic": "mean"}
    )}
    semantic = inspect(frame).get_column("avg_item_count").semantic
    assert semantic.semantic_type == "summary_statistic"
    assert "semantic_type_declared" in {e.code for e in semantic.semantic_type_evidence}


def test_explicit_summary_of_latitude_is_not_a_coordinate():
    frame = pd.DataFrame({"mean_latitude": [1.0, 2.0, 3.0]})
    frame.attrs["oribi_summary_statistics"] = {"mean_latitude": {"statistic": "mean"}}
    assert inspect(frame).get_column("mean_latitude").semantic.semantic_type == "summary_statistic"


def test_type_labels_do_not_displace_another_columns_temporal_basis(monkeypatch):
    import oribi.api as api

    frame = pd.DataFrame({
        "a_count": [1, 2, 3, 4],
        "date": ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"],
    })
    candidate = inspect(frame)
    with monkeypatch.context() as current:
        current.setattr(api, "infer_numeric_types", lambda observations, stats, semantics, declared, summaries: semantics)
        baseline = inspect(frame)
    basis = next(e.statement for e in baseline.get_column("date").semantic.evidence
                 if e.code == "iso_temporal_values")
    budget = next(size for size in range(100, 8000) if basis in baseline.to_context(max_chars=size))
    assert basis in candidate.to_context(max_chars=budget)


def test_type_labels_take_priority_over_optional_values_within_the_budget():
    frame = pd.DataFrame({"a_count": [1, 2, 3, 4], "z_group": ["alpha", "beta", "alpha", "beta"]})
    candidate = inspect(frame)
    full = candidate.to_context(max_chars=8000, include_values=True)
    marker = 'Categories (all 2): "alpha" (2), "beta" (2)'
    assert marker in full
    assert "semantic type: count" in full
    without_values = "\n".join(line for line in full.splitlines() if not line.startswith("Categories ("))
    compact = candidate.to_context(max_chars=len(without_values), include_values=True)
    assert compact == without_values
    assert "semantic type: count" in compact
    assert marker not in compact


def test_semantic_details_follow_existing_evidence_and_precede_optional_values():
    from oribi.serialization.context import _OptionalText, _render_with_evidence

    sections = [[_OptionalText("role", evidence=" existing evidence", semantic=" numeric type"),
                 _OptionalText("sample", values=" val")]]
    expected = "role existing evidence numeric type\nsample"
    assert _render_with_evidence(sections, len(expected)) == expected
    assert _render_with_evidence(sections, len("role existing evidence\nsample")) == "role existing evidence\nsample"


def test_name_only_summary_requires_three_distinct_values():
    frame = pd.DataFrame({"median_income": [1, 2, 1, 2]})
    assert inspect(frame).get_column("median_income").semantic.semantic_type is None
    frame.attrs["oribi_semantic_types"] = {"median_income": "summary_statistic"}
    assert inspect(frame).get_column("median_income").semantic.semantic_type == "summary_statistic"


@pytest.mark.parametrize("values", [[1, 2], [1, 2, 3, None, None]])
def test_declared_count_requires_enough_observations_and_limited_missingness(values):
    frame = pd.DataFrame({"item_count": values})
    frame.attrs["oribi_semantic_types"] = {"item_count": "count"}
    semantic = inspect(frame).get_column("item_count").semantic
    assert semantic.semantic_type is None
    assert {e.code for e in semantic.semantic_type_evidence} == {"semantic_type_insufficient"}


def test_count_code_shape_uses_nonmissing_observation_count():
    frame = pd.DataFrame({"item_count": [1, 2, 3, 1, 2, 3, 1, 2, None, None]})
    semantic = inspect(frame).get_column("item_count").semantic
    assert semantic.semantic_type == "count"
    assert "semantic_type_name_hint" in {e.code for e in semantic.semantic_type_evidence}


@pytest.mark.parametrize("unique,expected", [(5, None), (6, "identifier")])
def test_repeated_code_distinct_value_boundary(unique, expected):
    frame = pd.DataFrame({"state_id": list(range(unique)) * 3})
    assert inspect(frame).get_column("state_id").semantic.semantic_type == expected


def test_decimal_counts_accept_whole_nonnegative_values_and_reject_negative_values():
    frame = pd.DataFrame({"item_count": [Decimal("1"), Decimal("2"), Decimal("3")]})
    assert inspect(frame).get_column("item_count").semantic.semantic_type == "count"
    frame["item_count"] = [Decimal("-1"), Decimal("2"), Decimal("3")]
    frame.attrs["oribi_semantic_types"] = {"item_count": "count"}
    semantic = inspect(frame).get_column("item_count").semantic
    assert semantic.semantic_type is None
    assert "semantic_type_incompatible" in {e.code for e in semantic.semantic_type_evidence}


def test_decimal_coordinate_bounds_are_inclusive():
    frame = pd.DataFrame({
        "latitude": [Decimal("-90"), Decimal("0"), Decimal("90")],
        "longitude": [Decimal("-180"), Decimal("0"), Decimal("180")],
    })
    context = inspect(frame)
    assert context.get_column("latitude").semantic.semantic_type == "latitude"
    assert context.get_column("longitude").semantic.semantic_type == "longitude"


def test_percentile_abbreviation_with_summary_metadata_is_not_a_coordinate():
    frame = pd.DataFrame({"p95_lat": [1.0, 2.0, 3.0], "p95_lon": [2.0, 3.0, 4.0]})
    frame.attrs["oribi_summary_statistics"] = {"p95_lat": {"statistic": "percentile"}}
    context = inspect(frame)
    assert context.get_column("p95_lat").semantic.semantic_type == "summary_statistic"
    assert context.get_column("p95_lon").semantic.semantic_type == "summary_statistic"
    assert "semantic_type_declared" in {
        e.code for e in context.get_column("p95_lat").semantic.semantic_type_evidence
    }
    assert "semantic_type_name_hint" in {
        e.code for e in context.get_column("p95_lon").semantic.semantic_type_evidence
    }


@pytest.mark.parametrize("prefix", ["p95", "p99"])
def test_percentile_axis_abbreviations_do_not_imply_coordinates(prefix):
    frame = pd.DataFrame({f"{prefix}_lat": [1, 2, 3], f"{prefix}_lon": [1, 2, 3]})
    context = inspect(frame)
    assert all(context.get_column(name).semantic.semantic_type not in {"latitude", "longitude"}
               for name in frame.columns)


def test_compact_type_labels_explain_the_same_line_role_confidence():
    rendered = inspect(pd.DataFrame({"item_count": [1, 2, 3, 4]})).to_context()
    assert "role confidence is the percentage shown" in rendered
