import sqlite3
from contextlib import closing

import pandas as pd
import pytest

from oribi import inspect


def test_recommendations_and_warnings(sales_frame):
    context = inspect(sales_frame)
    revenue = next(c for c in context.columns if c.name == "revenue")
    assert {r.operation for r in revenue.recommendations} >= {"SUM", "MEAN", "MEDIAN"}
    assert any(w.code == "negative_measure_values" for w in revenue.warnings)
    assert all(w.code and w.evidence is not None for w in context.warnings)


def test_detects_deterministic_value_mapping():
    frame = pd.DataFrame({"store_code": ["a", "a", "b", "b"], "store_name": ["East", "East", "West", "West"], "amount": [1, 2, 3, 4]})
    context = inspect(frame)
    assert any(r.kind == "functional_dependency" for r in context.relationships)


def test_missing_unique_identifiers_warn_for_missingness_only():
    column = inspect(pd.DataFrame({"account_id": [1, 2, 3, 4, None]})).columns[0]
    assert column.semantic.role == "identifier"
    assert any(w.code == "high_missingness" for w in column.warnings)
    assert not any(w.code == "non_unique_identifier" for w in column.warnings)


def test_null_only_identifiers_do_not_warn_about_duplicates():
    column = inspect(pd.DataFrame({"account_id": [None, None, None]})).columns[0]
    assert any(w.code == "high_missingness" for w in column.warnings)
    assert not any(w.code == "non_unique_identifier" for w in column.warnings)


def test_observed_duplicate_identifiers_still_warn():
    column = inspect(pd.DataFrame({"account_id": [1, 2, 2, 3, None]})).columns[0]
    assert column.semantic.role == "identifier"
    assert any(w.code == "non_unique_identifier" for w in column.warnings)


def test_rate_abbreviations_are_non_additive():
    for name in ("CTR", "ROI", "CAGR"):
        column = inspect(pd.DataFrame({name: [0.02, 0.03, 0.01, 0.04]})).columns[0]
        by_operation = {r.operation: r.disposition for r in column.recommendations}
        assert by_operation["SUM"] == "not_applicable"
        assert by_operation["MEAN"] == "caution"
        assert any(e.code == "name_non_additive_hint" for e in (ev for r in column.recommendations for ev in r.evidence))


def test_rate_abbreviations_are_non_additive_only_as_whole_tokens():
    column = inspect(pd.DataFrame({"ctr_value": [0.02, 0.03, 0.01, 0.04]})).columns[0]
    by_operation = {r.operation: r.disposition for r in column.recommendations}
    assert by_operation["SUM"] == "not_applicable"

    frame = pd.DataFrame({"contract": [0.02, 0.03, 0.01, 0.04]})
    frame.attrs["oribi_measure_additivity"] = {"contract": "additive"}
    column = inspect(frame).columns[0]
    by_operation = {r.operation: r.disposition for r in column.recommendations}
    assert by_operation["SUM"] == "recommended"


def test_additive_control_retains_sum_recommendation():
    column = inspect(pd.DataFrame({"cost": [2.5, 3.7, 4.5, 5.5]})).columns[0]
    by_operation = {r.operation: r.disposition for r in column.recommendations}
    assert by_operation["SUM"] == "recommended"
    assert by_operation["MEAN"] == "recommended"


def test_rate_abbreviations_omit_derived_totals():
    frame = pd.DataFrame({
        "CTR": [0.02, 0.03, 0.01, 0.04],
        "ROI": [0.15, 0.20, 0.10, 0.02],
        "CAGR": [0.03, 0.20, 0.30, 0.10],
        "cost": [2.5, 3.7, 4.5, 5.5],
    })
    metric_names = {metric.name for metric in inspect(frame).metrics}
    assert "total_cost" in metric_names
    assert not {"total_ctr", "total_roi", "total_cagr"} & metric_names


def test_rate_abbreviation_embedded_in_word_stays_additive():
    frame = pd.DataFrame({"production_ctrvalue": [0.02, 0.03, 0.01, 0.04]})
    frame.attrs["oribi_measure_additivity"] = {"production_ctrvalue": "additive"}
    column = inspect(frame).columns[0]
    by_operation = {r.operation: r.disposition for r in column.recommendations}
    assert by_operation["SUM"] == "recommended"
    assert by_operation["MEAN"] == "recommended"


def test_identifier_recommends_count_distinct_and_flags_inappropriate_operations():
    context = inspect(pd.DataFrame({"user_id": ["u1", "u2", "u3", "u4"]}))
    col = context.columns[0]
    assert col.semantic.role == "identifier"

    cd_rec = next((r for r in col.recommendations if r.operation == "COUNT DISTINCT"), None)
    assert cd_rec is not None
    assert cd_rec.disposition == "recommended"
    assert "entity" in cd_rec.rationale.lower() or "entities" in cd_rec.rationale.lower()

    sum_rec = next((r for r in col.recommendations if r.operation == "SUM"), None)
    assert sum_rec is not None
    assert sum_rec.disposition == "not_applicable"
    assert "inappropriate" in sum_rec.rationale.lower()

    mean_rec = next((r for r in col.recommendations if r.operation == "MEAN"), None)
    assert mean_rec is not None
    assert mean_rec.disposition == "not_applicable"
    assert "inappropriate" in mean_rec.rationale.lower()


def test_repeated_identifiers_explain_row_counts_vs_entity_counts():
    context = inspect(pd.DataFrame({"order_id": [101, 101, 102, 102, 103]}))
    col = context.columns[0]
    assert col.semantic.role == "identifier"

    cd_rec = next(r for r in col.recommendations if r.operation == "COUNT DISTINCT")
    assert cd_rec.disposition == "recommended"
    assert "row count" in cd_rec.rationale.lower()
    assert "entity count" in cd_rec.rationale.lower() or "entities" in cd_rec.rationale.lower()

    warning = next(w for w in col.warnings if w.code == "non_unique_identifier")
    combined = f"{warning.implication} {warning.recommendation}".lower()
    assert "row count" in combined
    assert "entity count" in combined or "entities" in combined
    assert "count distinct" in combined


def test_duplicate_rows_warning_explains_measurement_difference():
    context = inspect(pd.DataFrame({"a": [1, 1, 2], "b": ["x", "x", "y"]}))
    warning = next(w for w in context.warnings if w.code == "duplicate_rows")
    combined = f"{warning.implication} {warning.recommendation}".lower()
    assert "row count" in combined
    assert "entity count" in combined
    # Does not claim that duplicate rows always represent invalid data
    assert "may be valid" in combined or "expected" in combined or "grain" in combined


def test_unique_numeric_measures_retain_existing_recommendations_and_starting_points():
    context = inspect(pd.DataFrame({"revenue": [10.5, 20.0, 35.5, 80.0]}))
    col = context.columns[0]
    assert col.semantic.role == "measure"
    assert {r.operation for r in col.recommendations} >= {"SUM", "MEAN", "MEDIAN", "MIN", "MAX"}

    rec_ops = {r.operation for r in col.recommendations if r.disposition == "recommended"}
    assert rec_ops == {"SUM", "MEAN"}

    sum_rec = next(r for r in col.recommendations if r.operation == "SUM")
    assert "starting point" in sum_rec.rationale.lower() or "additive" in sum_rec.rationale.lower()

    mean_rec = next(r for r in col.recommendations if r.operation == "MEAN")
    assert "starting point" in mean_rec.rationale.lower() or "typical" in mean_rec.rationale.lower()


def test_negative_and_skewed_measures_retain_cautions():
    context = inspect(pd.DataFrame({"metric": [1.0, 1.0, 1.0, 1.0, 100.0, -5.0]}))
    col = context.columns[0]
    assert col.semantic.role == "measure"

    skew_warning = next(w for w in col.warnings if w.code == "high_skew")
    assert "median" in skew_warning.recommendation.lower()

    neg_warning = next(w for w in col.warnings if w.code == "negative_measure_values")
    assert "domain" in neg_warning.recommendation.lower() or "meaning" in neg_warning.recommendation.lower()


@pytest.mark.parametrize(("sign", "tail"), [(1, "small values"), (-1, "large values")])
def test_high_skew_warning_describes_the_observed_tail(sign, tail):
    values = [sign * value for value in [-100.0, 20.0, 21.0, 22.0, 23.0, 24.0, 25.0, 26.0]]
    context = inspect(pd.DataFrame({"amount": values}))

    warning = next(w for w in context.warnings if w.code == "high_skew")
    assert tail in warning.implication
    assert warning.severity == "low"
    assert "median" in warning.recommendation.lower()


def test_symmetric_measure_has_no_high_skew_warning():
    context = inspect(pd.DataFrame({"amount": [10.5, 20.5, 30.5, 40.5, 50.5]}))
    assert context.columns[0].semantic.role == "measure"
    assert all(w.code != "high_skew" for w in context.warnings)


def test_categorical_and_dimension_columns_do_not_receive_numeric_aggregations():
    frame = pd.DataFrame({
        "category": pd.Categorical(["A", "B", "A", "C"]),
        "region": ["East", "West", "East", "West"],
    })
    context = inspect(frame)
    for col in context.columns:
        numeric_ops = {"SUM", "MEAN", "MEDIAN", "MIN", "MAX"}
        recommended_ops = {r.operation for r in col.recommendations if r.disposition in {"recommended", "caution", "useful", "valid"}}
        assert not (recommended_ops & numeric_ops)
        assert any("group" in r.operation.lower() or "group" in r.rationale.lower() for r in col.recommendations)


def test_unknown_or_ambiguous_columns_avoid_overconfident_recommendations():
    # A column named like a measure or identifier but with ambiguous / unstructured values
    frame = pd.DataFrame({"ambiguous_metric": ["alpha", "beta", "gamma"]})
    context = inspect(frame)
    col = context.columns[0]
    assert col.semantic.role == "unknown"
    # Semantic role is uncertain, so confident recommendations must be avoided
    assert not any(r.disposition == "recommended" for r in col.recommendations)
    assert not any(r.operation in {"SUM", "MEAN"} for r in col.recommendations)


def test_aggregation_guidance_in_markdown_and_context(sales_frame):
    context = inspect(sales_frame)
    markdown = context.to_markdown()
    compact = context.to_context()

    # Identifiers show recommended COUNT DISTINCT and inappropriate SUM, MEAN
    assert "- Recommended aggregations: COUNT DISTINCT" in markdown
    assert "- Inappropriate aggregations: SUM, MEAN" in markdown
    assert "Aggregations: COUNT DISTINCT" in compact
    assert "Inappropriate aggregations: SUM · MEAN" in compact

    # Measures show recommended SUM, MEAN, useful MEDIAN, and no inappropriate line
    revenue_section = compact.split("\nrevenue\n", 1)[1]
    assert "Aggregations: SUM · MEAN" in revenue_section
    assert "Useful operations: MEDIAN" in revenue_section
    assert "- Useful operations: MEDIAN" in markdown
    assert "Inappropriate aggregations" not in revenue_section

    # Dimensions show recommended GROUP BY
    region_section = compact.split("\nregion\n", 1)[1]
    assert "Aggregations: GROUP BY" in region_section

    # Warnings explain row count vs entity count
    assert "Row counts measure record occurrences rather than unique entities" in markdown


def test_useful_operations_rendered_in_markdown_and_context():
    frame = pd.DataFrame({
        "category": pd.Categorical(["A", "B", "A", "C"]),
    })
    context = inspect(frame)
    col = context.columns[0]
    assert col.semantic.role == "categorical"
    assert any(r.operation == "COUNT DISTINCT" and r.disposition == "useful" for r in col.recommendations)

    markdown = context.to_markdown()
    assert "- Recommended aggregations: GROUP BY" in markdown
    assert "- Useful operations: COUNT DISTINCT" in markdown

    compact = context.to_context()
    cat_section = compact.split("\ncategory\n", 1)[1]
    assert "Aggregations: GROUP BY" in cat_section
    assert "Useful operations: COUNT DISTINCT" in cat_section


def test_aggregation_guidance_preserves_privacy():
    frame = pd.DataFrame({
        "patient_id": [1, 1, 2, 2],
        "diagnosis": pd.Categorical(["HIV", "cancer", "HIV", "cancer"]),
        "charge": [100.0, 250.0, -10.0, 400.0],
    })
    context = inspect(frame)
    secrets = ("HIV", "cancer")

    for exported in (context.to_json(), context.to_markdown(), context.to_context()):
        for secret in secrets:
            assert secret not in exported


def test_grouping_advice_distinguishes_high_cardinality_text_and_categories():
    labels = [f"segment{i:03d}" for i in range(120)] * 3
    frame = pd.DataFrame({"text_segment": labels, "category_segment": pd.Categorical(labels)})
    context = inspect(frame)
    text, category = context.columns
    assert text.semantic.role == "dimension"
    assert any(w.code == "high_cardinality_text" for w in text.warnings)
    assert not any(rec.operation == "GROUP BY" for rec in text.recommendations)
    assert any(w.code == "high_cardinality_category" for w in category.warnings)
    assert next(rec for rec in category.recommendations if rec.operation == "GROUP BY").disposition == "caution"
    for rendered in (context.to_markdown(), context.to_context()):
        assert rendered.count("GROUP BY") == 1
        assert "group only if many small groups are useful" in rendered


@pytest.mark.parametrize("name", ["conversion_rate", "price_per_unit", "profit ratio", "gross_margin (%)"])
def test_non_additive_measures_render_their_restrictions(name):
    context = inspect(pd.DataFrame({name: [0.15, 0.20, 0.25, 0.40]}))
    ops = {rec.operation: rec for rec in context.columns[0].recommendations}
    assert ops["SUM"].disposition == "not_applicable"
    assert ops["MEAN"].disposition == "caution"
    for rendered in (context.to_markdown(), context.to_context(), context.to_context(max_chars=420)):
        assert "Inappropriate aggregations: SUM" in rendered
        assert "check weighting and denominators before averaging" in rendered


@pytest.mark.parametrize(
    "name",
    ["Lagging_Current_Power_Factor", "Leading Current Power Factor", "leadingCurrentPowerFactor"],
)
def test_power_factors_keep_descriptive_mean_without_totals(name):
    frame = pd.DataFrame({
        name: [71.5, 84.3, 99.6, 93.2],
        "Usage_kWh": [12.5, 17.3, 18.2, 21.4],
        "Reactive_Energy_kVarh": [5.1, 4.8, 1.6, 3.5],
    })
    frame.attrs["oribi_measure_additivity"] = {"Usage_kWh": "additive", "Reactive_Energy_kVarh": "additive"}
    context = inspect(frame)
    column = context.get_column(name)
    assert column.semantic.role == "measure"
    ops = {rec.operation: rec for rec in column.recommendations}
    assert ops["SUM"].disposition == "not_applicable"
    assert ops["MEAN"].disposition == "caution"
    assert "describes the observed interval" in ops["MEAN"].rationale
    assert "combined power factor" in ops["MEAN"].rationale
    assert all(name not in metric.columns for metric in context.metrics)

    for energy in ("Usage_kWh", "Reactive_Energy_kVarh"):
        energy_ops = {rec.operation: rec.disposition for rec in context.get_column(energy).recommendations}
        assert energy_ops["SUM"] == "recommended"
        assert any(metric.kind == "measure_total" and metric.columns == (energy,) for metric in context.metrics)

    for rendered in (context.to_markdown(), context.to_context()):
        assert "Inappropriate aggregations: SUM" in rendered
        assert "descriptive interval mean" in rendered
        assert "combined power factor" in rendered


@pytest.mark.parametrize(
    "name", ["unit_price", "unit_cost", "unitPrice", "unitCost", "retail_unit_price_usd", "price_per_unit"]
)
def test_per_unit_measures_get_non_additive_guidance(name):
    context = inspect(pd.DataFrame({name: [1.25, 2.75, 3.1, 4.5]}))
    ops = {rec.operation: rec.disposition for rec in context.get_column(name).recommendations}
    assert ops["SUM"] == "not_applicable"
    assert ops["MEAN"] == "caution"
    assert not any(metric.kind == "measure_total" and name in metric.columns for metric in context.metrics)


@pytest.mark.parametrize(
    ("name", "values"),
    [
        ("units_sold", [12, 7, 15, 20, 7, 17, 14, 11]),
        ("cost_by_unit", [1.25, 2.75, 3.1, 4.5]),
        ("price_unit", [1.25, 2.75, 3.1, 4.5]),
    ],
)
def test_nonmatching_unit_columns_stay_additive(name, values):
    frame = pd.DataFrame({name: values})
    if name == "price_unit":
        frame.attrs["oribi_measure_additivity"] = {name: "additive"}
    context = inspect(frame)
    ops = {rec.operation: rec.disposition for rec in context.get_column(name).recommendations}
    assert ops["SUM"] == "recommended"
    assert ops["MEAN"] == "recommended"
    assert any(metric.kind == "measure_total" and metric.columns == (name,) for metric in context.metrics)


@pytest.mark.parametrize("name", ["account_balance", "accountBalance", "closing_balance", "balances"])
def test_balance_snapshots_get_time_qualified_guidance(name):
    context = inspect(pd.DataFrame({
        "as_of": pd.date_range("2026-01-01", periods=3),
        name: [100.25, 120.25, 150.25],
        "deposit_amount": [10.25, 20.25, 30.25],
    }))
    column = context.get_column(name)
    assert column.semantic.role == "measure"
    ops = {rec.operation: rec for rec in column.recommendations}
    assert ops["SUM"].disposition == "caution"
    assert "across time" in ops["SUM"].rationale
    assert "common as-of time" in ops["SUM"].rationale
    assert ops["MEAN"].disposition == "caution"
    assert any(e.code == "name_balance_snapshot_hint" for e in ops["SUM"].evidence)
    assert not any(metric.kind == "measure_total" and name in metric.columns for metric in context.metrics)

    deposit = context.get_column("deposit_amount")
    assert next(r for r in deposit.recommendations if r.operation == "SUM").disposition == "recommended"
    assert any(m.kind == "measure_total" and m.columns == ("deposit_amount",) for m in context.metrics)
    for rendered in (context.to_markdown(), context.to_context()):
        assert "common as-of time" in rendered


@pytest.mark.parametrize("name", ["balance_change", "rebalancing_amount"])
def test_balance_changes_and_nonmatching_names_stay_additive(name):
    context = inspect(pd.DataFrame({name: [10.25, 20.25, 30.25]}))
    column = context.get_column(name)
    assert next(r for r in column.recommendations if r.operation == "SUM").disposition == "recommended"
    assert any(m.kind == "measure_total" and m.columns == (name,) for m in context.metrics)


@pytest.mark.parametrize(
    "name",
    ["latitude", "longitude", "lat", "lon", "lng", "venue_latitude", "originLongitude", "LATITUDE"],
)
def test_coordinate_columns_are_non_additive_and_signed(name):
    context = inspect(pd.DataFrame({
        name: [-57.2585, -3.6423, 12.2725, 27.727, -179.2607, 143.3492],
        "amount": [10.25, 20.25, 30.25, 40.25, 50.25, 60.25],
    }))
    column = context.get_column(name)
    assert column.semantic.role == "measure"
    ops = {rec.operation: rec for rec in column.recommendations}
    assert ops["SUM"].disposition == "not_applicable"
    assert "no spatial meaning" in ops["SUM"].rationale
    assert ops["MEAN"].disposition == "caution"
    assert any(e.code == "name_coordinate_hint" for e in ops["MEAN"].evidence)
    assert "antimeridian" in ops["MEAN"].rationale
    # Negative coordinates are expected positions, not refunds or adjustments.
    assert all(w.code != "negative_measure_values" for w in column.warnings)
    # Coordinate columns feed no metric; the additive control keeps its total.
    assert all(name not in metric.columns for metric in context.metrics)
    assert any(metric.kind == "measure_total" and metric.columns == ("amount",) for metric in context.metrics)
    for rendered in (context.to_markdown(), context.to_context()):
        assert "Inappropriate aggregations: SUM" in rendered
        assert "unreliable across the antimeridian" in rendered


def test_coordinate_guidance_agrees_across_exports():
    frame = pd.DataFrame({
        "latitude": [-57.2585, -3.6423, 12.2725, 27.727],
        "longitude": [-25.4688, -102.9478, 143.3492, 85.799],
        "magnitude": [4.5, 5.2, 6.1, 3.9],
    })
    frame.attrs["oribi_measure_additivity"] = {"magnitude": "additive"}
    context = inspect(frame)
    for name in ("latitude", "longitude"):
        column = context.get_column(name)
        ops = {rec.operation: rec.disposition for rec in column.recommendations}
        assert ops["SUM"] == "not_applicable"
        assert ops["MEAN"] == "caution"
        assert all(w.code != "negative_measure_values" for w in column.warnings)
    exported = {column["name"]: column for column in context.to_dict()["columns"]}
    for name in ("latitude", "longitude"):
        dispositions = {rec["operation"]: rec["disposition"] for rec in exported[name]["recommendations"]}
        assert dispositions["SUM"] == "not_applicable"
        assert dispositions["MEAN"] == "caution"
    assert any(metric.kind == "measure_total" and metric.columns == ("magnitude",) for metric in context.metrics)
    for rendered in (context.to_markdown(), context.to_context()):
        assert "Inappropriate aggregations: SUM" in rendered


def test_degree_labelled_coordinate_pair_preserves_additive_measures():
    context = inspect(pd.DataFrame({
        "station_latitude_degrees": [-35.25, 0.0, None, 48.5, -12.75, 15.5],
        "stationLonDeg": [-122.25, -118.5, -125.75, -119.5, -120.25, -121.25],
        "quantity": [3, 11, 4, 20, 8, 19],
        "net_amount": [10.25, 20.25, -3.5, 40.25, 50.5, 60.5],
    }))
    for name in ("station_latitude_degrees", "stationLonDeg"):
        column = context.get_column(name)
        assert column.semantic.role == "measure"
        assert next(rec.disposition for rec in column.recommendations if rec.operation == "SUM") == "not_applicable"
        assert all(warning.code != "negative_measure_values" for warning in column.warnings)
        assert all(name not in metric.columns for metric in context.metrics)

    latitude = context.get_column("station_latitude_degrees")
    assert latitude.statistics.minimum == -35.25
    assert latitude.statistics.zero_count == latitude.statistics.missing_count == 1
    assert any(metric.kind == "measure_total" and metric.columns == ("quantity",) for metric in context.metrics)
    amount = context.get_column("net_amount")
    assert any(warning.code == "negative_measure_values" for warning in amount.warnings)
    assert any(metric.kind == "measure_total" and metric.columns == ("net_amount",) for metric in context.metrics)


def test_only_degree_suffixes_after_coordinate_names_qualify():
    frame = pd.DataFrame({
        "longitude_degree": [-122.25, -118.5, -125.75, -119.5],
        "rotation_degrees": [-45.25, 10.5, 9.75, 23.5],
        "longitude_cost_degrees": [-20.25, 40.5, 9.75, 13.5],
    })
    frame.attrs["oribi_measure_additivity"] = {"rotation_degrees": "additive"}
    context = inspect(frame)
    axis = context.get_column("longitude_degree")
    assert next(rec.disposition for rec in axis.recommendations if rec.operation == "SUM") == "not_applicable"
    for name in ("rotation_degrees", "longitude_cost_degrees"):
        column = context.get_column(name)
        assert next(rec.disposition for rec in column.recommendations if rec.operation == "SUM") == "recommended"
        assert any(warning.code == "negative_measure_values" for warning in column.warnings)


@pytest.mark.parametrize(
    "name",
    ["delta_lat", "diff_lon", "error_latitude", "offset_lon_deg", "residual_lat", "std_lon", "speed_latitude"],
)
def test_qualified_coordinate_names_are_not_treated_as_positions(name):
    frame = pd.DataFrame({
        name: [-1.5, -0.5, 0.75, 1.25],
        "latitude": [-33.86, 12.5, 48.85, -12.04],
    })
    frame.attrs["oribi_measure_additivity"] = {name: "additive"}
    context = inspect(frame)
    column = context.get_column(name)
    ops = {rec.operation: rec for rec in column.recommendations}
    assert column.semantic.role == "measure"
    assert column.semantic.semantic_type is None
    assert column.additivity == "additive"
    assert ops["SUM"].disposition == "recommended"
    assert ops["MEAN"].disposition == "recommended"
    assert all(e.code != "name_coordinate_hint" for rec in column.recommendations for e in rec.evidence)
    assert "antimeridian" not in ops["MEAN"].rationale
    assert any(w.code == "negative_measure_values" for w in column.warnings)
    assert any(metric.kind == "measure_total" and metric.columns == (name,) for metric in context.metrics)

    control = context.get_column("latitude")
    control_ops = {rec.operation: rec for rec in control.recommendations}
    assert control.additivity == "non_additive"
    assert control_ops["SUM"].disposition == "not_applicable"
    assert any(e.code == "name_coordinate_hint" for e in control_ops["MEAN"].evidence)
    assert all(w.code != "negative_measure_values" for w in control.warnings)
    assert all("latitude" not in metric.columns for metric in context.metrics)


def test_qualified_coordinate_without_additivity_declaration_stays_uncertain_and_signed():
    context = inspect(pd.DataFrame({"delta_lat": [-1.5, -0.5, 0.75, 1.25]}))
    column = context.get_column("delta_lat")
    ops = {rec.operation: rec for rec in column.recommendations}
    assert column.semantic.role == "measure"
    assert column.semantic.semantic_type is None
    assert column.additivity == "uncertain"
    assert ops["SUM"].disposition == "caution"
    assert ops["MEAN"].disposition == "caution"
    assert all(e.code != "name_coordinate_hint" for rec in column.recommendations for e in rec.evidence)
    assert "antimeridian" not in ops["MEAN"].rationale
    assert any(w.code == "negative_measure_values" for w in column.warnings)
    assert all("delta_lat" not in metric.columns for metric in context.metrics)


@pytest.mark.parametrize(
    "name",
    [
        "avg_lat", "average_lon", "mean_latitude", "medianLat", "min_lng", "minimum_latitude",
        "max_longitude", "maximum_lon_deg", "station_avg_lat", "p95_lat", "95th_percentile_lon",
    ],
)
def test_summaries_of_coordinates_have_no_negative_warning(name):
    context = inspect(pd.DataFrame({"site": list("abcd"), name: [-33.86, 12.5, 48.85, -12.04]}))
    column = context.get_column(name)
    assert column.semantic.role == "measure"
    assert column.additivity == "non_additive"
    assert all(w.code != "negative_measure_values" for w in column.warnings)
    assert all(name not in metric.columns for metric in context.metrics)


@pytest.mark.parametrize("name", ["avg_delta_lat", "mean_error_lon", "max_speed_latitude", "avg_rate_lat"])
def test_summaries_of_qualified_coordinates_keep_negative_warning(name):
    column = inspect(pd.DataFrame({name: [-1.5, -0.5, 0.75, 1.25]})).get_column(name)
    assert column.semantic.role == "measure"
    assert any(w.code == "negative_measure_values" for w in column.warnings)


def test_declared_opaque_coordinates_get_coordinate_guidance_without_negative_warning():
    frame = pd.DataFrame({
        "y": [-33.86, 12.5, 48.85, -12.04],
        "x": [-122.42, 151.21, 2.35, -77.04],
        "adjustment_amount": [-15.0, 20.0, 35.0, -5.0],
    })
    frame.attrs["oribi_semantic_types"] = {"y": "latitude", "x": "longitude"}
    context = inspect(frame)
    for name, expected_type in (("y", "latitude"), ("x", "longitude")):
        column = context.get_column(name)
        ops = {rec.operation: rec for rec in column.recommendations}
        assert column.semantic.role == "measure"
        assert column.semantic.semantic_type == expected_type
        assert column.additivity == "non_additive"
        assert ops["SUM"].disposition == "not_applicable"
        assert "no spatial meaning" in ops["SUM"].rationale
        assert ops["MEAN"].disposition == "caution"
        assert "antimeridian" in ops["MEAN"].rationale
        evidence_codes = {e.code for e in ops["MEAN"].evidence}
        assert {"semantic_type_declared", "semantic_type_axis_range"} <= evidence_codes
        assert "name_coordinate_hint" not in evidence_codes
        assert all(w.code != "negative_measure_values" for w in column.warnings)
        assert all(name not in metric.columns for metric in context.metrics)

    control = context.get_column("adjustment_amount")
    assert any(w.code == "negative_measure_values" for w in control.warnings)
    assert any(metric.kind == "measure_total" and metric.columns == ("adjustment_amount",) for metric in context.metrics)

    exported = {col["name"]: col for col in context.to_dict()["columns"]}
    for name in ("y", "x"):
        assert exported[name]["additivity"] == "non_additive"
        assert all(w["code"] != "negative_measure_values" for w in exported[name]["warnings"])
    for rendered in (context.to_markdown(), context.to_context()):
        assert "Inappropriate aggregations: SUM" in rendered
        assert "unreliable across the antimeridian" in rendered


def test_declared_latitude_takes_precedence_over_rate_name():
    frame = pd.DataFrame({"rate_lat": [-33.86, 12.5, 48.85, -12.04]})
    control = inspect(frame).get_column("rate_lat")
    rate_mean = next(rec for rec in control.recommendations if rec.operation == "MEAN")
    assert control.semantic.semantic_type is None
    assert "denominators" in rate_mean.rationale
    assert any(e.code == "name_non_additive_hint" for e in rate_mean.evidence)
    assert any(w.code == "negative_measure_values" for w in control.warnings)

    frame.attrs["oribi_semantic_types"] = {"rate_lat": "latitude"}
    column = inspect(frame).get_column("rate_lat")
    ops = {rec.operation: rec for rec in column.recommendations}
    assert column.semantic.semantic_type == "latitude"
    assert column.additivity == "non_additive"
    assert ops["SUM"].disposition == "not_applicable"
    assert "no spatial meaning" in ops["SUM"].rationale
    assert "antimeridian" in ops["MEAN"].rationale
    assert "denominators" not in ops["MEAN"].rationale
    evidence_codes = {e.code for e in ops["MEAN"].evidence}
    assert {"semantic_type_declared", "semantic_type_axis_range"} <= evidence_codes
    assert "name_non_additive_hint" not in evidence_codes
    assert all(w.code != "negative_measure_values" for w in column.warnings)


def test_rejected_opaque_coordinate_declaration_keeps_negative_warning():
    frame = pd.DataFrame({"y": [-95.0, 12.5, 48.85, -12.04]})
    frame.attrs["oribi_semantic_types"] = {"y": "latitude"}
    context = inspect(frame)
    column = context.get_column("y")
    ops = {rec.operation: rec for rec in column.recommendations}
    assert column.semantic.semantic_type is None
    assert column.additivity == "uncertain"
    assert ops["SUM"].disposition == "caution"
    assert ops["MEAN"].disposition == "caution"
    assert "antimeridian" not in ops["MEAN"].rationale
    assert any(w.code == "negative_measure_values" for w in column.warnings)


@pytest.mark.parametrize(
    "name",
    [
        "Temperature(°C)",
        "Dew point temperature(°C)",
        "temperature",
        "air_temperature",
        "surfaceTemperatures",
        "temperatureF",
        "temperature_celsius",
        "temperature_deg_c",
        "TEMPERATURE_K",
    ],
)
def test_temperature_readings_are_non_additive_and_signed(name):
    context = inspect(pd.DataFrame({
        name: [-5.2, -5.5, -6.0, -6.2],
        "amount": [10.25, 20.25, -3.5, 40.25],
    }))
    column = context.get_column(name)
    assert column.semantic.role == "measure"
    ops = {rec.operation: rec for rec in column.recommendations}
    assert ops["SUM"].disposition == "not_applicable"
    assert ops["MEAN"].disposition == "recommended"
    assert any(e.code == "name_temperature_hint" for e in ops["MEAN"].evidence)
    assert {"MEDIAN", "MIN", "MAX"} <= set(ops)
    # Readings below zero are expected, not refunds or adjustments.
    assert all(w.code != "negative_measure_values" for w in column.warnings)
    assert all(name not in metric.columns for metric in context.metrics)

    # An additive amount with a negative adjustment keeps its total and warning.
    amount = context.get_column("amount")
    by_operation = {rec.operation: rec.disposition for rec in amount.recommendations}
    assert by_operation["SUM"] == "recommended"
    assert any(w.code == "negative_measure_values" for w in amount.warnings)
    assert any(metric.kind == "measure_total" and metric.columns == ("amount",) for metric in context.metrics)
    for rendered in (context.to_markdown(), context.to_context()):
        assert "Inappropriate aggregations: SUM" in rendered


def test_average_temperature_keeps_derived_measure_guidance_without_negative_caution():
    column = inspect(pd.DataFrame({"average_temperature_c": [-5.2, -5.5, -6.0, -6.2]})).columns[0]
    by_operation = {rec.operation: rec.disposition for rec in column.recommendations}
    assert by_operation["SUM"] == "not_applicable"
    assert by_operation["MEAN"] == "caution"
    assert all(w.code != "negative_measure_values" for w in column.warnings)


@pytest.mark.parametrize(
    "name",
    ["temperature_surcharge", "temperature_control_cost", "temp_sales", "template_cost", "c", "amount_c"],
)
def test_temperature_like_names_do_not_trigger_temperature_guidance(name):
    frame = pd.DataFrame({name: [1.5, -2.5, 3.5, 4.5]})
    if name == "c":
        frame.attrs["oribi_measure_additivity"] = {name: "additive"}
    column = inspect(frame).columns[0]
    by_operation = {rec.operation: rec.disposition for rec in column.recommendations}
    assert by_operation["SUM"] == "recommended"
    assert by_operation["MEAN"] == "recommended"
    assert any(w.code == "negative_measure_values" for w in column.warnings)


@pytest.mark.parametrize("name", ["platelet_count", "late_fee", "translate_x"])
def test_coordinate_substrings_do_not_trigger_coordinate_guidance(name):
    frame = pd.DataFrame({name: [1.5, 2.5, 3.5, 4.5]})
    if name != "late_fee":
        frame.attrs["oribi_measure_additivity"] = {name: "additive"}
    column = inspect(frame).columns[0]
    by_operation = {r.operation: r.disposition for r in column.recommendations}
    assert by_operation["SUM"] == "recommended"
    assert by_operation["MEAN"] == "recommended"


def test_pipeline_renders_composite_grain_and_measure_conditions():
    rows = 36
    frame = pd.DataFrame({
        "account_id": [i // 6 for i in range(rows)],
        "day": list(pd.date_range("2025-01-01", periods=6)) * (rows // 6),
        "revenue": pd.Series([10 + 13 * i for i in range(rows - 1)] + [None], dtype="Int64"),
        "amount_band_v2": [1 + (i // 4) % 3 for i in range(rows)],
    })
    context = inspect(frame)
    assert set(context.grain.columns) == {"account_id", "day"}
    assert "Likely grain:" in context.summary()
    revenue, band = context.columns[2:]
    assert revenue.semantic.role == "measure"
    relationship = next(rel for rel in revenue.relationships if rel.kind == "measure_at_grain")
    assert set(relationship.related_columns) == {"account_id", "day"}
    assert band.semantic.role == "dimension"
    assert {rec.operation for rec in band.recommendations} == {"GROUP BY"}
    for rendered in (context.to_markdown(), context.to_context()):
        assert "SUM only for additive quantities" in rendered
        assert "MEAN for roughly symmetric values" in rendered
        assert "Aggregations: GROUP BY" in rendered or "Recommended aggregations: GROUP BY" in rendered


@pytest.mark.parametrize("values", [[], [None], [2.0]])
def test_report_pipeline_accepts_empty_and_single_row_numeric_frames(values):
    context = inspect(pd.DataFrame({"conversion_rate": pd.Series(values, dtype="Float64")}))
    assert context.profile.row_count == len(values)
    assert context.summary()
    if not values or values[0] is None:
        assert not context.columns[0].recommendations
    for rendered in (context.to_markdown(), context.to_context()):
        assert "Aggregations: SUM" not in rendered and "Recommended aggregations: SUM" not in rendered


@pytest.mark.parametrize("infinite", [float("inf"), float("-inf")])
def test_infinite_measure_values_are_flagged_on_measure_and_total(infinite):
    frame = pd.DataFrame({"revenue": [10.0, 20.0, infinite, 30.0]})
    context = inspect(frame)
    column = context.get_column("revenue")
    metric = next(m for m in context.metrics if m.name == "total_revenue")

    warning = next(w for w in column.warnings if w.code == "non_finite_measure_values")
    assert warning in context.warnings
    assert warning.evidence[0].details["non_finite_count"] == 1
    assert any("non-finite values" in caveat for caveat in metric.caveats)
    assert column.statistics.mean == 20.0
    assert column.statistics.missing_count == 0
    with closing(sqlite3.connect(":memory:")) as db:
        frame.to_sql("dataset", db, index=False)
        assert db.execute(f"SELECT {metric.sql} FROM dataset").fetchone()[0] == infinite


@pytest.mark.parametrize("infinite", [float("inf"), float("-inf")])
def test_compact_report_keeps_non_finite_warnings_with_metric_sql(infinite):
    frame = pd.DataFrame({
        "order_id": list(range(1, 7)),
        "revenue": [10.0, 20.0, infinite, 30.0, None, None],
        "quantity": [1, 2, 3, 4, 5, 6],
    })
    context = inspect(frame)
    names = ("total_revenue", "average_order_value")
    caveat_by_metric = {
        metric.name: next(c for c in metric.caveats if "contains non-finite values" in c)
        for metric in context.metrics if metric.name in names
    }
    assert caveat_by_metric.keys() == set(names)
    for budget in [*range(100, 1601, 100), 8000]:
        lines = context.to_context(max_chars=budget).splitlines()
        for name, caveat in caveat_by_metric.items():
            matching = [line for line in lines if line.startswith(f"- {name} ")]
            if matching or budget == 8000:
                assert len(matching) == 1 and caveat in matching[0]
        if budget == 8000:
            quantity_line = next(line for line in lines if line.startswith("- total_quantity "))
            assert "non-finite" not in quantity_line


def test_finite_measure_with_nulls_has_no_non_finite_caveat():
    context = inspect(pd.DataFrame({"revenue": [10.0, 20.0, None, 30.0]}))
    column = context.get_column("revenue")
    metric = next(m for m in context.metrics if m.name == "total_revenue")

    assert column.statistics.missing_count == 1
    assert all(w.code != "non_finite_measure_values" for w in context.warnings)
    assert all("non-finite" not in caveat for caveat in metric.caveats)


@pytest.mark.parametrize("name", ["max_mean_lat", "station_min_lat", "tripMinLon", "bbox_min_lon", "se_lat", "n_lat"])
def test_position_names_keep_coordinate_guidance(name):
    frame = pd.DataFrame({name: [-33.86, 12.5, 48.85, -12.04]})
    frame.attrs["oribi_measure_additivity"] = {name: "additive"}
    context = inspect(frame)
    column = context.get_column(name)
    ops = {rec.operation: rec for rec in column.recommendations}
    assert column.additivity == "non_additive"
    assert ops["SUM"].disposition == "not_applicable"
    assert any(e.code == "name_coordinate_hint" for e in ops["MEAN"].evidence)
    assert all(w.code != "negative_measure_values" for w in column.warnings)
    assert all(name not in metric.columns for metric in context.metrics)
