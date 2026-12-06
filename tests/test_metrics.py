import json
import math
import sqlite3
from datetime import date
from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

from oribi import MetricDefinition, ProfileOptions, RelationshipContext, inspect
from oribi.reasoning.metrics import _sql_col, infer_metrics


def _metric(context, name):
    return next(metric for metric in context.metrics if metric.name == name)


def test_orders_dataset_infers_common_analytical_metrics():
    frame = pd.DataFrame(
        {
            "order_id": [101, 102, 103, 104, 105, 106],
            "customer_id": ["c1", "c1", "c2", "c2", "c3", "c4"],
            "revenue": [25.0, 40.0, 30.0, 50.0, 15.0, 60.0],
            "order_date": pd.to_datetime(
                [
                    "2026-01-01",
                    "2026-01-02",
                    "2026-01-03",
                    "2026-01-04",
                    "2026-01-05",
                    "2026-01-06",
                ]
            ),
        }
    )
    context = inspect(frame)
    by_name = {metric.name: metric for metric in context.metrics}

    assert {
        "order_count",
        "customer_count",
        "total_revenue",
        "average_order_value",
        "revenue_per_customer",
        "orders_per_customer",
    } <= set(by_name)

    order_count = by_name["order_count"]
    assert isinstance(order_count, MetricDefinition)
    assert order_count.kind == "entity_count"
    assert order_count.sql == "COUNT(DISTINCT order_id)"
    assert order_count.columns == ("order_id",)
    assert 0.5 < order_count.confidence <= 0.98
    assert order_count.evidence

    aov = by_name["average_order_value"]
    assert aov.kind == "measure_per_entity"
    assert aov.sql == "SUM(revenue) / NULLIF(COUNT(DISTINCT order_id), 0)"
    assert aov.columns == ("revenue", "order_id")
    assert 0.5 < aov.confidence <= 0.98
    assert any(e.code == "additive_measure_and_entity" for e in aov.evidence)

    rpc = by_name["revenue_per_customer"]
    assert rpc.kind == "measure_per_entity"
    assert rpc.sql == "SUM(revenue) / NULLIF(COUNT(DISTINCT customer_id), 0)"
    assert rpc.columns == ("revenue", "customer_id")
    assert any(e.code == "repeated_entity_observations" for e in rpc.evidence)

    opc = by_name["orders_per_customer"]
    assert opc.kind == "entity_ratio"
    assert opc.sql == "1.0 * COUNT(DISTINCT order_id) / NULLIF(COUNT(DISTINCT customer_id), 0)"
    assert opc.columns == ("order_id", "customer_id")
    assert any(e.code == "one_to_many_entity_hierarchy" for e in opc.evidence)


def test_order_items_grain_uses_distinct_order_count_for_average_order_value():
    frame = pd.DataFrame(
        {
            "order_id": [101, 101, 102, 102, 103, 103],
            "product_id": [1, 2, 1, 3, 2, 3],
            "customer_id": ["c1", "c1", "c1", "c1", "c2", "c2"],
            "revenue": [20.0, 30.0, 15.0, 25.0, 40.0, 10.0],
            "quantity": [1, 2, 3, 4, 5, 2],
        }
    )
    context = inspect(frame)
    aov = _metric(context, "average_order_value")
    assert aov.sql == "SUM(revenue) / NULLIF(COUNT(DISTINCT order_id), 0)"
    assert any(e.code == "repeated_entity_observations" for e in aov.evidence)

    rpu = _metric(context, "revenue_per_unit")
    assert rpu.kind == "measure_ratio"
    assert rpu.sql == "SUM(revenue) / NULLIF(SUM(quantity), 0)"
    assert rpu.columns == ("revenue", "quantity")


_OLIST_ORDER_IDS = [
    "order_01", "order_01", "order_02", "order_02", "order_03", "order_03",
    "order_04", "order_04", "order_05", "order_05", "order_06", "order_06",
]  # fmt: skip
_OLIST_PRICES = [49.9, 49.9, 21.33, 21.33, 24.89, 24.89, 18.99, 18.99, 78.0, 78.0, 8.99, 44.9]
_OLIST_FREIGHT = [13.37, 13.37, 15.1, 15.1, 17.63, 17.63, 7.78, 7.78, 8.9, 8.9, 32.57, 7.16]


def _assert_no_generic_order_value(context):
    names = {metric.name for metric in context.metrics}
    labels = {metric.label for metric in context.metrics}
    assert "average_order_value" not in names
    assert "Average order value" not in labels
    assert all(m["name"] != "average_order_value" for m in context.to_dict()["metrics"])
    assert "average_order_value" not in context.to_context(max_chars=20000)


@pytest.mark.parametrize("measure", ["freight_value", "shipping_amount", "postage_charge"])
def test_freight_only_value_is_named_per_order_not_average_order_value(measure):
    # Olist order items (CC BY-NC-SA 4.0); order IDs replaced by local labels.
    frame = pd.DataFrame({"order_id": _OLIST_ORDER_IDS, measure: _OLIST_FREIGHT})
    context = inspect(frame)

    _assert_no_generic_order_value(context)
    metric = _metric(context, f"{measure}_per_order")
    assert metric.kind == "measure_per_entity"
    assert metric.label == f"{measure.replace('_', ' ').capitalize()} per order"
    assert metric.sql == f"SUM({measure}) / NULLIF(COUNT(DISTINCT order_id), 0)"
    expected = frame.groupby("order_id")[measure].sum().mean()
    assert _eval_sql(frame, metric.sql) == pytest.approx(expected)
    assert round(expected, 2) == 27.55
    assert f"{measure}_per_order" in context.to_context(max_chars=20000)


@pytest.mark.parametrize("measure", ["refund_amount", "refunds_total"])
def test_refund_only_metrics_keep_component_names_and_totals(measure):
    frame = pd.DataFrame({"order_id": [101, 102, 103], measure: [0.0, 10.0, 15.0]})
    context = inspect(frame)
    _assert_no_generic_order_value(context)
    metric = _metric(context, f"{measure}_per_order")
    assert metric.kind == "measure_per_entity"
    assert metric.label == f"{measure.replace('_', ' ').capitalize()} per order"
    assert metric.sql == f"SUM({measure}) / NULLIF(COUNT(DISTINCT order_id), 0)"
    assert _eval_sql(frame, metric.sql) == pytest.approx(25 / 3)
    assert _eval_sql(frame, _metric(context, f"total_{measure}").sql) == 25
    assert f"{measure}_per_order" in context.to_context(max_chars=20000)


@pytest.mark.parametrize("include_refunds", [False, True])
def test_revenue_keeps_average_order_value_with_or_without_refunds(include_refunds):
    frame = pd.DataFrame({"order_id": [101, 102, 103], "revenue": [100.0, 120.0, 150.0]})
    if include_refunds:
        frame["refund_amount"] = [0.0, 10.0, 15.0]
    context = inspect(frame)
    metric = _metric(context, "average_order_value")
    assert metric.columns == ("revenue", "order_id")
    assert metric.sql == "SUM(revenue) / NULLIF(COUNT(DISTINCT order_id), 0)"
    assert _eval_sql(frame, metric.sql) == pytest.approx(370 / 3)
    if include_refunds:
        assert _metric(context, "refund_amount_per_order").columns == ("refund_amount", "order_id")
        assert _eval_sql(frame, _metric(context, "total_refund_amount").sql) == 25


def test_price_plus_freight_items_keep_component_specific_per_order_metrics():
    frame = pd.DataFrame(
        {
            "order_id": _OLIST_ORDER_IDS,
            "price": _OLIST_PRICES,
            "freight_value": _OLIST_FREIGHT,
        }
    )
    context = inspect(frame)

    _assert_no_generic_order_value(context)
    by_order = frame.groupby("order_id")[["price", "freight_value"]].sum().mean()
    freight = _metric(context, "freight_value_per_order")
    assert freight.label == "Freight value per order"
    assert _eval_sql(frame, freight.sql) == pytest.approx(by_order["freight_value"])
    price = _metric(context, "price_per_order")
    assert _eval_sql(frame, price.sql) == pytest.approx(by_order["price"])
    payload = {m["name"] for m in context.to_dict()["metrics"]}
    assert {"freight_value_per_order", "price_per_order"} <= payload


def test_explicit_order_revenue_keeps_average_order_value_beside_freight():
    frame = pd.DataFrame(
        {
            "order_id": _OLIST_ORDER_IDS,
            "freight_value": _OLIST_FREIGHT,
            "order_revenue": [p + f for p, f in zip(_OLIST_PRICES, _OLIST_FREIGHT, strict=True)],
        }
    )
    context = inspect(frame)

    aov = _metric(context, "average_order_value")
    assert aov.label == "Average order value"
    assert aov.columns == ("order_revenue", "order_id")
    assert aov.sql == "SUM(order_revenue) / NULLIF(COUNT(DISTINCT order_id), 0)"
    expected = frame.groupby("order_id")["order_revenue"].sum().mean()
    assert _eval_sql(frame, aov.sql) == pytest.approx(expected)
    assert any(m["name"] == "average_order_value" for m in context.to_dict()["metrics"])
    assert "average_order_value" in context.to_context(max_chars=20000)
    assert _metric(context, "freight_value_per_order").label == "Freight value per order"


def test_integer_measure_division_avoids_integer_truncation_in_sql():
    frame = pd.DataFrame(
        {
            "order_id": [1, 2, 3, 4],
            "revenue": pd.Series([10, 20, 35, 80], dtype="int64"),
            "profit": pd.Series([2, 5, 10, 25], dtype="int64"),
        }
    )
    context = inspect(frame)
    aov = _metric(context, "average_order_value")
    assert aov.sql == "SUM(1.0 * revenue) / NULLIF(COUNT(DISTINCT order_id), 0)"
    assert _eval_sql(frame, aov.sql) == pytest.approx(36.25)

    margin = _metric(context, "profit_margin")
    assert margin.kind == "measure_ratio"
    assert margin.sql == "1.0 * SUM(profit) / NULLIF(SUM(revenue), 0)"
    assert margin.columns == ("profit", "revenue")


@pytest.mark.parametrize(
    "name", ["conversion_rate", "price_per_unit", "profit_ratio", "gross_margin (%)"]
)
def test_non_additive_measures_do_not_generate_sum_based_metrics(name):
    frame = pd.DataFrame(
        {
            "order_id": [1, 2, 3, 4],
            name: [0.15, 0.20, 0.25, 0.40],
        }
    )
    context = inspect(frame)
    assert [m.name for m in context.metrics] == ["order_count"]


@pytest.mark.parametrize(
    "frame",
    [
        pd.DataFrame({"order_id": pd.Series(dtype="int64"), "revenue": pd.Series(dtype="float64")}),
        pd.DataFrame({"order_id": [None, None, None], "revenue": [None, None, None]}),
        pd.DataFrame({"order_id": [1], "revenue": [25.0]}),
        pd.DataFrame({"order_id": ["same"] * 6, "revenue": [10.0] * 6}),
    ],
)
def test_empty_null_single_row_and_constant_frames_emit_no_metrics(frame):
    assert inspect(frame).metrics == ()


def test_conservative_guardrails_skip_low_diversity_ids_dimensions_and_row_keys():
    frame = pd.DataFrame(
        {
            "row_id": list(range(40)),
            "status_id": [1, 2] * 20,
            "region": ["east", "west"] * 20,
            "revenue": [10.0 + float(i) for i in range(40)],
        }
    )
    context = inspect(frame)
    names = {m.name for m in context.metrics}
    assert "row_count" in names
    assert "total_revenue" in names
    assert "status_count" not in names
    assert "revenue_per_row" not in names
    assert "revenue_per_region" not in names
    assert "revenue_per_status" not in names


def test_arbitrary_unique_key_without_name_hint_skips_speculative_per_entity_metric():
    frame = pd.DataFrame(
        {
            "K": [f"k{i}" for i in range(20)],
            "M": [float(i % 7) + 1.0 for i in range(20)],
        }
    )
    context = inspect(frame)
    names = {m.name for m in context.metrics}
    assert "m_per_k" not in names


def test_metric_caveats_reflect_measure_warnings_and_duplicate_rows():
    frame = pd.DataFrame(
        {
            "order_id": [1, 2, 3, 4, 4],
            "customer_id": ["c1", "c1", "c2", "c3", "c3"],
            "revenue": [10.0, -5.0, 20.0, 1000.0, 1000.0],
        }
    )
    context = inspect(frame)
    order_count = _metric(context, "order_count")
    assert not any("duplicate rows" in caveat.lower() for caveat in order_count.caveats)

    aov = _metric(context, "average_order_value")
    combined_caveats = " ".join(aov.caveats).lower()
    assert "negative values" in combined_caveats
    assert "duplicate rows" in combined_caveats


def test_camelcase_and_special_column_names_quote_sql_and_render_safely():
    frame = pd.DataFrame(
        {
            "orderId": [1, 2, 3, 4],
            "customerId": ["c1", "c1", "c2", "c3"],
            "gross revenue ($)": [10.0, 20.0, 30.0, 40.0],
            "totalSales": [12.0, 24.0, 36.0, 48.0],
        }
    )
    context = inspect(frame)
    by_name = {m.name: m for m in context.metrics}
    assert "order_count" in by_name
    assert "customer_count" in by_name
    assert "total_sales" in by_name
    assert "total_total_sales" not in by_name
    assert by_name["total_gross_revenue"].sql == 'SUM("gross revenue ($)")'
    assert (
        by_name["average_order_value"].sql
        == 'SUM("gross revenue ($)") / NULLIF(COUNT(DISTINCT orderId), 0)'
    )


def test_metrics_serialize_privately_and_render_in_markdown_and_compact_context():
    frame = pd.DataFrame(
        {
            "order_id": [1, 2, 3, 4],
            "patient_id": ["p1", "p1", "p2", "p3"],
            "diagnosis": pd.Categorical(["HIV", "cancer", "HIV", "cancer"]),
            "charge": [100.0, 250.0, 150.0, 400.0],
        }
    )
    context = inspect(frame)
    payload = context.to_dict()
    assert payload["schema_version"] == "2"
    assert isinstance(payload["metrics"], list)
    assert any(item["name"] == "order_count" for item in payload["metrics"])

    encoded = context.to_json()
    assert json.loads(encoded) == payload
    assert "HIV" not in encoded
    assert "cancer" not in encoded

    markdown = context.to_markdown()
    assert "## Analytical metrics" in markdown
    assert "COUNT(DISTINCT order_id)" in markdown
    assert "SUM(charge) / NULLIF(COUNT(DISTINCT order_id), 0)" in markdown
    assert "HIV" not in markdown

    compact = context.to_context()
    assert "METRICS" in compact
    assert compact.index("CARDINALITY") < compact.index("METRICS") < compact.index("COLUMNS")
    assert "average_order_value" in compact
    assert "HIV" not in compact

    tight = context.to_context(max_chars=250)
    assert len(tight) <= 250
    assert tight.endswith("[Context truncated.]")


def test_metrics_are_deterministic_across_column_order_and_bounded_on_wide_frames():
    frame = pd.DataFrame(
        {
            "order_id": [1, 2, 3, 4, 5, 6],
            "customer_id": ["c1", "c1", "c2", "c2", "c3", "c4"],
            "revenue": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
        }
    )
    reordered = frame[["revenue", "customer_id", "order_id"]]
    assert inspect(frame).metrics == inspect(reordered).metrics

    wide_data = {
        "order_id": list(range(30)),
        "customer_id": [f"c{i // 2}" for i in range(30)],
        "revenue": [float(i + 10) for i in range(30)],
        **{f"entity_{i}_id": [f"e{j}_{i}" for j in range(30)] for i in range(12)},
        **{f"amount_{i}": [float(j + i + 1) for j in range(30)] for i in range(12)},
    }
    wide_context = inspect(pd.DataFrame(wide_data))
    assert len(wide_context.metrics) <= 20
    assert any(m.name == "average_order_value" for m in wide_context.metrics)


def _eval_sql(frame: pd.DataFrame, sql: str) -> float:
    query = sql if sql.lstrip().upper().startswith(("WITH ", "SELECT ")) else f"SELECT {sql} FROM dataset"
    with sqlite3.connect(":memory:") as conn:
        frame.to_sql("dataset", conn, index=False, if_exists="replace")
        row = conn.execute(query).fetchone()
        assert row is not None and row[0] is not None
        return float(row[0])


@pytest.mark.parametrize(("column", "blocked", "available"), [
    ("revenue", {"revenue_per_unit", "profit_margin"}, set()),
    ("quantity", {"revenue_per_unit"}, {"profit_margin"}),
    ("profit", {"profit_margin"}, {"revenue_per_unit"}),
])
@pytest.mark.parametrize("infinite", [float("inf"), float("-inf")])
def test_nonfinite_measure_inputs_block_only_affected_ratios(column, blocked, available, infinite):
    frame = pd.DataFrame({
        "order_id": [1, 2, 3, 4],
        "revenue": [10.5, 20.5, 30.5, 50.5],
        "profit": [3.0, 5.0, 7.0, 8.0],
        "quantity": [2.0, 5.0, 6.0, 7.0],
    })
    finite = {metric.name: metric for metric in inspect(frame).metrics}
    for metric_name in blocked:
        assert _eval_sql(frame, finite[metric_name].sql) > 0

    frame.loc[2, column] = infinite
    for metric_name in blocked:
        assert _eval_sql(frame, finite[metric_name].sql) in (0.0, infinite)
    result = inspect(frame)
    metrics = {metric.name: metric for metric in result.metrics}
    assert blocked.isdisjoint(metrics)
    assert available <= metrics.keys()
    for metric_name in available:
        assert math.isfinite(_eval_sql(frame, metrics[metric_name].sql))
    total = metrics[f"total_{column}"]
    assert _eval_sql(frame, total.sql) == infinite
    assert any("non-finite values" in caveat for caveat in total.caveats)


def test_decimal_measure_ratio_avoids_integer_division():
    frame = pd.DataFrame({
        "order_id": [1, 2],
        "revenue": pd.Series([Decimal("1.00"), Decimal("2.00")], dtype=object),
    })
    metric = _metric(inspect(frame), "average_order_value")
    # SQLite can store whole values as integers in a NUMERIC column.
    assert _eval_sql(frame.assign(revenue=[1, 2]), metric.sql) == 1.5


@pytest.mark.parametrize(("revenue", "profit"), [(100.0, None), (None, 40.0)])
@pytest.mark.parametrize("index_name", [None, "order_id"])
def test_metrics_withhold_sums_with_an_incomplete_determinant(revenue, profit, index_name):
    frame = pd.DataFrame({
        "order_id": pd.Series([1, 1, 2, 2, None], dtype="Int64"),
        "revenue": [20.0, 20.0, 30.0, 30.0, revenue],
        "profit": [2.0, 2.0, 9.0, 9.0, profit],
    })
    frame.index.name = index_name
    context = inspect(frame)
    ambiguous = "revenue" if revenue is not None else "profit"
    covered = "profit" if ambiguous == "revenue" else "revenue"

    assert all(ambiguous not in metric.columns for metric in context.metrics)
    assert _eval_sql(frame, _metric(context, f"total_{covered}").sql) == (
        11.0 if covered == "profit" else 50.0
    )


@pytest.mark.parametrize("include_empty_row", [False, True])
def test_deduplicated_metrics_only_require_keys_for_observed_measures(include_empty_row):
    frame = pd.DataFrame({
        "order_id": pd.Series([1, 1, 2, 2, None], dtype="Int64"),
        "revenue": [20.0, 20.0, 30.0, 30.0, None],
        "profit": [2.0, 2.0, 9.0, 9.0, None],
    })
    if not include_empty_row:
        frame = frame.iloc[:-1]
    context = inspect(frame)

    assert _eval_sql(frame, _metric(context, "total_revenue").sql) == 50.0
    assert _eval_sql(frame, _metric(context, "average_order_value").sql) == 25.0
    assert _eval_sql(frame, _metric(context, "profit_margin").sql) == pytest.approx(11.0 / 50.0)


def test_complete_determinant_can_replace_incomplete_determinant():
    frame = pd.DataFrame({
        "order_id": pd.Series([1, 1, 2, 2, None], dtype="Int64"),
        "invoice_id": [11, 11, 12, 12, 13],
        "revenue": [20.0, 20.0, 30.0, 30.0, 100.0],
    })
    total = _metric(inspect(frame), "total_revenue")

    assert "GROUP BY invoice_id" in total.sql
    assert _eval_sql(frame, total.sql) == 150.0


def test_missing_entity_key_does_not_withhold_line_item_sum():
    frame = pd.DataFrame({
        "order_id": pd.Series([1, 1, 2, 2, None], dtype="Int64"),
        "revenue": [20.0, 21.0, 30.0, 31.0, 100.0],
    })
    total = _metric(inspect(frame), "total_revenue")

    assert _eval_sql(frame, total.sql) == 202.0


def test_deduplicated_total_declares_grouping_column_dependencies():
    frame = pd.DataFrame(
        {
            "order_id": [1, 1, 2, 2],
            "revenue": [10.0, 10.0, 20.0, 20.0],
            "quantity": [1, 2, 3, 4],
        }
    )
    context = inspect(frame)
    total_rev = _metric(context, "total_revenue")

    assert total_rev.columns == ("revenue", "order_id")
    assert "GROUP BY order_id" in total_rev.sql
    projected = frame[list(total_rev.columns)]
    assert _eval_sql(projected, total_rev.sql) == 30.0

    payload = next(m for m in context.to_dict()["metrics"] if m["name"] == "total_revenue")
    assert payload["columns"] == ["revenue", "order_id"]

    # Control: a plain SUM total still advertises only its measure.
    total_qty = _metric(context, "total_quantity")
    assert total_qty.sql == "SUM(quantity)"
    assert total_qty.columns == ("quantity",)
    assert _eval_sql(frame[list(total_qty.columns)], total_qty.sql) == 10.0
    qty_payload = next(m for m in context.to_dict()["metrics"] if m["name"] == "total_quantity")
    assert qty_payload["columns"] == ["quantity"]


def test_deduplicated_metrics_declare_grouping_column_dependencies():
    """A deduplicated metric must advertise every column its SQL groups by.

    Consumers may project exactly ``MetricDefinition.columns`` before running
    the SQL. The per-entity and ratio builders used to advertise only the
    measure (and entity) columns while their SQL also read the determinant,
    so such a projection failed with ``no such column: order_id``.
    """
    frame = pd.DataFrame(
        {
            "order_id": [1, 1, 2, 2, 3, 3],
            "customer_id": ["a", "a", "a", "a", "b", "b"],
            "revenue": [10.0, 10.0, 20.0, 20.0, 30.0, 30.0],
            "profit": [2.0, 2.0, 6.0, 6.0, 12.0, 12.0],
            "quantity": [1, 2, 3, 4, 5, 6],
        }
    )
    context = inspect(frame)

    # Shared determinant: both sides deduplicate at order_id grain.
    margin = _metric(context, "profit_margin")
    assert margin.columns == ("profit", "revenue", "order_id")
    assert "GROUP BY order_id" in margin.sql
    assert _eval_sql(frame[list(margin.columns)], margin.sql) == pytest.approx(20.0 / 60.0)
    assert _eval_sql(frame, margin.sql) == pytest.approx(20.0 / 60.0)

    # Shared determinant, with a distinct-entity divisor.
    rpc = _metric(context, "revenue_per_customer")
    assert rpc.columns == ("revenue", "customer_id", "order_id")
    assert _eval_sql(frame[list(rpc.columns)], rpc.sql) == pytest.approx(30.0)
    assert _eval_sql(frame, rpc.sql) == pytest.approx(30.0)

    # One-sided determinant: only the numerator is deduplicated.
    rpu = _metric(context, "revenue_per_unit")
    assert rpu.columns == ("revenue", "quantity", "order_id")
    assert _eval_sql(frame[list(rpu.columns)], rpu.sql) == pytest.approx(60.0 / 21.0)
    assert _eval_sql(frame, rpu.sql) == pytest.approx(60.0 / 21.0)

    payload = {metric["name"]: metric for metric in context.to_dict()["metrics"]}
    assert payload["profit_margin"]["columns"] == ["profit", "revenue", "order_id"]
    assert payload["revenue_per_customer"]["columns"] == [
        "revenue",
        "customer_id",
        "order_id",
    ]
    assert payload["revenue_per_unit"]["columns"] == ["revenue", "quantity", "order_id"]
    for metric in context.metrics:
        assert len(metric.columns) == len(set(metric.columns)), metric.name


def test_plain_measure_ratio_declares_only_its_measures():
    """Control: without deduplication a ratio still advertises just its measures."""
    frame = pd.DataFrame(
        {
            "order_id": [1, 2, 3],
            "revenue": [10.0, 20.0, 30.0],
            "profit": [2.0, 6.0, 12.0],
        }
    )
    margin = _metric(inspect(frame), "profit_margin")

    assert margin.columns == ("profit", "revenue")
    assert "GROUP BY" not in margin.sql
    assert _eval_sql(frame[list(margin.columns)], margin.sql) == pytest.approx(20.0 / 60.0)


def test_average_order_value_excludes_rows_missing_entity_id():
    frame = pd.DataFrame(
        {
            "order_id": [1, 2, None],
            "revenue": [10.0, 20.0, 300.0],
        }
    )
    context = inspect(frame)
    aov = _metric(context, "average_order_value")
    assert aov.sql == (
        "SUM(CASE WHEN order_id IS NOT NULL THEN revenue END) "
        "/ NULLIF(COUNT(DISTINCT order_id), 0)"
    )
    assert _eval_sql(frame, aov.sql) == 15.0
    assert any(
        "order_id" in caveat and "revenue" in caveat and "excluded" in caveat.lower()
        for caveat in aov.caveats
    ), aov.caveats

    total = _metric(context, "total_revenue")
    assert _eval_sql(frame, total.sql) == 330.0


def test_integer_measure_with_null_entity_id_preserves_fractional_result():
    frame = pd.DataFrame(
        {
            "order_id": pd.Series([1, 2, None], dtype="Int64"),
            "revenue": pd.Series([10, 20, 300], dtype="int64"),
        }
    )
    context = inspect(frame)
    aov = _metric(context, "average_order_value")
    assert aov.sql == (
        "SUM(CASE WHEN order_id IS NOT NULL THEN 1.0 * revenue END) "
        "/ NULLIF(COUNT(DISTINCT order_id), 0)"
    )
    assert _eval_sql(frame, aov.sql) == 15.0


def test_complete_entity_ids_preserve_existing_aov_sql():
    frame = pd.DataFrame(
        {
            "order_id": [1, 2],
            "revenue": [10.0, 20.0],
        }
    )
    context = inspect(frame)
    aov = _metric(context, "average_order_value")
    assert aov.sql == "SUM(revenue) / NULLIF(COUNT(DISTINCT order_id), 0)"
    assert _eval_sql(frame, aov.sql) == 15.0
    assert not any(
        "order_id" in caveat and "revenue" in caveat and "excluded" in caveat.lower()
        for caveat in aov.caveats
    )


def test_average_order_value_discloses_orders_without_an_observed_amount():
    frame = pd.DataFrame(
        {
            "order_id": [1, 2, 3, 4, 5, 6],
            "order_payment_amount": [38.71, 141.46, 179.12, 72.20, 28.62, None],
        }
    )
    context = inspect(frame)
    aov = _metric(context, "average_order_value")
    caveat = (
        "The denominator counts all distinct order_id values, including 1 "
        "with no observed order_payment_amount on their rows."
    )

    assert aov.sql == "SUM(order_payment_amount) / NULLIF(COUNT(DISTINCT order_id), 0)"
    assert _eval_sql(frame, aov.sql) == pytest.approx(76.685)
    assert caveat in aov.caveats
    assert caveat in context.to_markdown()
    assert caveat in context.to_context()


@pytest.mark.parametrize("last_amount", [None, 0.0])
def test_average_order_value_coverage_uses_distinct_orders_when_rows_repeat(last_amount):
    frame = pd.DataFrame(
        {
            "line_id": list(range(8)),
            "order_id": [1, 1, 2, 2, 3, 3, 4, 4],
            "order_payment_amount": [10.0, 10.0, 20.0, None, 30.0, 30.0, last_amount, None],
        }
    )
    aov = _metric(inspect(frame), "average_order_value")

    assert "GROUP BY order_id" in aov.sql
    assert _eval_sql(frame, aov.sql) == pytest.approx(15.0)
    coverage_caveats = [c for c in aov.caveats if "denominator" in c]
    if last_amount is None:
        assert coverage_caveats == [
            "The denominator counts all distinct order_id values, including 1 "
            "with no observed order_payment_amount on their rows."
        ]
    else:
        assert coverage_caveats == []


@pytest.mark.parametrize(
    "options",
    [ProfileOptions(max_exact_rows=3), ProfileOptions(max_relationship_columns=0)],
)
def test_average_order_value_omits_unmeasured_denominator_coverage(options):
    frame = pd.DataFrame(
        {"order_id": [1, 2, 3, 4], "order_payment_amount": [10.0, 20.0, 30.0, None]}
    )

    aov = _metric(inspect(frame, options=options), "average_order_value")

    assert _eval_sql(frame, aov.sql) == pytest.approx(15.0)
    assert all("denominator" not in caveat for caveat in aov.caveats)


def test_repeated_order_totals_across_line_items_deduplicate_aov_total_and_ratios():
    frame = pd.DataFrame(
        {
            "order_id": [101, 101, 102, 102, 103, 103],
            "product_id": [1, 2, 1, 3, 2, 3],
            "customer_id": ["c1", "c1", "c1", "c1", "c2", "c2"],
            "revenue": [50.0, 50.0, 40.0, 40.0, 60.0, 60.0],
            "quantity": [1, 2, 3, 4, 5, 2],
        }
    )
    context = inspect(frame)

    aov = _metric(context, "average_order_value")
    assert aov.sql != "SUM(revenue) / NULLIF(COUNT(DISTINCT order_id), 0)"
    assert "GROUP BY order_id" in aov.sql
    assert any(e.code == "measure_constant_per_entity" for e in aov.evidence)
    assert any("double-counting" in c.lower() for c in aov.caveats)
    assert _eval_sql(frame, aov.sql) == pytest.approx(50.0)

    total_rev = _metric(context, "total_revenue")
    assert total_rev.sql != "SUM(revenue)"
    assert _eval_sql(frame, total_rev.sql) == pytest.approx(150.0)

    rpc = _metric(context, "revenue_per_customer")
    assert _eval_sql(frame, rpc.sql) == pytest.approx(75.0)

    rpu = _metric(context, "revenue_per_unit")
    assert _eval_sql(frame, rpu.sql) == pytest.approx(150.0 / 17.0)

    total_qty = _metric(context, "total_quantity")
    assert total_qty.sql == "SUM(quantity)"
    assert _eval_sql(frame, total_qty.sql) == pytest.approx(17.0)

    opc = _metric(context, "orders_per_customer")
    assert opc.sql == "1.0 * COUNT(DISTINCT order_id) / NULLIF(COUNT(DISTINCT customer_id), 0)"
    assert _eval_sql(frame, opc.sql) == pytest.approx(1.5)


@pytest.mark.parametrize("index_name", ["row", "order_id", "customer_id"])
@pytest.mark.parametrize("multiindex", [False, True])
def test_metric_grain_ignores_colliding_index_names(index_name, multiindex):
    frame = pd.DataFrame({
        "order_id": [1, 1, 2, 2, 3, 3],
        "customer_id": ["a", "a", "a", "a", "b", "b"],
        "revenue": [10.0, 10.0, 20.0, 20.0, 30.0, 30.0],
    })
    labels = [3, 1, 3, 1, 3, 1]
    if multiindex:
        frame.index = pd.MultiIndex.from_arrays(
            [labels, ["batch"] * len(frame)], names=[index_name, index_name]
        )
    else:
        frame.index = pd.Index(labels, name=index_name)
    original = frame.copy(deep=True)
    # Exercise metric-grain facts without the relationship scan providing them.
    options = ProfileOptions(max_relationships=0)
    control = inspect(
        frame.rename_axis([f"index_{i}" for i in range(frame.index.nlevels)]), options=options
    )

    context = inspect(frame, options=options)

    assert context.profile.index.names == tuple(frame.index.names)
    assert context.metrics == control.metrics
    assert _eval_sql(frame, _metric(context, "total_revenue").sql) == 60.0
    assert _eval_sql(frame, _metric(context, "average_order_value").sql) == 20.0
    assert _eval_sql(frame, _metric(context, "revenue_per_customer").sql) == 30.0
    pd.testing.assert_frame_equal(frame, original)


@pytest.mark.parametrize(
    "options", [ProfileOptions(max_relationship_columns=1), None], ids=["explicit", "default"],
)
def test_unhashable_metadata_does_not_displace_metric_grain(options):
    # An incomplete pair keeps the exact mapping scan from supplying the same grain fact.
    rows = pd.DataFrame({
        "entity_id": ["e1", "e1", "e2", "e2", "e3", "e3", "e3"],
        "amount": [10.0, 10.0, 20.0, 20.0, 30.0, 30.0, None],
    })
    metadata = pd.Series([[1], "[1]", [2], "[2]", [3], "[3]", "extra"], dtype=object)
    limit = (options or ProfileOptions()).max_relationship_columns
    metadata_columns = {f"a_metadata_{i}": metadata for i in range(limit)}
    context = inspect(rows.assign(**metadata_columns), options=options)

    total = _metric(context, "total_amount")
    assert _eval_sql(rows, total.sql) == pytest.approx(60.0), total.sql
    assert all(not metadata_columns.keys() & metric.columns for metric in context.metrics)


def test_repeated_integer_order_totals_and_coarser_customer_grain_measures():
    frame = pd.DataFrame(
        {
            "customer_id": ["c1", "c1", "c1", "c1", "c2", "c2", "c2", "c2"],
            "order_id": [101, 101, 102, 102, 103, 103, 104, 104],
            "revenue": pd.Series([50, 50, 40, 40, 60, 60, 70, 70], dtype="int64"),
            "customer_ltv": [100.0, 100.0, 100.0, 100.0, 200.0, 200.0, 200.0, 200.0],
        }
    )
    context = inspect(frame)

    aov = _metric(context, "average_order_value")
    assert "SUM(1.0 * measure_value)" in aov.sql
    assert _eval_sql(frame, aov.sql) == pytest.approx(55.0)

    total_ltv = _metric(context, "total_customer_ltv")
    assert "GROUP BY customer_id" in total_ltv.sql
    assert _eval_sql(frame, total_ltv.sql) == pytest.approx(300.0)

    ltv_per_order = _metric(context, "customer_ltv_per_order")
    assert "GROUP BY customer_id" in ltv_per_order.sql
    assert any("customer_id grain rather than order_id grain" in c for c in ltv_per_order.caveats)
    assert _eval_sql(frame, ltv_per_order.sql) == pytest.approx(75.0)


@pytest.mark.parametrize("index_name", [None, "order_id", "customer_id"])
def test_entity_ratio_with_multi_parent_child_uses_per_parent_deduplicated_sql(index_name):
    # 60 orders across 10 customers (3 line items per order); order_id=0 belongs to both c0 and c1.
    customer_ids = [f"c{i % 10}" for i in range(60) for _ in range(3)]
    order_ids = [i for i in range(60) for _ in range(3)]
    customer_ids[2] = "c1"
    frame = pd.DataFrame({"customer_id": customer_ids, "order_id": order_ids})
    frame.index.name = index_name

    context = inspect(frame)
    opc = _metric(context, "orders_per_customer")
    assert opc.sql != "1.0 * COUNT(DISTINCT order_id) / NULLIF(COUNT(DISTINCT customer_id), 0)"
    assert "GROUP BY customer_id" in opc.sql
    assert any(e.code == "multi_parent_entity_relationship" for e in opc.evidence)
    assert any("multiple customer_id parents" in c for c in opc.caveats)
    # 60 distinct orders across 10 customers, with order 0 shared between c0 and c1 -> 61 / 10 = 6.1.
    assert _eval_sql(frame, opc.sql) == pytest.approx(6.1)


def test_many_to_many_entities_do_not_emit_misleading_entity_ratio():
    frame = pd.DataFrame(
        {
            "parent_id": ["p1", "p1", "p2", "p2", "p3", "p3"],
            "child_id": ["c1", "c2", "c1", "c3", "c4", "c5"],
        }
    )
    context = inspect(frame)
    assert not any(m.kind == "entity_ratio" for m in context.metrics)


def test_infer_metrics_guards_one_to_many_when_child_belongs_to_multiple_parents_or_missing_parent():
    base_frame = pd.DataFrame(
        {
            "parent_id": ["p1", "p1", "p2", "p2", "p3", "p3"],
            "child_id": ["c1", "c2", "c1", "c3", "c4", "c5"],
        }
    )
    base_ctx = inspect(base_frame)

    multi_parent_rel = (
        RelationshipContext(
            source_column="parent_id",
            target_column="child_id",
            kind="one_to_many",
            coverage=0.80,
            confidence=0.82,
            violation_count=1,
            affected_groups=1,
        ),
    )
    multi_metrics = infer_metrics(
        base_ctx.columns,
        relationships=multi_parent_rel,
        row_count=len(base_frame),
    )
    ratio = next(m for m in multi_metrics if m.name == "childs_per_parent")
    assert ratio.sql != "1.0 * COUNT(DISTINCT child_id) / NULLIF(COUNT(DISTINCT parent_id), 0)"
    assert "GROUP BY parent_id" in ratio.sql
    assert any(e.code == "multi_parent_entity_relationship" for e in ratio.evidence)
    # p1: {c1, c2}=2, p2: {c1, c3}=2, p3: {c4, c5}=2 -> average = 2.0 (not 5/3 = 1.67).
    assert _eval_sql(base_frame, ratio.sql) == pytest.approx(2.0)

    missing_parent_frame = pd.DataFrame(
        {
            "parent_id": ["p1", "p1", "p2", "p2", None],
            "child_id": ["c1", "c2", "c3", "c4", "c5"],
        }
    )
    missing_ctx = inspect(missing_parent_frame)
    missing_rel = (
        RelationshipContext(
            source_column="parent_id",
            target_column="child_id",
            kind="one_to_many",
            coverage=0.80,
            confidence=0.85,
            missing_pair_count=1,
        ),
    )
    missing_metrics = infer_metrics(
        missing_ctx.columns,
        relationships=missing_rel,
        row_count=len(missing_parent_frame),
    )
    missing_ratio = next(m for m in missing_metrics if m.name == "childs_per_parent")
    assert "CASE WHEN parent_id IS NOT NULL THEN child_id END" in missing_ratio.sql
    assert any("missing parent_id" in c.lower() for c in missing_ratio.caveats)
    assert _eval_sql(missing_parent_frame, missing_ratio.sql) == pytest.approx(2.0)


_PLAIN_ENTITY_RATIO_SQL = "1.0 * COUNT(DISTINCT child_id) / NULLIF(COUNT(DISTINCT parent_id), 0)"
_FILTERED_ENTITY_RATIO_SQL = (
    "1.0 * COUNT(DISTINCT CASE WHEN parent_id IS NOT NULL THEN child_id END) / "
    "NULLIF(COUNT(DISTINCT parent_id), 0)"
)


@pytest.mark.parametrize(
    ("parent_ids", "child_ids", "expected_sql", "expects_missing_parent_caveat"),
    [
        pytest.param(
            [1, 1, 1, 1, 2, 2, 2, 2, 2],
            [11, 11, 12, 12, 21, 21, 22, 22, None],
            _PLAIN_ENTITY_RATIO_SQL,
            False,
            id="child-only-null",
        ),
        pytest.param(
            [1, 1, 1, 1, 2, 2, 2, 2, None],
            [11, 11, 12, 12, 21, 21, 22, 22, 22],
            _FILTERED_ENTITY_RATIO_SQL,
            True,
            id="parent-only-null",
        ),
        pytest.param(
            [1, 1, 1, 1, 2, 2, 2, 2],
            [11, 11, 12, 12, 21, 21, 22, 22],
            _PLAIN_ENTITY_RATIO_SQL,
            False,
            id="complete-pairs",
        ),
    ],
)
def test_entity_ratio_missing_parent_caveat_requires_a_missing_parent(
    parent_ids, child_ids, expected_sql, expects_missing_parent_caveat
):
    # #227: a missing child ID used to trigger the missing-parent caveat and filtered numerator.
    frame = pd.DataFrame({"parent_id": parent_ids, "child_id": child_ids})
    metric = next(m for m in inspect(frame).metrics if m.kind == "entity_ratio")

    assert metric.sql == expected_sql
    has_caveat = any("Rows missing parent_id" in caveat for caveat in metric.caveats)
    assert has_caveat is expects_missing_parent_caveat
    assert _eval_sql(frame, metric.sql) == pytest.approx(2.0)


def test_sql_keywords_used_as_metric_columns_are_quoted():
    df = pd.DataFrame(
        {
            "order_id": [1, 2, 3, 4],
            "select": [11.5, 25.5, 40.5, 51.5],
        }
    )
    metric = next(m for m in inspect(df).metrics if m.name == "total_select")
    assert metric.sql == 'SUM("select")'
    assert _eval_sql(df, metric.sql) == pytest.approx(129.0)


def test_sql_keywords_case_insensitive_quoting():
    for col_name in ("SELECT", "Select", "where", "GROUP"):
        df = pd.DataFrame(
            {
                "id": [1, 2, 3, 4],
                col_name: [10.0, 20.0, 30.0, 40.0],
            }
        )
        ctx = inspect(df)
        metric = next(m for m in ctx.metrics if m.columns == (col_name,))
        assert metric.sql == f'SUM("{col_name}")'
        assert _eval_sql(df, metric.sql) == pytest.approx(100.0)


def test_sql_col_formatting_with_keywords_and_identifiers():
    assert _sql_col("order_id") == "order_id"
    assert _sql_col("revenue") == "revenue"
    assert _sql_col("select") == '"select"'
    assert _sql_col("SELECT") == '"SELECT"'
    assert _sql_col("Select") == '"Select"'
    assert _sql_col("where") == '"where"'
    assert _sql_col("group") == '"group"'
    assert _sql_col("order") == '"order"'
    assert _sql_col("col with space") == '"col with space"'
    assert _sql_col('col"quote') == '"col""quote"'


def test_metric_sql_preserves_a_trailing_newline_in_column_names():
    name = "amount\n"
    frame = pd.DataFrame({name: [1.5, 2.5], "amount": [10.0, 20.0]})
    assert _eval_sql(frame, f"SUM({_sql_col(name)})") == 4.0


def test_compact_context_preserves_newline_in_quoted_metric_identifier():
    df = pd.DataFrame(
        {
            "order_id": [1, 2, 3],
            "net\namount": [1.0, 2.0, 4.5],
            "net amount": [10.0, 20.5, 31.0],
        }
    )
    context = inspect(df)
    metric = next(m for m in context.metrics if m.columns == ("net\namount",))

    assert metric.sql == 'SUM("net\namount")'

    compact = context.to_context(max_chars=5000)
    rendered = f"- {metric.name} ({metric.confidence:.0%} confidence): {metric.sql}"
    assert rendered in compact
    assert rendered.replace("\n", " ") not in compact


def _repeated_order_revenue_frame():
    return pd.DataFrame(
        {
            "order_id": [1, 1, 2, 2],
            "line_id": [1, 2, 3, 4],
            "revenue": [20.0, 20.0, 30.0, 30.0],
        }
    )


def test_compact_context_never_shows_dedup_sql_without_its_caveat():
    context = inspect(_repeated_order_revenue_frame())

    for budget in range(100, 5001, 25):
        report = context.to_context(max_chars=budget)
        assert len(report) <= budget
        if "- total_revenue" in report:
            assert "coincidental" in report, budget


def test_compact_context_keeps_both_sql_and_caveat_with_room():
    report = inspect(_repeated_order_revenue_frame()).to_context(max_chars=5000)

    assert "- total_revenue" in report
    assert "coincidental" in report
    assert "[Context truncated.]" not in report


def test_metric_caveats_stay_in_structured_output():
    payload = inspect(_repeated_order_revenue_frame()).to_dict()
    total = next(m for m in payload["metrics"] if m["name"] == "total_revenue")

    assert any("coincidental" in caveat for caveat in total["caveats"])


@pytest.mark.parametrize("options", [
    ProfileOptions(max_exact_rows=2),
    ProfileOptions(max_relationship_columns=0),
    ProfileOptions(max_relationship_columns=1),
])
def test_compact_context_keeps_skipped_grain_checks_with_sql(options):
    context = inspect(pd.DataFrame({
        "order_id": [1, 1, 2, 2],
        "profit": [2.1, 2.1, 3.1, 3.1],
        "revenue": [10.1, 10.1, 20.2, 20.2],
    }), options=options)
    total = _metric(context, "total_revenue")
    assert total.sql == "SUM(revenue)"
    assert "not checked" not in total.caveats[0]  # Duplicate-row warning precedes it.
    unchecked = next(c for c in total.caveats if "not checked" in c or "disjoint observation" in c)
    before = context.to_dict()
    displayed_in_truncated = False
    omitted_in_truncated = False

    for budget in [*range(100, 2001, 25), 8000]:
        report = context.to_context(max_chars=budget)
        assert len(report) <= budget
        lines = [line for line in report.splitlines() if line.startswith("- total_revenue ")]
        if lines:
            assert total.sql in lines[0]
            assert unchecked in lines[0], budget
            displayed_in_truncated |= "[Context truncated.]" in report
        else:
            omitted_in_truncated |= "[Context truncated.]" in report
        if budget == 8000:
            assert lines
            assert "[Context truncated.]" not in report

    assert displayed_in_truncated and omitted_in_truncated
    assert context.to_dict() == before


def test_compact_context_completed_scan_keeps_plain_sum_without_skip_caveat():
    context = inspect(pd.DataFrame({
        "order_id": [1, 1, 2, 2],
        "revenue": [10.1, 11.2, 20.3, 21.4],
    }))
    total = _metric(context, "total_revenue")
    assert total.sql == "SUM(revenue)"
    assert any("confirm that each row represents a disjoint observation" in c for c in total.caveats)
    report = context.to_context()
    line = next(line for line in report.splitlines() if line.startswith("- total_revenue "))
    assert total.sql in line
    assert "Caveat:" in line


def test_compact_context_preserves_newline_in_quoted_metric_identifier_under_budget():
    df = pd.DataFrame(
        {
            "order_id": [1, 2, 3],
            "net\namount": [1.0, 2.0, 4.5],
            "net amount": [10.0, 20.5, 31.0],
        }
    )
    context = inspect(df)
    metric = next(m for m in context.metrics if m.columns == ("net\namount",))

    assert metric.sql == 'SUM("net\namount")'

    # Orçamento apertado que ainda cabe a linha da métrica: identificador com \n preservado.
    compact = context.to_context(max_chars=2000)
    rendered = f"- {metric.name} ({metric.confidence:.0%} confidence): {metric.sql}"
    assert rendered in compact
    assert rendered.replace("\n", " ") not in compact
    assert len(compact) <= 2000



def test_compact_context_preserves_escaped_double_quote_in_metric_identifier():
    df = pd.DataFrame(
        {
            "order_id": [1, 2, 3],
            'col"quote': [1.0, 2.0, 3.0],
        }
    )
    context = inspect(df)
    metric = next(m for m in context.metrics if m.columns == ('col"quote',))
    assert metric.sql == 'SUM("col""quote")'
    compact = context.to_context(max_chars=5000)
    rendered = f"- {metric.name} ({metric.confidence:.0%} confidence): {metric.sql}"
    assert rendered in compact
    assert 'SUM("col""quote")' in compact
    assert len(compact) <= 5000


def test_skipped_metric_grain_scan_discloses_unverified_sums_and_preserves_controls():
    df = pd.DataFrame(
        {
            "line_id": [1, 2, 3, 4],
            "order_id": [1, 1, 2, 2],
            "revenue": [10.0, 10.0, 20.0, 20.0],
        }
    )

    for completed_options in (
        ProfileOptions(),
        ProfileOptions(max_exact_rows=4),
        ProfileOptions(max_exact_rows=4, max_relationships=0),
        ProfileOptions(max_relationship_columns=2),
    ):
        completed = inspect(df, options=completed_options)
        assert completed.profile.duplicate_row_count == 0
        total = _metric(completed, "total_revenue")
        aov = _metric(completed, "average_order_value")
        assert total.columns == ("revenue", "order_id")
        assert _eval_sql(df, total.sql) == pytest.approx(30.0)
        assert _eval_sql(df, aov.sql) == pytest.approx(15.0)
        assert any("deduplicates" in c for c in total.caveats)
        assert not any("not checked" in c for c in total.caveats)
        assert any("deduplicates" in c for c in aov.caveats)
        assert not any("not checked" in c for c in aov.caveats)

    baseline_schema_keys = set(inspect(df).to_dict()["metrics"][0].keys())

    row_limited = inspect(df, options=ProfileOptions(max_exact_rows=3))
    assert row_limited.profile.duplicate_row_count == 0
    assert row_limited.profile.exact_row_limit_exceeded is True
    row_total = _metric(row_limited, "total_revenue")
    row_aov = _metric(row_limited, "average_order_value")
    assert row_total.sql == "SUM(revenue)"
    assert row_total.columns == ("revenue",)
    assert _eval_sql(df, row_total.sql) == pytest.approx(60.0)
    assert row_aov.sql == "SUM(revenue) / NULLIF(COUNT(DISTINCT order_id), 0)"
    assert row_aov.columns == ("revenue", "order_id")
    assert _eval_sql(df, row_aov.sql) == pytest.approx(30.0)
    assert any(
        "not checked for repeated higher-grain values" in c and "max_exact_rows" in c
        for c in row_total.caveats
    ), row_total.caveats
    assert any(
        "not checked for repeated higher-grain values" in c and "max_exact_rows" in c
        for c in row_aov.caveats
    ), row_aov.caveats
    assert _metric(row_limited, "line_count").caveats == ()
    assert _metric(row_limited, "order_count").caveats == ()

    row_dict = row_limited.to_dict()
    assert row_dict["schema_version"] == "2"
    row_total_dict = next(m for m in row_dict["metrics"] if m["name"] == "total_revenue")
    assert set(row_total_dict.keys()) == baseline_schema_keys
    assert any("max_exact_rows" in c for c in row_total_dict["caveats"])
    assert "not checked for repeated higher-grain values" in row_limited.to_markdown()
    assert "not checked for repeated higher-grain values" in row_limited.to_context()

    col_zero = inspect(df, options=ProfileOptions(max_relationship_columns=0))
    assert col_zero.profile.duplicate_row_count == 0
    assert col_zero.profile.exact_row_limit_exceeded is False
    zero_total = _metric(col_zero, "total_revenue")
    zero_aov = _metric(col_zero, "average_order_value")
    assert zero_total.sql == "SUM(revenue)"
    assert zero_total.columns == ("revenue",)
    assert _eval_sql(df, zero_total.sql) == pytest.approx(60.0)
    assert zero_aov.sql == "SUM(revenue) / NULLIF(COUNT(DISTINCT order_id), 0)"
    assert _eval_sql(df, zero_aov.sql) == pytest.approx(30.0)
    assert any(
        "not checked for repeated higher-grain values" in c
        and "max_relationship_columns is 0" in c
        for c in zero_total.caveats
    ), zero_total.caveats
    assert any(
        "not checked for repeated higher-grain values" in c
        and "max_relationship_columns is 0" in c
        for c in zero_aov.caveats
    ), zero_aov.caveats
    assert _metric(col_zero, "line_count").caveats == ()
    assert _metric(col_zero, "order_count").caveats == ()


def test_completed_negative_and_unique_identifier_controls_emit_no_skipped_caveat():
    for values, expected_sum in (
        ([10.0, 15.0, 20.0, 25.0], 70.0),
        ([10.0, 20.0, 10.0, 20.0], 60.0),
    ):
        additive_df = pd.DataFrame(
            {
                "line_id": [1, 2, 3, 4],
                "order_id": [1, 1, 2, 2],
                "revenue": values,
            }
        )
        completed_neg = inspect(additive_df)
        assert completed_neg.profile.duplicate_row_count == 0
        neg_total = _metric(completed_neg, "total_revenue")
        neg_aov = _metric(completed_neg, "average_order_value")
        assert neg_total.sql == "SUM(revenue)"
        assert _eval_sql(additive_df, neg_total.sql) == pytest.approx(expected_sum)
        assert neg_total.caveats == ()
        assert neg_aov.caveats == ()

        assert _metric(completed_neg, "total_revenue").caveats == ()
        direct_metrics = infer_metrics(completed_neg.columns, row_count=len(additive_df), grain=completed_neg.grain)
        assert next(m for m in direct_metrics if m.name == "total_revenue").caveats == ()

    unique_ids_df = pd.DataFrame(
        {
            "line_id": [1, 2, 3, 4],
            "order_id": [101, 102, 103, 104],
            "revenue": [10.0, 10.0, 20.0, 20.0],
        }
    )
    for bounded in (
        ProfileOptions(max_exact_rows=3),
        ProfileOptions(max_relationship_columns=0),
        ProfileOptions(max_relationship_columns=1),
    ):
        unique_ctx = inspect(unique_ids_df, options=bounded)
        assert _metric(unique_ctx, "total_revenue").caveats == ()
        assert _metric(unique_ctx, "average_order_value").caveats == ()


def test_partial_column_limit_and_unsupported_identifiers_disclose_only_affected_measures():
    truncated_id_df = pd.DataFrame(
        {
            "line_id": [1, 2, 3, 4],
            "order_id": [1, 1, 2, 2],
            "revenue": [10.0, 10.0, 20.0, 20.0],
            "quantity": [1, 2, 3, 4],
        }
    )
    truncated_id_ctx = inspect(truncated_id_df, options=ProfileOptions(max_relationship_columns=1))
    assert any(
        "max_relationship_columns limited the metric-grain scan" in c
        for c in _metric(truncated_id_ctx, "total_revenue").caveats
    )
    assert any(
        "revenue was not checked" in c
        for c in _metric(truncated_id_ctx, "revenue_per_unit").caveats
    )

    partial_measure_df = pd.DataFrame(
        {
            "order_id": [1, 1, 2, 2],
            "profit": [2.0, 3.0, 4.0, 5.0],
            "revenue": [10.0, 10.0, 20.0, 20.0],
        }
    )
    partial_ctx = inspect(partial_measure_df, options=ProfileOptions(max_relationship_columns=1))
    assert any("confirm that each row represents a disjoint observation" in c for c in _metric(partial_ctx, "total_profit").caveats)
    assert any(
        "max_relationship_columns limited the metric-grain scan" in c
        for c in _metric(partial_ctx, "total_revenue").caveats
    )
    margin_caveats = _metric(partial_ctx, "profit_margin").caveats
    assert any("revenue was not checked" in c for c in margin_caveats)
    assert not any("profit was not checked" in c for c in margin_caveats)

    unsupported_repeat_df = pd.DataFrame(
        {
            "line_id": [1, 2, 3, 4],
            "order_id": [[1], [1], [2], [2]],
            "revenue": [10.0, 10.0, 20.0, 20.0],
        }
    )
    unsupported_ctx = inspect(unsupported_repeat_df)
    assert any(
        "could not be checked for repeated higher-grain values" in c
        for c in _metric(unsupported_ctx, "total_revenue").caveats
    )

    unsupported_unique_df = pd.DataFrame(
        {
            "line_id": [1, 2, 3, 4],
            "order_id": [[1], [2], [3], [4]],
            "revenue": [10.0, 10.0, 20.0, 20.0],
        }
    )
    assert _metric(inspect(unsupported_unique_df), "total_revenue").caveats == ()

def test_deduplicated_per_entity_average_excludes_unassigned_groups():
    frame = pd.DataFrame(
        {
            "order_id": [1, 1, 2, 2, 3, 3],
            "customer_id": ["a", None, "b", "b", None, None],
            "revenue": [10.0, 10.0, 20.0, 20.0, 300.0, 300.0],
        }
    )
    context = inspect(frame)
    rpc = _metric(context, "revenue_per_customer")
    total_rev = _metric(context, "total_revenue")

    assert _eval_sql(frame, rpc.sql) == pytest.approx(15.0)
    assert _eval_sql(frame, total_rev.sql) == pytest.approx(330.0)
    assert any("exclude" in caveat.lower() for caveat in rpc.caveats), rpc.caveats

def test_deduplicated_per_entity_average_complete_mapping_control():
    frame = pd.DataFrame(
        {
            "order_id": [1, 1, 2, 2, 3, 3],
            "customer_id": ["a", "a", "b", "b", "c", "c"],
            "revenue": [10.0, 10.0, 20.0, 20.0, 30.0, 30.0],
        }
    )
    context = inspect(frame)
    rpc = _metric(context, "revenue_per_customer")
    total_rev = _metric(context, "total_revenue")

    assert _eval_sql(frame, rpc.sql) == pytest.approx(20.0)
    assert _eval_sql(frame, total_rev.sql) == pytest.approx(60.0)
    assert not any(
        "deduplicated" in caveat.lower() and "excluded" in caveat.lower()
        for caveat in rpc.caveats
    ), rpc.caveats


@pytest.mark.parametrize("sparse", [False, True], ids=["native", "sparse"])
def test_id_like_durations_do_not_emit_entity_metrics_and_preserve_revenue_total(sparse):
    raw = pd.to_timedelta([1, 1, None, 3] if sparse else [1, 1, 2, 3], unit="h")
    durations = pd.arrays.SparseArray(raw) if sparse else raw
    revenue = [10.0, 11.0, 12.0, 13.0]

    df = pd.DataFrame({"duration_id": durations, "revenue": revenue})
    control_df = pd.DataFrame({"elapsed": durations, "revenue": revenue})

    context = inspect(df)
    control = inspect(control_df)
    column = context.get_column("duration_id")

    assert column.logical_type == "duration"
    assert column.semantic.role == "unknown"
    assert column.recommendations == ()
    assert context.metrics == control.metrics
    assert [m.name for m in context.metrics] == ["total_revenue"]

    total = _metric(context, "total_revenue")
    assert total.sql == "SUM(revenue)"
    assert total.columns == ("revenue",)
    assert _eval_sql(df[["revenue"]], total.sql) == pytest.approx(46.0)

    for rendered in (context.to_json(), context.to_markdown(), context.to_context()):
        assert "total_revenue" in rendered
        assert "duration_count" not in rendered
        assert "revenue_per_duration" not in rendered


def test_object_backed_id_like_durations_do_not_emit_entity_metrics():
    native = pd.to_timedelta([1, 1, 2, 3], unit="h")
    frame = pd.DataFrame({
        "order_id": [1, 1, 2, 3],
        "duration_id": pd.Series(list(native), dtype="object"),
        "revenue": [10.0, 11.0, 12.0, 13.0],
    })

    context = inspect(frame)
    control = inspect(frame.assign(duration_id=native))

    assert context.get_column("duration_id").semantic.role == "unknown"
    assert context.get_column("order_id").semantic.role == "identifier"
    assert context.metrics == control.metrics
    assert [m.name for m in context.metrics] == [
        "order_count",
        "total_revenue",
        "average_order_value",
    ]
    assert "duration_count" not in context.to_json()


def test_id_like_durations_do_not_deduplicate_or_withhold_revenue_or_suppress_integer_ids():
    # Repeated measures across equal durations must stay plain row-level sums, matching "elapsed".
    repeated_td = pd.arrays.SparseArray(pd.to_timedelta([1, 1, 2, 2, None], unit="h"))
    repeated_df = pd.DataFrame(
        {
            "duration_id": repeated_td,
            "revenue": [10.0, 10.0, 20.0, 20.0, 50.0],
        }
    )
    elapsed_df = pd.DataFrame(
        {
            "elapsed": repeated_td,
            "revenue": [10.0, 10.0, 20.0, 20.0, 50.0],
        }
    )
    repeated_ctx = inspect(repeated_df)
    assert repeated_ctx.metrics == inspect(elapsed_df).metrics
    total = _metric(repeated_ctx, "total_revenue")
    assert total.sql == "SUM(revenue)"
    assert _eval_sql(repeated_df[["revenue"]], total.sql) == pytest.approx(110.0)

    # Genuine integer ID control keeps entity metrics alongside an ID-named duration.
    control_frame = pd.DataFrame(
        {
            "order_id": [1, 1, 2, 3],
            "duration_id": pd.to_timedelta([1, 1, 2, 3], unit="h"),
            "revenue": [10.0, 11.0, 12.0, 13.0],
        }
    )
    ordinary_duration_frame = control_frame.rename(columns={"duration_id": "elapsed"})
    control_ctx = inspect(control_frame)
    ordinary_ctx = inspect(ordinary_duration_frame)

    assert control_ctx.get_column("order_id").semantic.role == "identifier"
    assert control_ctx.get_column("duration_id").semantic.role == "unknown"
    assert control_ctx.metrics == ordinary_ctx.metrics
    assert [m.name for m in control_ctx.metrics] == [
        "order_count",
        "total_revenue",
        "average_order_value",
    ]
    sql_frame = control_frame[["order_id", "revenue"]]
    assert _eval_sql(sql_frame, _metric(control_ctx, "order_count").sql) == pytest.approx(3.0)
    assert _eval_sql(sql_frame, _metric(control_ctx, "total_revenue").sql) == pytest.approx(46.0)
    assert _eval_sql(sql_frame, _metric(control_ctx, "average_order_value").sql) == pytest.approx(
        46.0 / 3.0
    )


def test_unknown_grain_additive_totals_are_conditional_even_with_repeated_ids():
    unknown = inspect(pd.DataFrame({"region": ["a", "b", "a", "b"], "revenue": [1, 2, 3, 4]}))
    assert _metric(unknown, "total_revenue").kind == "measure_total"
    assert "disjoint observation" in _metric(unknown, "total_revenue").caveats[0]
    exported = unknown.to_dict()
    metric_json = next(m for m in exported["metrics"] if m["name"] == "total_revenue")
    assert any("disjoint observation" in c for c in metric_json["caveats"])
    assert "disjoint observation" in unknown.to_markdown()
    assert "disjoint observation" in unknown.to_context()
    repeated = inspect(pd.DataFrame({"order_id": [1, 1, 2, 2], "revenue": [1, 2, 3, 4]}))
    assert repeated.grain.status == "undetermined"
    assert any("confirm that each row represents a disjoint observation" in c for c in _metric(repeated, "total_revenue").caveats)

    skipped = inspect(pd.DataFrame({"line_id": [1, 2, 3, 4], "order_id": [1, 1, 2, 2], "revenue": [1, 2, 3, 4]}), options=ProfileOptions(max_relationship_columns=0))
    assert any("total_revenue" in m.name and "not checked for repeated higher-grain values" in c for m in skipped.metrics for c in m.caveats)


def test_unknown_grain_and_skipped_scan_both_remain_visible():
    frame = pd.DataFrame({"order_id": [1, 1, 2, 2], "revenue": [1, 2, 3, 4]})
    context = inspect(frame, options=ProfileOptions(max_exact_rows=3))
    assert context.grain.status == "undetermined"
    caveats = _metric(context, "total_revenue").caveats
    assert any("max_exact_rows" in caveat for caveat in caveats)
    assert any("disjoint observation" in caveat for caveat in caveats)
    for budget in range(100, 3000, 25):
        report = context.to_context(max_chars=budget)
        if "- total_revenue " in report:
            assert all(caveat in report for caveat in caveats)


def test_disjoint_and_intrinsically_nonadditive_controls_keep_their_semantics():
    disjoint = inspect(pd.DataFrame({"order_id": [1, 2, 3, 4], "product_id": [5, 6, 7, 8], "revenue": [1, 2, 3, 4]}))
    assert not any("disjoint observation" in c for c in _metric(disjoint, "total_revenue").caveats)
    context = inspect(pd.DataFrame({"order_id": [1, 1, 2, 2], "revenue": [1, 1, 2, 2]}))
    assert _metric(context, "order_count").caveats == ()


@pytest.mark.parametrize("overflowing_column", ["revenue", "quantity"])
@pytest.mark.parametrize("sign", [1, -1])
def test_ratio_accumulator_range_rejects_unsafe_partial_sums(overflowing_column, sign):
    large = sign * (2**62 + 1)
    frame = pd.DataFrame({
        "line_id": [1, 2, 3, 4],
        "revenue": [5, 6, 7, 8],
        "quantity": [2, 3, 4, 5],
    })
    frame[overflowing_column] = [large, large + sign, -large, -large + 2 * sign]
    with pytest.raises(sqlite3.OperationalError, match="integer overflow"):
        _eval_sql(frame, f"SUM({overflowing_column})")

    context = inspect(frame)
    assert all(metric.name != "revenue_per_unit" for metric in context.metrics)
    total = _metric(context, f"total_{overflowing_column}")
    assert total.sql == f"SUM({overflowing_column})"
    assert any("64-bit integer accumulator" in caveat for caveat in total.caveats)


@pytest.mark.parametrize("revenue", [2**62 - 1, -(2**62)])
def test_ratio_accumulator_range_keeps_safe_signed_integer_sums(revenue):
    frame = pd.DataFrame({
        "line_id": [1, 2],
        "revenue": [revenue, revenue - (1 if revenue > 0 else -1)],
        "quantity": [1, 2],
    })
    context = inspect(frame)
    ratio = _metric(context, "revenue_per_unit")
    assert ratio.sql == "1.0 * SUM(revenue) / NULLIF(SUM(quantity), 0)"
    assert _eval_sql(frame, ratio.sql) == pytest.approx(sum(frame["revenue"].tolist()) / 3)
    assert not any("64-bit integer accumulator" in caveat for caveat in _metric(context, "total_revenue").caveats)


@pytest.mark.parametrize("sign", [1, -1])
def test_ratio_accumulator_range_keeps_safe_sums_with_an_outlier(sign):
    amounts = [sign * value for value in (2**62, 1, 2, 5)]
    frame = pd.DataFrame({
        "line_id": [1, 2, 3, 4],
        "revenue": amounts,
        "quantity": [1, 2, 3, 4],
    })
    expected = sum(amounts)
    with sqlite3.connect(":memory:") as connection:
        frame.to_sql("dataset", connection, index=False)
        assert connection.execute("SELECT SUM(revenue) FROM dataset").fetchone() == (expected,)

    context = inspect(frame, options=ProfileOptions(top_k=0))
    ratio = _metric(context, "revenue_per_unit")
    assert _eval_sql(frame, ratio.sql) == pytest.approx(expected / 10)
    total = _metric(context, "total_revenue")
    assert total.sql == "SUM(revenue)"
    assert not any("64-bit integer accumulator" in caveat for caveat in total.caveats)


def test_ratio_accumulator_range_uses_entity_grain_for_each_side():
    frame = pd.DataFrame({
        "order_id": [order for order in range(1, 5) for _ in range(3)],
        "line_id": list(range(11, 23)),
        "revenue": [2**60 + 1024 * order for order in range(4) for _ in range(3)],
        "quantity": [order + 6 for order in range(4) for _ in range(3)],
    })
    with pytest.raises(sqlite3.OperationalError, match="integer overflow"):
        _eval_sql(frame, "SUM(revenue)")
    context = inspect(frame)
    ratio = _metric(context, "revenue_per_unit")
    assert "GROUP BY order_id" in ratio.sql
    expected_total = 2**62 + 6144
    assert _eval_sql(frame, ratio.sql) == pytest.approx(expected_total / 30)
    total = _metric(context, "total_revenue")
    assert _eval_sql(frame, total.sql) == expected_total
    assert not any("64-bit integer accumulator" in caveat for caveat in total.caveats)

    frame["quantity"] = [2**60 + offset for offset in range(len(frame))]
    mixed = inspect(frame)
    assert all(metric.name != "revenue_per_unit" for metric in mixed.metrics)
    assert any("64-bit integer accumulator" in caveat for caveat in _metric(mixed, "total_quantity").caveats)


@pytest.mark.parametrize("deduplicated", [False, True])
def test_ratio_accumulator_range_keeps_total_warning_with_compact_sql(deduplicated):
    repeats = 2 if deduplicated else 1
    frame = pd.DataFrame({
        "order_id": [order for order in range(1, 5) for _ in range(repeats)],
        "line_id": list(range(1, 4 * repeats + 1)),
        "revenue": [2**62 + order for order in range(4) for _ in range(repeats)],
        "quantity": list(range(2, 4 * repeats + 2)),
    })
    result = inspect(frame)
    metric = _metric(result, "total_revenue")
    assert ("GROUP BY order_id" in metric.sql) == deduplicated
    with pytest.raises(sqlite3.OperationalError, match="integer overflow"):
        _eval_sql(frame, metric.sql)
    caveat = next(c for c in metric.caveats if "64-bit integer accumulator" in c)
    for budget in [*range(100, 1601, 100), 8000]:
        lines = result.to_context(max_chars=budget).splitlines()
        matching = [line for line in lines if line.startswith("- total_revenue ")]
        if matching or budget == 8000:
            assert len(matching) == 1 and caveat in matching[0]
        if budget == 8000:
            quantity_line = next(line for line in lines if line.startswith("- total_quantity "))
            assert "64-bit integer accumulator" not in quantity_line
    evidence = next(e for e in metric.evidence if e.code == "integer_sum_overflow_risk")
    assert evidence.details["accumulator_bits"] == 64


def test_large_integer_per_entity_averages_avoid_sqlite_sum_overflow():
    base = 2**62
    step = 2**50

    plain_df = pd.DataFrame({"order_id": [1, 2, 3], "revenue": [base, base + 1, base + 2]})
    plain_ctx = inspect(plain_df)
    plain_aov = _metric(plain_ctx, "average_order_value")
    assert plain_aov.sql == "SUM(1.0 * revenue) / NULLIF(COUNT(DISTINCT order_id), 0)"
    assert _eval_sql(plain_df, plain_aov.sql) == pytest.approx(float(base + 1), rel=1e-15)
    assert _metric(plain_ctx, "total_revenue").sql == "SUM(revenue)"

    distinct_df = pd.DataFrame(
        {"order_id": [1, 2, 3], "revenue": [base, base + step, base + 2 * step]}
    )
    distinct_aov = _metric(inspect(distinct_df), "average_order_value")
    assert _eval_sql(distinct_df, distinct_aov.sql) == pytest.approx(float(base + step), rel=1e-15)

    negative_df = pd.DataFrame(
        {"order_id": [1, 2, 3], "revenue": [-base, -(base + step), -(base + 2 * step)]}
    )
    negative_aov = _metric(inspect(negative_df), "average_order_value")
    assert _eval_sql(negative_df, negative_aov.sql) == pytest.approx(-float(base + step), rel=1e-15)

    mixed_sign_df = pd.DataFrame(
        {
            "order_id": [1, 2, 3, 4],
            "revenue": [base, base + step, -(base + step), base + 2 * step],
        }
    )
    mixed_aov = _metric(inspect(mixed_sign_df), "average_order_value")
    assert _eval_sql(mixed_sign_df, mixed_aov.sql) == pytest.approx(
        (2 * base + 2 * step) / 4.0, rel=1e-15
    )

    dedup_df = pd.DataFrame(
        {
            "customer_id": ["c1", "c1", "c1", "c1", "c2", "c2", "c2", "c2"],
            "order_id": [1, 1, 2, 2, 3, 3, 4, 4],
            "revenue": [
                base, base,
                base + step, base + step,
                base + 2 * step, base + 2 * step,
                base + 3 * step, base + 3 * step,
            ],
        }
    )
    dedup_ctx = inspect(dedup_df)
    dedup_aov = _metric(dedup_ctx, "average_order_value")
    dedup_rpc = _metric(dedup_ctx, "revenue_per_customer")
    assert "SUM(1.0 * measure_value)" in dedup_aov.sql
    assert "SUM(1.0 * measure_value)" in dedup_rpc.sql
    assert _eval_sql(dedup_df, dedup_aov.sql) == pytest.approx(float(base) + 1.5 * step, rel=1e-15)
    assert _eval_sql(dedup_df, dedup_rpc.sql) == pytest.approx(2.0 * base + 3.0 * step, rel=1e-15)

    missing_entity_df = pd.DataFrame(
        {
            "order_id": pd.Series([1, 2, 3, None], dtype="Int64"),
            "revenue": [base, base + step, base + 2 * step, base + 3 * step],
        }
    )
    missing_aov = _metric(inspect(missing_entity_df), "average_order_value")
    assert missing_aov.sql == (
        "SUM(CASE WHEN order_id IS NOT NULL THEN 1.0 * revenue END) "
        "/ NULLIF(COUNT(DISTINCT order_id), 0)"
    )
    assert _eval_sql(missing_entity_df, missing_aov.sql) == pytest.approx(float(base + step), rel=1e-15)

    nullable_measure_df = pd.DataFrame(
        {
            "order_id": [1, 2, 3, 4],
            "revenue": pd.Series([base, base + step, base + 2 * step, None], dtype="Int64"),
        }
    )
    nullable_aov = _metric(inspect(nullable_measure_df), "average_order_value")
    assert _eval_sql(nullable_measure_df, nullable_aov.sql) == pytest.approx(
        (3 * base + 3 * step) / 4.0, rel=1e-15
    )


def test_large_integer_near_cancellation_precision_tradeoff():
    base = 2**62

    # Maintainer feedback case: [2**62 + 1, -(2**62)] across two entities.
    # Pre-sum 1.0 * promotion avoids integer overflow across SQL dialects but
    # rounds magnitudes >= 2**53 to float64 before summing (returning 0.0 instead
    # of 0.5) and discloses that precision trade-off via a metric caveat.
    plain_cancel = pd.DataFrame({"order_id": [1, 2], "revenue": [base + 1, -base]})
    plain_ctx = inspect(plain_cancel)
    plain_aov = _metric(plain_ctx, "average_order_value")
    assert _eval_sql(plain_cancel, plain_aov.sql) == 0.0
    assert any("2^53" in caveat and "nearly cancel" in caveat for caveat in plain_aov.caveats)
    assert any("2^53" in caveat for caveat in plain_ctx.to_markdown().splitlines())
    assert "2^53" in plain_ctx.to_context(max_chars=10_000)

    # Same trade-off disclosure at 2**53 + 1 and signed 64-bit extremes.
    border_53 = pd.DataFrame({"order_id": [1, 2], "revenue": [2**53 + 1, -(2**53)]})
    border_aov = _metric(inspect(border_53), "average_order_value")
    assert _eval_sql(border_53, border_aov.sql) == 0.0
    assert any("2^53" in caveat for caveat in border_aov.caveats)

    int64_extremes = pd.DataFrame({"order_id": [1, 2], "revenue": [-(2**63), 2**63 - 1]})
    extremes_aov = _metric(inspect(int64_extremes), "average_order_value")
    assert _eval_sql(int64_extremes, extremes_aov.sql) == 0.0
    assert any("2^53" in caveat for caveat in extremes_aov.caveats)

    # Deduplicated path: rounds base + 1 to float(base), leaving (2 + 3 + 4) / 5 = 1.8.
    dedup_cancel = pd.DataFrame(
        {
            "line_id": list(range(1, 11)),
            "order_id": [1, 1, 2, 2, 3, 3, 4, 4, 5, 5],
            "revenue": [base + 1, base + 1, -base, -base, 2, 2, 3, 3, 4, 4],
        }
    )
    dedup_ctx = inspect(dedup_cancel)
    dedup_aov = _metric(dedup_ctx, "average_order_value")
    assert "SUM(1.0 * measure_value)" in dedup_aov.sql
    assert _eval_sql(dedup_cancel, dedup_aov.sql) == pytest.approx(1.8)
    assert any("2^53" in caveat for caveat in dedup_aov.caveats)

    # Tight compact-context budget sweep: whenever the metric renders, its
    # pre-sum float64 promotion caveat stays attached; tighter budgets omit
    # the entire metric rather than dropping the caveat.
    assert "average_order_value" not in dedup_ctx.to_context(max_chars=200)
    rendered_with_caveat = 0
    for budget in range(300, 2700, 100):
        compact = dedup_ctx.to_context(max_chars=budget)
        if "average_order_value" in compact:
            assert "pre-sum float64 promotion" in compact
            rendered_with_caveat += 1
    assert rendered_with_caveat > 0

    # Below-2**53 accumulation case: every input is exact in float64, yet
    # partial sums can cross 2**53 and lose residual precision on SQLite < 3.43.
    half_53 = 2**52
    below_53_cancel = pd.DataFrame(
        {
            "order_id": [1, 2, 3, 4, 5],
            "revenue": [half_53, half_53 + 4, 1, -(half_53 + 3), -(half_53 + 1)],
        }
    )
    below_53_aov = _metric(inspect(below_53_cancel), "average_order_value")
    assert any(
        "partial sums" in caveat
        and "2^53" in caveat
        and "pre-sum float64 promotion" in caveat
        for caveat in below_53_aov.caveats
    )
    below_53_val = _eval_sql(below_53_cancel, below_53_aov.sql)
    assert below_53_val == 0.0 or below_53_val == pytest.approx(0.2)

    # Below-2**53 controls whose partial sums also stay below 2**53 emit no caveat.
    for pair in ([half_53, -half_53], [2**53 - 1, -(2**53 - 1)]):
        safe_df = pd.DataFrame({"order_id": [1, 2], "revenue": pair})
        safe_aov = _metric(inspect(safe_df), "average_order_value")
        assert _eval_sql(safe_df, safe_aov.sql) == 0.0
        assert not any(
            "2^53" in caveat or "pre-sum float64 promotion" in caveat
            for caveat in safe_aov.caveats
        )

    # Missing-entity-filtered and overflow-plus-cancellation paths do not overflow.
    missing_cancel = pd.DataFrame(
        {
            "order_id": pd.Series([1, 2, None], dtype="Int64"),
            "revenue": [base + 1, -base, base],
        }
    )
    missing_aov = _metric(inspect(missing_cancel), "average_order_value")
    assert _eval_sql(missing_cancel, missing_aov.sql) == 0.0
    assert any("2^53" in caveat for caveat in missing_aov.caveats)

    overflow_cancel = pd.DataFrame(
        {"order_id": [1, 2, 3, 4], "revenue": [base + 1, base + 2, -base, -(base + 1)]}
    )
    overflow_aov = _metric(inspect(overflow_cancel), "average_order_value")
    assert _eval_sql(overflow_cancel, overflow_aov.sql) == 0.0
    assert any("2^53" in caveat for caveat in overflow_aov.caveats)


def test_integer_per_entity_average_controls_preserve_fractional_zero_guard_and_decimal_float():
    from dataclasses import replace

    fractional_df = pd.DataFrame({"order_id": [1, 2], "revenue": [1, 2]})
    fractional_aov = _metric(inspect(fractional_df), "average_order_value")
    assert _eval_sql(fractional_df, fractional_aov.sql) == 1.5
    assert not any("2^53" in caveat for caveat in fractional_aov.caveats)

    exact_small_df = pd.DataFrame(
        {"order_id": [1, 1, 1, 1, 2, 2, 2], "revenue": [1, 2, 3, 4, 5, 6, 8]}
    )
    assert _eval_sql(exact_small_df, _metric(inspect(exact_small_df), "average_order_value").sql) == 14.5

    all_null_id_df = pd.DataFrame({"order_id": pd.Series([None, None], dtype="Int64"), "revenue": [10, 20]})
    base_ctx = inspect(pd.DataFrame({"order_id": [1, 2], "revenue": [10, 20]}))
    null_metrics = infer_metrics(base_ctx.columns, row_count=2)
    null_aov_sql = next(m for m in null_metrics if m.name == "average_order_value").sql
    with sqlite3.connect(":memory:") as conn:
        all_null_id_df.to_sql("dataset", conn, index=False)
        assert conn.execute(f"SELECT {null_aov_sql} FROM dataset").fetchone() == (None,)

    all_null_rev_df = pd.DataFrame(
        {"order_id": [1, 2], "revenue": pd.Series([None, None], dtype="Int64")}
    )
    with sqlite3.connect(":memory:") as conn:
        all_null_rev_df.to_sql("dataset", conn, index=False)
        assert conn.execute(f"SELECT {null_aov_sql} FROM dataset").fetchone() == (None,)

    decimal_df = pd.DataFrame(
        {
            "order_id": [1, 2],
            "revenue": pd.Series([Decimal("1.00"), Decimal("2.00")], dtype=object),
        }
    )
    decimal_aov = _metric(inspect(decimal_df), "average_order_value")
    assert decimal_aov.sql == "1.0 * SUM(revenue) / NULLIF(COUNT(DISTINCT order_id), 0)"
    assert not any("2^53" in caveat for caveat in decimal_aov.caveats)

    arrow_decimal_cols = tuple(
        replace(col, dtype="decimal128(10, 2)[pyarrow]") if col.name == "revenue" else col
        for col in base_ctx.columns
    )
    arrow_decimal_metrics = infer_metrics(arrow_decimal_cols, row_count=2)
    assert next(m for m in arrow_decimal_metrics if m.name == "average_order_value").sql == (
        "1.0 * SUM(revenue) / NULLIF(COUNT(DISTINCT order_id), 0)"
    )

    float_df = pd.DataFrame({"order_id": [1, 2], "revenue": [1.0, 2.0]})
    float_aov = _metric(inspect(float_df), "average_order_value")
    assert float_aov.sql == "SUM(revenue) / NULLIF(COUNT(DISTINCT order_id), 0)"
    assert not any("2^53" in caveat for caveat in float_aov.caveats)


def test_repeated_hourly_traffic_measure_attaches_caveat_without_rewriting_sql():
    frame = pd.DataFrame(
        {
            "date_time": pd.to_datetime(
                [
                    "2026-01-01 09:00",
                    "2026-01-01 09:00",
                    "2026-01-01 10:00",
                    "2026-01-01 11:00",
                    "2026-01-01 11:00",
                    "2026-01-01 12:00",
                ]
            ),
            "weather_description": ["clear", "clouds", "rain", "fog", "mist", "haze"],
            "traffic_volume": [100.0, 100.0, 200.0, 300.0, 300.0, 400.0],
        }
    )
    assert int(frame.duplicated().sum()) == 0

    ctx = inspect(frame)
    metric = _metric(ctx, "total_traffic_volume")
    assert metric.sql == "SUM(traffic_volume)"
    assert metric.columns == ("traffic_volume",)
    assert _eval_sql(frame, metric.sql) == 1400.0

    ev = next(item for item in metric.evidence if item.code == "measure_constant_per_temporal")
    assert ev.details["temporal_column"] == "date_time"
    assert ev.details["constant_timestamp_count"] == 2
    assert ev.details["conflicting_timestamp_count"] == 0
    assert ev.details["repeated_timestamp_count"] == 2
    assert ev.details["paired_count"] == 6
    assert ev.details["observed_count"] == 6
    assert ev.details["missing_timestamp_count"] == 0

    caveat = next(
        c for c in metric.caveats if "takes one distinct value per repeated date_time" in c
    )
    assert "may either double-count" in caveat
    assert "confirm the intended observation grain" in caveat
    assert "already double-counts" not in caveat.lower()

    payload = ctx.to_dict()
    sum_rec = next(
        r
        for c in payload["columns"]
        if c["name"] == "traffic_volume"
        for r in c["recommendations"]
        if r["operation"] == "SUM"
    )
    assert sum_rec["disposition"] == "caution"
    assert "SUM is a reasonable starting point" not in sum_rec["rationale"]
    assert "takes one distinct value per repeated date_time" in sum_rec["rationale"]
    assert (
        "Distinct records can have equal values; confirm the intended observation grain before summing raw rows."
        in sum_rec["rationale"]
    )
    assert any(ev["code"] == "measure_constant_per_temporal" for ev in sum_rec["evidence"])

    metric_dict = next(m for m in payload["metrics"] if m["name"] == "total_traffic_volume")
    assert metric_dict["sql"] == "SUM(traffic_volume)"
    assert caveat in metric_dict["caveats"]
    json_payload = json.loads(ctx.to_json())
    assert caveat in json_payload["metrics"][0]["caveats"]
    json_sum_rec = next(
        r
        for c in json_payload["columns"]
        if c["name"] == "traffic_volume"
        for r in c["recommendations"]
        if r["operation"] == "SUM"
    )
    assert json_sum_rec["disposition"] == "caution"
    md = ctx.to_markdown()
    assert caveat in md
    assert sum_rec["rationale"] in md

    compact = ctx.to_context(max_chars=8000)
    assert f"SUM(traffic_volume) · Caveat: {caveat}" in compact

    # Even under tighter max_chars budgets, SUM guidance/SQL must never be emitted
    # without its temporal-ambiguity qualification.
    for budget in (350, 500, 700, 1000, 2000):
        bounded = ctx.to_context(max_chars=budget)
        if "SUM(traffic_volume)" in bounded:
            assert "takes one distinct value per repeated date_time" in bounded
        if "traffic_volume: Aggregations: SUM" in bounded:
            assert "takes one distinct value per repeated date_time" in bounded
            assert "confirm the intended observation grain before summing raw rows" in bounded


def test_regional_sales_panel_counterexample_preserves_sum_and_ratio_with_caveat():
    panel = pd.DataFrame(
        {
            "date_time": pd.to_datetime(
                [
                    "2026-01-01 09:00",
                    "2026-01-01 09:00",
                    "2026-01-01 10:00",
                    "2026-01-01 10:00",
                    "2026-01-01 11:00",
                    "2026-01-01 11:00",
                ]
            ),
            "region": ["east", "west", "east", "west", "east", "west"],
            "sales": [100.0, 100.0, 200.0, 200.0, 300.0, 300.0],
        }
    )
    panel_ctx = inspect(panel)
    total_sales = _metric(panel_ctx, "total_sales")
    assert total_sales.sql == "SUM(sales)"
    assert total_sales.columns == ("sales",)
    assert _eval_sql(panel, total_sales.sql) == 1200.0
    assert any(
        "takes one distinct value per repeated date_time" in c for c in total_sales.caveats
    )
    panel_sum = next(r for r in panel_ctx.get_column("sales").recommendations if r.operation == "SUM")
    assert panel_sum.disposition == "caution"
    assert "Distinct records can have equal values" in panel_sum.rationale
    assert "confirm the intended observation grain before summing raw rows" in panel_sum.rationale

    with_qty = panel.assign(quantity=[10, 20, 15, 25, 30, 10])
    qty_ctx = inspect(with_qty)
    sales_total = _metric(qty_ctx, "total_sales")
    qty_total = _metric(qty_ctx, "total_quantity")
    sales_per_unit = _metric(qty_ctx, "sales_per_unit")

    assert sales_total.sql == "SUM(sales)"
    assert qty_total.sql == "SUM(quantity)"
    assert sales_per_unit.sql == "SUM(sales) / NULLIF(SUM(quantity), 0)"
    assert abs(_eval_sql(with_qty, sales_per_unit.sql) - (1200.0 / 110.0)) < 1e-9
    assert not any("takes one distinct value per repeated" in c for c in qty_total.caveats)
    assert any("takes one distinct value per repeated date_time" in c for c in sales_per_unit.caveats)


def test_conflicting_measure_values_per_timestamp_distinguish_full_vs_partial_ambiguity():
    all_conflicting = pd.DataFrame(
        {
            "date_time": pd.to_datetime(
                [
                    "2026-01-01 09:00",
                    "2026-01-01 09:00",
                    "2026-01-01 10:00",
                    "2026-01-01 10:00",
                    "2026-01-01 11:00",
                    "2026-01-01 11:00",
                ]
            ),
            "region": ["east", "west", "east", "west", "east", "west"],
            "sales": [100.0, 150.0, 200.0, 250.0, 300.0, 350.0],
        }
    )
    all_conflict_metric = _metric(inspect(all_conflicting), "total_sales")
    assert all_conflict_metric.sql == "SUM(sales)"
    assert not any(
        ev.code in {"measure_constant_per_temporal", "measure_partially_constant_per_temporal"}
        for ev in all_conflict_metric.evidence
    )
    assert not any("confirm the intended observation grain" in c for c in all_conflict_metric.caveats)

    # Coincidental low-share constancy (e.g. 2 of 3 = 66.7%, or realistic 730-day regional panels)
    # must NOT spam temporal ambiguity caveats.
    low_share_partial = all_conflicting.assign(sales=[100.0, 150.0, 200.0, 200.0, 300.0, 300.0])
    low_share_metric = _metric(inspect(low_share_partial), "total_sales")
    assert low_share_metric.sql == "SUM(sales)"
    assert not any("confirm the intended observation grain" in c for c in low_share_metric.caveats)

    rng = pd.Series(range(730)).sample(frac=1.0, random_state=7).reset_index(drop=True)
    days = pd.date_range("2024-01-01", periods=730, freq="D").repeat(2)
    panel_discrete = pd.DataFrame(
        {
            "order_date": days,
            "region": ["east", "west"] * 730,
            "sales": [
                round(9.99 * ((i * 17 + (3 if j else 0)) % 60), 2)
                for i in range(730)
                for j in range(2)
            ],
        }
    )
    discrete_ctx = inspect(panel_discrete)
    discrete_total = _metric(discrete_ctx, "total_sales")
    assert discrete_total.sql == "SUM(sales)"
    assert not any("confirm the intended observation grain" in c for c in discrete_total.caveats)
    assert "confirm the intended observation grain" not in discrete_ctx.to_context(max_chars=4000)
    discrete_sum = next(
        r for r in discrete_ctx.get_column("sales").recommendations if r.operation == "SUM"
    )
    assert discrete_sum.disposition == "recommended"
    assert not any(
        ev.code in {"measure_constant_per_temporal", "measure_partially_constant_per_temporal"}
        for ev in discrete_sum.evidence
    )

    panel_zeros = panel_discrete.assign(
        sales=[
            0.0 if (i + j) % 2 == 0 or int(rng.iloc[i]) % 3 == 0 else float(10 + (i * 7 + j) % 90)
            for i in range(730)
            for j in range(2)
        ]
    )
    zero_total = _metric(inspect(panel_zeros), "total_sales")
    assert zero_total.sql == "SUM(sales)"
    assert not any("confirm the intended observation grain" in c for c in zero_total.caveats)

    # Dominant partial constancy (>= 80% of repeated timestamps, e.g. 4 of 5) still surfaces caveats.
    partial_conflict = pd.DataFrame(
        {
            "date_time": pd.to_datetime(
                [
                    "2026-01-01 09:00",
                    "2026-01-01 09:00",
                    "2026-01-01 10:00",
                    "2026-01-01 10:00",
                    "2026-01-01 11:00",
                    "2026-01-01 11:00",
                    "2026-01-01 12:00",
                    "2026-01-01 12:00",
                    "2026-01-01 13:00",
                    "2026-01-01 13:00",
                ]
            ),
            "region": ["east", "west"] * 5,
            "sales": [100.0, 150.0, 200.0, 200.0, 300.0, 300.0, 400.0, 400.0, 500.0, 500.0],
        }
    )
    partial_ctx = inspect(partial_conflict)
    partial_metric = _metric(partial_ctx, "total_sales")
    assert partial_metric.sql == "SUM(sales)"
    assert _eval_sql(partial_conflict, partial_metric.sql) == 3050.0
    partial_ev = next(
        ev for ev in partial_metric.evidence if ev.code == "measure_partially_constant_per_temporal"
    )
    assert partial_ev.details["constant_timestamp_count"] == 4
    assert partial_ev.details["conflicting_timestamp_count"] == 1
    assert partial_ev.details["repeated_timestamp_count"] == 5
    partial_caveat = next(
        c for c in partial_metric.caveats if "takes one distinct value across 4 of 5 repeated date_time timestamps" in c
    )
    assert "may either double-count" in partial_caveat
    assert partial_caveat in partial_ctx.to_context(max_chars=8000)
    partial_sum = next(
        r for r in partial_ctx.get_column("sales").recommendations if r.operation == "SUM"
    )
    assert partial_sum.disposition == "caution"
    assert "takes one distinct value across 4 of 5 repeated date_time timestamps" in partial_sum.rationale
    bounded = partial_ctx.to_context(max_chars=700)
    if "SUM(sales)" in bounded:
        assert "takes one distinct value across 4 of 5 repeated date_time timestamps" in bounded
    if "sales: Aggregations: SUM" in bounded:
        assert "takes one distinct value across 4 of 5 repeated date_time timestamps" in bounded
        assert "confirm the intended observation grain before summing raw rows" in bounded


def test_missing_timestamps_and_missing_measures_handle_temporal_grain_conservatively():
    missing_ts = pd.DataFrame(
        {
            "date_time": pd.to_datetime(
                [
                    "2026-01-01 09:00",
                    "2026-01-01 09:00",
                    "2026-01-01 10:00",
                    "2026-01-01 11:00",
                    None,
                    None,
                ]
            ),
            "weather": ["clear", "clouds", "rain", "fog", "mist", "haze"],
            "traffic_volume": [100.0, 100.0, 200.0, 300.0, 400.0, 500.0],
        }
    )
    ts_ctx = inspect(missing_ts)
    ts_metric = _metric(ts_ctx, "total_traffic_volume")
    assert ts_metric.sql == "SUM(traffic_volume)"
    assert any(
        "across 4 of 6 observed rows (2 missing date_time)" in c for c in ts_metric.caveats
    )
    ts_ev = next(ev for ev in ts_metric.evidence if ev.code == "measure_constant_per_temporal")
    assert ts_ev.details["missing_timestamp_count"] == 2

    # Missing measure values that still repeat on remaining non-null timestamps trigger caveat.
    missing_measure_repeating = pd.DataFrame(
        {
            "date_time": pd.to_datetime(
                [
                    "2026-01-01 09:00",
                    "2026-01-01 09:00",
                    "2026-01-01 10:00",
                    "2026-01-01 11:00",
                    "2026-01-01 12:00",
                    "2026-01-01 13:00",
                ]
            ),
            "weather": ["clear", "clouds", "rain", "fog", "mist", "haze"],
            "traffic_volume": [100.0, 100.0, 200.0, 300.0, 400.0, None],
        }
    )
    mm_rep_metric = _metric(inspect(missing_measure_repeating), "total_traffic_volume")
    assert mm_rep_metric.sql == "SUM(traffic_volume)"
    assert any(
        "takes one distinct value per repeated date_time" in c for c in mm_rep_metric.caveats
    )

    # When repeated timestamps only occur where the measure is NULL, no caveat is emitted.
    missing_measure_unique = pd.DataFrame(
        {
            "date_time": pd.to_datetime(
                [
                    "2026-01-01 09:00",
                    "2026-01-01 09:00",
                    "2026-01-01 10:00",
                    "2026-01-01 11:00",
                    "2026-01-01 12:00",
                    "2026-01-01 13:00",
                ]
            ),
            "weather": ["clear", "clouds", "rain", "fog", "mist", "haze"],
            "traffic_volume": [100.0, None, 200.0, 300.0, 400.0, 500.0],
        }
    )
    mm_uniq_metric = _metric(inspect(missing_measure_unique), "total_traffic_volume")
    assert mm_uniq_metric.sql == "SUM(traffic_volume)"
    assert not any("takes one distinct value per repeated" in c for c in mm_uniq_metric.caveats)


def test_multiple_temporal_columns_and_multiple_measures():
    frame = pd.DataFrame(
        {
            "event_date": pd.to_datetime(
                [
                    "2026-01-01",
                    "2026-01-01",
                    "2026-01-02",
                    "2026-01-02",
                    "2026-01-03",
                    "2026-01-03",
                    "2026-01-04",
                    "2026-01-04",
                ]
            ),
            "event_hour": pd.to_datetime(
                [
                    "2026-01-01 09:00",
                    "2026-01-01 10:00",
                    "2026-01-02 09:00",
                    "2026-01-02 09:00",
                    "2026-01-03 09:00",
                    "2026-01-03 10:00",
                    "2026-01-04 09:00",
                    "2026-01-04 09:00",
                ]
            ),
            "weather": ["a", "b", "c", "d", "e", "f", "g", "h"],
            "hourly_amount": [10.0, 20.0, 30.0, 30.0, 40.0, 50.0, 60.0, 60.0],
            "daily_amount": [100.0, 100.0, 200.0, 200.0, 300.0, 300.0, 400.0, 400.0],
            "row_units": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
        }
    )
    ctx = inspect(frame)
    hourly_m = _metric(ctx, "total_hourly_amount")
    daily_m = _metric(ctx, "total_daily_amount")
    row_m = _metric(ctx, "total_row_units")

    assert hourly_m.sql == "SUM(hourly_amount)"
    assert any(
        "takes one distinct value per repeated event_hour" in c for c in hourly_m.caveats
    )
    assert daily_m.sql == "SUM(daily_amount)"
    assert any(
        "takes one distinct value per repeated event_date across observed rows; "
        "also on event_hour (observed rows)" in c
        for c in daily_m.caveats
    )
    assert row_m.sql == "SUM(row_units)"
    assert not any("confirm the intended observation grain" in c for c in row_m.caveats)

    # Secondary temporal columns retain their own accurate coverage when partial timestamps are missing.
    mismatched_cov = pd.DataFrame(
        {
            "date_time": pd.to_datetime(
                [
                    "2026-01-01 09:00",
                    "2026-01-01 09:00",
                    "2026-01-01 10:00",
                    "2026-01-01 10:00",
                    "2026-01-01 11:00",
                    "2026-01-01 11:00",
                ]
            ),
            "z_time": pd.to_datetime(
                [
                    "2026-01-02 09:00",
                    "2026-01-02 09:00",
                    "2026-01-02 10:00",
                    "2026-01-02 10:00",
                    None,
                    None,
                ]
            ),
            "traffic_volume": [100.0, 100.0, 200.0, 200.0, 300.0, 300.0],
        }
    )
    mm_metric = _metric(inspect(mismatched_cov), "total_traffic_volume")
    assert any(
        "takes one distinct value per repeated date_time across observed rows; "
        "also on z_time (4/6 observed rows)" in c
        for c in mm_metric.caveats
    )

    # Secondary temporal column with BOTH conflicting timestamps and missing rows keeps both counts.
    sec_conflict_and_missing = pd.DataFrame(
        {
            "date_time": pd.to_datetime(
                [
                    "2026-01-01 09:00",
                    "2026-01-01 09:00",
                    "2026-01-01 10:00",
                    "2026-01-01 10:00",
                    "2026-01-01 11:00",
                    "2026-01-01 11:00",
                    "2026-01-01 12:00",
                    "2026-01-01 12:30",
                    "2026-01-01 13:00",
                    "2026-01-01 13:00",
                    "2026-01-01 14:00",
                    "2026-01-01 14:00",
                ]
            ),
            "z_time": pd.to_datetime(
                [
                    "2026-01-02 09:00",
                    "2026-01-02 09:00",
                    "2026-01-02 10:00",
                    "2026-01-02 10:00",
                    "2026-01-02 11:00",
                    "2026-01-02 11:00",
                    "2026-01-02 12:00",
                    "2026-01-02 12:00",
                    "2026-01-02 13:00",
                    "2026-01-02 13:00",
                    None,
                    None,
                ]
            ),
            "sales": [100.0, 100.0, 200.0, 200.0, 300.0, 300.0, 400.0, 450.0, 500.0, 500.0, 600.0, 600.0],
        }
    )
    scm_metric = _metric(inspect(sec_conflict_and_missing), "total_sales")
    assert any(
        "also on z_time (4/5 repeated timestamps, 10/12 observed rows)" in c
        for c in scm_metric.caveats
    )
    scm_ev = next(ev for ev in scm_metric.evidence if ev.code == "measure_constant_per_temporal")
    assert [d["temporal_column"] for d in scm_ev.details["temporal_column_details"]] == ["date_time", "z_time"]
    assert scm_ev.details["temporal_column_details"][1]["paired_count"] == 10
    assert scm_ev.details["temporal_column_details"][1]["observed_count"] == 12


def test_bounded_temporal_grain_scans_emit_explicit_unverified_caveats():
    frame = pd.DataFrame(
        {
            "a_time": pd.to_datetime(
                [
                    "2026-01-01 09:00",
                    "2026-01-01 09:00",
                    "2026-01-01 10:00",
                    "2026-01-01 10:00",
                    "2026-01-01 11:00",
                    "2026-01-01 11:00",
                ]
            ),
            "b_time": pd.to_datetime(
                [
                    "2026-01-01 12:00",
                    "2026-01-01 12:00",
                    "2026-01-01 13:00",
                    "2026-01-01 13:00",
                    "2026-01-01 14:00",
                    "2026-01-01 14:00",
                ]
            ),
            "weather": ["clear", "clouds", "rain", "fog", "mist", "haze"],
            "sales": [100.0, 100.0, 200.0, 200.0, 300.0, 300.0],
        }
    )

    row_bounded = inspect(frame, options=ProfileOptions(max_exact_rows=5))
    row_metric = _metric(row_bounded, "total_sales")
    assert row_metric.sql == "SUM(sales)"
    assert any(
        "not checked for repeated timestamp-grain values because the dataset exceeds max_exact_rows"
        in c
        for c in row_metric.caveats
    )
    assert "max_exact_rows" in row_bounded.to_context(max_chars=8000)
    row_sum_rec = next(r for r in row_bounded.get_column("sales").recommendations if r.operation == "SUM")
    assert row_sum_rec.disposition == "recommended"
    assert any(
        ev.code == "temporal_grain_unchecked" and ev.details["reason"] == "max_exact_rows"
        for ev in row_sum_rec.evidence
    )
    assert "repeated timestamps unchecked (max_exact_rows)—verify grain" in row_bounded.to_markdown()

    zero_col_bounded = inspect(frame, options=ProfileOptions(max_relationship_columns=0))
    zero_metric = _metric(zero_col_bounded, "total_sales")
    assert any(
        "not checked for repeated timestamp-grain values because max_relationship_columns is 0" in c
        for c in zero_metric.caveats
    )

    # Conflict on first temporal column (a_time), while second repeating temporal column (b_time)
    # is truncated by max_relationship_columns=1.
    truncated_frame = frame.assign(sales=[100.0, 150.0, 200.0, 250.0, 300.0, 350.0])
    col_bounded = inspect(truncated_frame, options=ProfileOptions(max_relationship_columns=1))
    col_metric = _metric(col_bounded, "total_sales")
    assert col_metric.sql == "SUM(sales)"
    assert any(
        "not checked for repeated timestamp-grain values because max_relationship_columns limited the metric-grain scan"
        in c
        for c in col_metric.caveats
    )
    assert not any("confirm the intended observation grain" in c for c in col_metric.caveats)

    # When a_time DOES match while b_time is truncated by max_relationship_columns=1, both caveats appear.
    both_bounded = inspect(frame, options=ProfileOptions(max_relationship_columns=1))
    both_metric = _metric(both_bounded, "total_sales")
    assert any("takes one distinct value per repeated a_time" in c for c in both_metric.caveats)
    assert any(
        "not checked for repeated timestamp-grain values because max_relationship_columns limited the metric-grain scan"
        in c
        for c in both_metric.caveats
    )

    # Unsupported non-exact repeating temporal column via real inspect(df) with unhashable date subclass.
    class _UnhashableDate(date):
        __hash__ = None

    unhashable_df = pd.DataFrame(
        {
            "event_date": [
                _UnhashableDate(2026, 1, 1),
                _UnhashableDate(2026, 1, 1),
                _UnhashableDate(2026, 1, 2),
                _UnhashableDate(2026, 1, 2),
                _UnhashableDate(2026, 1, 3),
                _UnhashableDate(2026, 1, 3),
            ],
            "sales": [100.0, 100.0, 200.0, 200.0, 300.0, 300.0],
        }
    )
    unhashable_metric = _metric(inspect(unhashable_df), "total_sales")
    assert unhashable_metric.sql == "SUM(sales)"
    assert any(
        "could not be checked for repeated timestamp-grain values across all repeating timestamps"
        in c
        for c in unhashable_metric.caveats
    )

    # Mixed supported + unhashable repeating temporal columns keep both caveats.
    mixed_temporal_df = unhashable_df.assign(
        date_time=pd.to_datetime(
            [
                "2026-01-01 09:00",
                "2026-01-01 09:00",
                "2026-01-01 10:00",
                "2026-01-01 10:00",
                "2026-01-01 11:00",
                "2026-01-01 11:00",
            ]
        )
    )
    mixed_metric = _metric(inspect(mixed_temporal_df), "total_sales")
    assert any("takes one distinct value per repeated date_time" in c for c in mixed_metric.caveats)
    assert any(
        "could not be checked for repeated timestamp-grain values across all repeating timestamps"
        in c
        for c in mixed_metric.caveats
    )

    # Simultaneous max_relationship_columns truncation and unhashable temporal column emit both caveats.
    multi_lim_df = mixed_temporal_df.assign(
        z_time=pd.to_datetime(
            [
                "2026-01-02 09:00",
                "2026-01-02 09:00",
                "2026-01-02 10:00",
                "2026-01-02 10:00",
                "2026-01-02 11:00",
                "2026-01-02 11:00",
            ]
        )
    )
    multi_lim_metric = _metric(
        inspect(multi_lim_df, options=ProfileOptions(max_relationship_columns=1)),
        "total_sales",
    )
    assert any("takes one distinct value per repeated date_time" in c for c in multi_lim_metric.caveats)
    assert any(
        "max_relationship_columns limited the metric-grain scan" in c
        for c in multi_lim_metric.caveats
    )
    assert any(
        "could not be checked for repeated timestamp-grain values across all repeating timestamps"
        in c
        for c in multi_lim_metric.caveats
    )

    # Entity-filtered temporal scan budget bounds entity_masks to max_columns ** 2 total checks.
    budget_df = pd.DataFrame(
        {
            "a_time": pd.to_datetime(
                ["2026-01-01 09:00", "2026-01-01 09:00", "2026-01-01 10:00", "2026-01-01 10:00", "2026-01-01 11:00", "2026-01-01 11:00"]
            ),
            "b_time": pd.to_datetime(
                ["2026-01-02 09:00", "2026-01-02 09:00", "2026-01-02 10:00", "2026-01-02 10:00", "2026-01-02 11:00", "2026-01-02 11:00"]
            ),
            "a_id": ["a1", None, "a2", None, "a3", None],
            "b_id": ["b1", None, "b2", None, "b3", None],
            "sales": [100.0, 100.0, 200.0, 200.0, 300.0, 300.0],
            "units": [10.0, 10.0, 20.0, 20.0, 30.0, 30.0],
        }
    )
    budget_ctx = inspect(budget_df, options=ProfileOptions(max_relationship_columns=2))
    # 2 temporals * 2 measures = 4 == 2**2 budget -> only a_id fits; b_id hits max_relationship_columns.
    b_metric = _metric(budget_ctx, "sales_per_b")
    assert any(
        "not checked for repeated timestamp-grain values because max_relationship_columns limited the metric-grain scan"
        in c
        for c in b_metric.caveats
    )


def test_unambiguous_and_entity_deduplicated_metrics_keep_existing_behavior():
    # 1. Unique timestamps produce no temporal ambiguity caveat.
    unique_ts = pd.DataFrame(
        {
            "date_time": pd.to_datetime(
                [
                    "2026-01-01 09:00",
                    "2026-01-01 10:00",
                    "2026-01-01 11:00",
                    "2026-01-01 12:00",
                    "2026-01-01 13:00",
                    "2026-01-01 14:00",
                ]
            ),
            "traffic_volume": [100.0, 100.0, 200.0, 300.0, 400.0, 500.0],
        }
    )
    unique_metric = _metric(inspect(unique_ts), "total_traffic_volume")
    assert unique_metric.sql == "SUM(traffic_volume)"
    assert not any("takes one distinct value per repeated" in c for c in unique_metric.caveats)

    # 2. Single constant timestamp across rows (distinct_count == 1) emits no temporal caveat.
    single_ts = pd.DataFrame(
        {
            "date_time": pd.to_datetime(["2026-01-01 09:00"] * 6),
            "region": ["r1", "r2", "r3", "r4", "r5", "r6"],
            "sales": [100.0, 200.0, 300.0, 400.0, 500.0, 600.0],
        }
    )
    single_metric = _metric(inspect(single_ts), "total_sales")
    assert single_metric.sql == "SUM(sales)"
    assert not any("takes one distinct value per repeated" in c for c in single_metric.caveats)

    # 3. Verified entity-constant measure keeps entity deduplication SQL without temporal caveat.
    entity_dedup = pd.DataFrame(
        {
            "order_id": [1, 1, 2, 2, 3, 3],
            "order_date": pd.to_datetime(
                [
                    "2026-01-01",
                    "2026-01-01",
                    "2026-01-02",
                    "2026-01-02",
                    "2026-01-03",
                    "2026-01-03",
                ]
            ),
            "item": ["a", "b", "c", "d", "e", "f"],
            "order_amount": [100.0, 100.0, 200.0, 200.0, 300.0, 300.0],
        }
    )
    dedup_ctx = inspect(entity_dedup)
    dedup_total = _metric(dedup_ctx, "total_order_amount")
    assert dedup_total.sql.startswith("WITH per_order AS (SELECT order_id, MAX(order_amount)")
    assert any("deduplicates to order_id grain" in c for c in dedup_total.caveats)
    assert not any("takes one distinct value per repeated" in c for c in dedup_total.caveats)

    # 4. Entity-by-hour panel where station_id varies within hour preserves SQL and warns conservatively.
    station_panel = pd.DataFrame(
        {
            "date_time": pd.to_datetime(
                [
                    "2026-01-01 09:00",
                    "2026-01-01 09:00",
                    "2026-01-01 10:00",
                    "2026-01-01 10:00",
                    "2026-01-01 11:00",
                    "2026-01-01 11:00",
                ]
            ),
            "station_id": ["s1", "s2", "s1", "s2", "s1", "s2"],
            "traffic_volume": [100.0, 100.0, 200.0, 200.0, 300.0, 300.0],
        }
    )
    st_ctx = inspect(station_panel)
    st_total = _metric(st_ctx, "total_traffic_volume")
    st_avg = _metric(st_ctx, "traffic_volume_per_station")
    assert st_total.sql == "SUM(traffic_volume)"
    assert st_avg.sql == "SUM(traffic_volume) / NULLIF(COUNT(DISTINCT station_id), 0)"
    assert any("takes one distinct value per repeated date_time" in c for c in st_total.caveats)
    assert any("takes one distinct value per repeated date_time" in c for c in st_avg.caveats)

    # 5. Single valid repeated timestamp (distinct_count == 1 among non-null rows) still triggers caveat.
    single_valid_repeating = pd.DataFrame(
        {
            "date_time": pd.to_datetime(
                ["2026-01-01 09:00", "2026-01-01 09:00", None, None, None, None]
            ),
            "traffic_volume": [100.0, 100.0, 200.0, 300.0, 400.0, 500.0],
        }
    )
    svr_metric = _metric(inspect(single_valid_repeating), "total_traffic_volume")
    assert svr_metric.sql == "SUM(traffic_volume)"
    assert any(
        "across 2 of 6 observed rows (4 missing date_time)" in c for c in svr_metric.caveats
    )

    # 6. Entity-filtered measure_per_entity respects WHERE entity_id IS NOT NULL.
    missing_entity_repeated_null = pd.DataFrame(
        {
            "date_time": pd.to_datetime(
                [
                    "2026-01-01 09:00",
                    "2026-01-01 09:00",
                    "2026-01-01 10:00",
                    "2026-01-01 10:00",
                    "2026-01-01 11:00",
                    "2026-01-01 11:00",
                ]
            ),
            "station_id": ["s1", None, "s2", None, "s3", None],
            "traffic_volume": [100.0, 100.0, 200.0, 200.0, 300.0, 300.0],
        }
    )
    mer_ctx = inspect(missing_entity_repeated_null)
    mer_total = _metric(mer_ctx, "total_traffic_volume")
    mer_avg = _metric(mer_ctx, "traffic_volume_per_station")
    assert mer_total.sql == "SUM(traffic_volume)"
    assert "CASE WHEN station_id IS NOT NULL" in mer_avg.sql
    assert any("takes one distinct value per repeated date_time" in c for c in mer_total.caveats)
    assert not any("confirm the intended observation grain" in c for c in mer_avg.caveats)

    # Reverse missing-entity case: excluding NULL entity_id removes the sole conflict, so per-entity is fully constant.
    excluded_conflict_df = pd.DataFrame(
        {
            "date_time": pd.to_datetime(
                [
                    "2026-01-01 09:00",
                    "2026-01-01 09:00",
                    "2026-01-01 10:00",
                    "2026-01-01 10:00",
                    "2026-01-01 11:00",
                    "2026-01-01 11:00",
                    "2026-01-01 12:00",
                    "2026-01-01 12:00",
                    "2026-01-01 13:00",
                    "2026-01-01 13:00",
                ]
            ),
            "station_id": ["s1", "s2", "s1", None, "s1", "s2", "s1", "s2", "s1", "s2"],
            "sales": [100.0, 100.0, 200.0, 250.0, 300.0, 300.0, 400.0, 400.0, 500.0, 500.0],
        }
    )
    ec_ctx = inspect(excluded_conflict_df)
    ec_total = _metric(ec_ctx, "total_sales")
    ec_avg = _metric(ec_ctx, "sales_per_station")
    assert any("across 4 of 5 repeated date_time timestamps" in c for c in ec_total.caveats)
    assert "CASE WHEN station_id IS NOT NULL" in ec_avg.sql
    assert any("takes one distinct value per repeated date_time across observed rows" in c for c in ec_avg.caveats)

    # Filtered entity temporal_distinct_count excludes all-NULL-entity hours.
    all_null_hour_df = pd.DataFrame(
        {
            "date_time": pd.to_datetime(
                [
                    "2026-01-01 09:00",
                    "2026-01-01 09:00",
                    "2026-01-01 10:00",
                    "2026-01-01 10:00",
                    "2026-01-01 11:00",
                    "2026-01-01 11:00",
                    "2026-01-01 12:00",
                    "2026-01-01 12:00",
                ]
            ),
            "station_id": ["s1", "s2", "s1", "s2", "s1", "s2", None, None],
            "traffic_volume": [100.0, 100.0, 200.0, 200.0, 300.0, 300.0, 400.0, 400.0],
        }
    )
    anh_ctx = inspect(all_null_hour_df)
    anh_avg = _metric(anh_ctx, "traffic_volume_per_station")
    anh_ev = next(ev for ev in anh_avg.evidence if ev.code == "measure_constant_per_temporal")
    assert anh_ev.details["temporal_distinct_count"] == 3
    assert anh_ev.details["paired_count"] == 6
    assert anh_ev.details["observed_count"] == 6


def test_nullable_large_int64_and_wide_table_beyond_metric_cap_preserve_temporal_accuracy():
    # 1. Nullable Int64 / UInt64 with pd.NA must not coerce >2**53 integers to float64 and erase conflicts.
    large_int_df = pd.DataFrame(
        {
            "date_time": pd.to_datetime(
                [
                    "2026-01-01 09:00",
                    "2026-01-01 09:00",
                    "2026-01-01 10:00",
                    "2026-01-01 10:00",
                    "2026-01-01 11:00",
                    "2026-01-01 11:00",
                    "2026-01-01 12:00",
                    "2026-01-01 12:00",
                    "2026-01-01 13:00",
                    "2026-01-01 13:00",
                    "2026-01-01 14:00",
                    "2026-01-01 14:00",
                ]
            ),
            "big_signed": pd.Series(
                [2**53, 2**53 + 1, 100, 100, 200, 200, 300, 300, 400, 400, 500, pd.NA],
                dtype="Int64",
            ),
            "big_unsigned": pd.Series(
                [2**53, 2**53 + 1, 100, 100, 200, 200, 300, 300, 400, 400, 500, pd.NA],
                dtype="UInt64",
            ),
        }
    )
    large_ctx = inspect(large_int_df)
    for col_name, m_name in (
        ("big_signed", "total_big_signed"),
        ("big_unsigned", "total_big_unsigned"),
    ):
        m = _metric(large_ctx, m_name)
        assert m.sql.startswith("SUM(")
        ev = next(e for e in m.evidence if e.code == "measure_partially_constant_per_temporal")
        assert ev.details["constant_timestamp_count"] == 4
        assert ev.details["conflicting_timestamp_count"] == 1
        sum_rec = next(
            r for r in large_ctx.get_column(col_name).recommendations if r.operation == "SUM"
        )
        assert sum_rec.disposition == "caution"

    # 2. Wide table (>20 metrics): columns excluded by _MAX_METRICS still keep SUM temporal guidance.
    wide_data: dict[str, object] = {
        "date_time": pd.to_datetime(
            [f"2026-01-01 {h:02d}:00" for h in range(10) for _ in range(2)]
        ),
    }
    vals = [float((h + 1) * 100) for h in range(10) for _ in range(2)]
    for i in range(24):
        wide_data[f"sales_amount_{i:02d}"] = vals
    wide_ctx = inspect(pd.DataFrame(wide_data))
    metric_cols = {m.columns[0] for m in wide_ctx.metrics if m.kind == "measure_total"}
    assert "sales_amount_23" not in metric_cols

    bounded = wide_ctx.to_context(max_chars=12000)
    assert "sales_amount_23" in bounded
    for line in bounded.splitlines():
        if "sales_amount_" in line and "Aggregations: SUM" in line:
            assert "takes one distinct value per repeated date_time" in line
            assert "confirm the intended observation grain before summing raw rows" in line
    md = wide_ctx.to_markdown()
    assert "sales_amount_23" in md
    assert "takes one distinct value per repeated date_time" in md
    assert "confirm the intended observation grain before summing raw rows" in md
    tail_col = next(c for c in wide_ctx.to_dict()["columns"] if c["name"] == "sales_amount_23")
    sum_rec = next(r for r in tail_col["recommendations"] if r["operation"] == "SUM")
    assert sum_rec["disposition"] == "caution"
    assert any(ev["code"] == "measure_constant_per_temporal" for ev in sum_rec["evidence"])

    # 3. Partially entity-covered measure defers to entity-grain SUM caution (#319).
    partial_ent_df = pd.DataFrame(
        {
            "order_id": [1, 1, 2, 2, None, None],
            "date_time": pd.to_datetime(
                [
                    "2026-01-01 09:00",
                    "2026-01-01 09:00",
                    "2026-01-01 10:00",
                    "2026-01-01 10:00",
                    "2026-01-01 11:00",
                    "2026-01-01 11:00",
                ]
            ),
            "sales_amount": [100.0, 100.0, 200.0, 200.0, 300.0, 300.0],
        }
    )
    pe_ctx = inspect(partial_ent_df)
    assert all(m.name != "total_sales_amount" for m in pe_ctx.metrics)
    pe_sum = next(
        r for r in pe_ctx.get_column("sales_amount").recommendations if r.operation == "SUM"
    )
    assert pe_sum.disposition == "caution"
    assert pe_sum.evidence[-1].code == "observed_repeated_measure_grain"
    assert "Avoid summing raw rows" in pe_ctx.to_markdown()
    assert "Avoid summing raw rows" in pe_ctx.to_context(max_chars=5000)

    # 4. Wide table (>20 metrics) preserves secondary temporal conflict+missing and distinct skip reasons.
    class _UnhashableDate(date):
        __hash__ = None

    sec_wide: dict[str, object] = {
        "a_time": pd.to_datetime(
            [
                "2026-01-01 09:00",
                "2026-01-01 09:00",
                "2026-01-01 10:00",
                "2026-01-01 10:00",
                "2026-01-01 11:00",
                "2026-01-01 11:00",
                "2026-01-01 12:00",
                "2026-01-01 12:30",
                "2026-01-01 13:00",
                "2026-01-01 13:00",
                "2026-01-01 14:00",
                "2026-01-01 14:00",
            ]
        ),
        "b_time": pd.to_datetime(
            [
                "2026-01-02 09:00",
                "2026-01-02 09:00",
                "2026-01-02 10:00",
                "2026-01-02 10:00",
                "2026-01-02 11:00",
                "2026-01-02 11:00",
                "2026-01-02 12:00",
                "2026-01-02 12:00",
                "2026-01-02 13:00",
                "2026-01-02 13:00",
                None,
                None,
            ]
        ),
    }
    sec_vals = [100.0, 100.0, 200.0, 200.0, 300.0, 300.0, 400.0, 450.0, 500.0, 500.0, 600.0, 600.0]
    for i in range(25):
        sec_wide[f"sales_amount_{i:02d}"] = sec_vals
    sec_wide_ctx = inspect(pd.DataFrame(sec_wide))
    assert all(m.columns != ("sales_amount_24",) for m in sec_wide_ctx.metrics if m.kind == "measure_total")
    sec_md = sec_wide_ctx.to_markdown()
    assert "also on b_time (4/5 repeated timestamps, 10/12 observed rows)" in sec_md
    sec_compact = sec_wide_ctx.to_context(max_chars=18000)
    assert "also on b_time (4/5 repeated timestamps, 10/12 observed rows)" in sec_compact
    col24_dict = next(c for c in sec_wide_ctx.to_dict()["columns"] if c["name"] == "sales_amount_24")
    rec24_sum = next(r for r in col24_dict["recommendations"] if r["operation"] == "SUM")
    assert rec24_sum["disposition"] == "caution"
    assert any("b_time (4/5 repeated timestamps, 10/12 observed rows)" in ev["statement"] for ev in rec24_sum["evidence"])

    # Simultaneous global skip + unhashable repeating temporal column keeps both unchecked reasons.
    global_plus_unhashable = pd.DataFrame(
        {
            "event_date": [
                _UnhashableDate(2026, 1, 1),
                _UnhashableDate(2026, 1, 1),
                _UnhashableDate(2026, 1, 2),
                _UnhashableDate(2026, 1, 2),
                _UnhashableDate(2026, 1, 3),
                _UnhashableDate(2026, 1, 3),
            ],
            "station_id": ["s1", None, "s2", None, "s3", None],
            "sales": [100.0, 100.0, 200.0, 200.0, 300.0, 300.0],
        }
    )
    for opt, label_substr in (
        (ProfileOptions(max_exact_rows=4), "exceeds max_exact_rows"),
        (ProfileOptions(max_relationship_columns=0), "max_relationship_columns is 0"),
    ):
        g_ctx = inspect(global_plus_unhashable, options=opt)
        for m_name in ("total_sales", "sales_per_station"):
            gm = _metric(g_ctx, m_name)
            assert any(label_substr in c for c in gm.caveats)
            assert any("due to unsupported timestamp values" in c for c in gm.caveats)
        g_md = g_ctx.to_markdown()
        assert "repeated timestamps unchecked (unsupported)—verify grain" in g_md
        g_sales_col = next(c for c in g_ctx.to_dict()["columns"] if c["name"] == "sales")
        g_sum_rec = next(r for r in g_sales_col["recommendations"] if r["operation"] == "SUM")
        assert g_sum_rec["disposition"] == "recommended"
        assert any("due to unsupported timestamp values" in ev["statement"] for ev in g_sum_rec["evidence"])


def test_running_total_with_repeated_panel_keeps_running_total_caution():
    rt_df = pd.DataFrame(
        {
            "date_time": pd.to_datetime(
                [
                    "2026-01-01",
                    "2026-01-01",
                    "2026-01-02",
                    "2026-01-02",
                    "2026-01-03",
                    "2026-01-03",
                ]
            ),
            "region_id": ["r1", "r2", "r1", "r2", "r1", "r2"],
            "cumulative_sales": [100.0, 100.0, 200.0, 200.0, 300.0, 300.0],
        }
    )
    rt_ctx = inspect(rt_df)
    rt_sum = next(
        r for r in rt_ctx.get_column("cumulative_sales").recommendations if r.operation == "SUM"
    )
    assert rt_sum.disposition == "caution"
    assert any(ev.code == "observed_running_total" for ev in rt_sum.evidence)
    assert not any(ev.code == "measure_constant_per_temporal" for ev in rt_sum.evidence)


def test_pyarrow_float_unmasked_nan_does_not_suppress_temporal_caution(monkeypatch):
    pa = pytest.importorskip("pyarrow")
    ts = pd.to_datetime(
        [
            "2026-01-01 09:00",
            "2026-01-01 09:00",
            "2026-01-01 10:00",
            "2026-01-01 10:00",
            "2026-01-01 11:00",
            "2026-01-01 11:00",
            "2026-01-01 12:00",
            "2026-01-01 12:00",
            "2026-01-01 13:00",
            "2026-01-01 13:00",
        ]
    )
    pure_nan_values = [
        100.0, 100.0,
        200.0, 200.0,
        300.0, 300.0,
        float("nan"), float("nan"),
        float("nan"), float("nan"),
    ]
    mixed_null_nan_values = [
        100.0, 100.0,
        200.0, 200.0,
        300.0, 300.0,
        None, float("nan"),
        float("nan"), float("nan"),
    ]
    series_cases = [
        pd.Series(pa.array(pure_nan_values, type=pa.float64()), dtype=pd.ArrowDtype(pa.float64())),
        pd.Series(pa.array(mixed_null_nan_values, type=pa.float64()), dtype=pd.ArrowDtype(pa.float64())),
        pd.Series(pd.array([100.0, 100.0, 200.0, 200.0, 300.0, 300.0, pd.NA, float("nan"), float("nan"), float("nan")], dtype="Float64")),
    ]
    for s in series_cases:
        ctx = inspect(pd.DataFrame({"date_time": ts, "sales_amount": s}))
        metric = _metric(ctx, "total_sales_amount")
        assert metric.sql.startswith("SUM(")
        ev = next(e for e in metric.evidence if e.code == "measure_constant_per_temporal")
        assert ev.details["constant_timestamp_count"] == 3
        assert ev.details["conflicting_timestamp_count"] == 0
        sum_rec = next(
            r for r in ctx.get_column("sales_amount").recommendations if r.operation == "SUM"
        )
        assert sum_rec.disposition == "caution"

    # Simulate pandas 2.1 object-array conversion when an Arrow float column contains nulls + NaNs.
    from oribi.profiling import relationships as rel_mod

    object_fallback = np.array(
        [100.0, 100.0, 200.0, 200.0, 300.0, 300.0, pd.NA, float("nan"), float("nan"), float("nan")],
        dtype=object,
    )
    monkeypatch.setattr(rel_mod, "_measure_values_array", lambda _series: object_fallback)
    ctx_obj = inspect(pd.DataFrame({"date_time": ts, "sales_amount": series_cases[1]}))
    metric_obj = _metric(ctx_obj, "total_sales_amount")
    assert metric_obj.sql.startswith("SUM(")
    ev_obj = next(e for e in metric_obj.evidence if e.code == "measure_constant_per_temporal")
    assert ev_obj.details["constant_timestamp_count"] == 3
    assert ev_obj.details["conflicting_timestamp_count"] == 0
    sum_rec_obj = next(
        r for r in ctx_obj.get_column("sales_amount").recommendations if r.operation == "SUM"
    )
    assert sum_rec_obj.disposition == "caution"


def test_object_mixed_numpy_scalar_measure_is_row_order_invariant():
    ts = pd.to_datetime(
        [
            "2026-01-01 09:00",
            "2026-01-01 09:00",
            "2026-01-01 09:00",
            "2026-01-01 10:00",
            "2026-01-01 10:00",
            "2026-01-01 10:00",
            "2026-01-01 11:00",
            "2026-01-01 11:00",
            "2026-01-01 12:00",
            "2026-01-01 12:00",
            "2026-01-01 13:00",
            "2026-01-01 13:00",
        ]
    )
    order_float_last = pd.Series(
        [
            np.int64(2**53 + 1), np.int64(2**53), np.float64(2**53),
            np.int64(2**53 + 1), np.int64(2**53), np.float64(2**53),
            100.0, 100.0,
            200.0, 200.0,
            300.0, 300.0,
        ],
        dtype=object,
    )
    order_float_first = pd.Series(
        [
            np.float64(2**53), np.int64(2**53 + 1), np.int64(2**53),
            np.float64(2**53), np.int64(2**53 + 1), np.int64(2**53),
            100.0, 100.0,
            200.0, 200.0,
            300.0, 300.0,
        ],
        dtype=object,
    )
    for series in (order_float_last, order_float_first):
        ctx = inspect(pd.DataFrame({"date_time": ts, "amount": series}))
        metric = _metric(ctx, "total_amount")
        assert metric.sql.startswith("SUM(")
        assert not any(
            ev.code in {"measure_constant_per_temporal", "measure_partially_constant_per_temporal"}
            for ev in metric.evidence
        )
        assert not any("confirm the intended observation grain" in c for c in metric.caveats)
        sum_rec = next(
            r for r in ctx.get_column("amount").recommendations if r.operation == "SUM"
        )
        assert sum_rec.disposition == "recommended"
