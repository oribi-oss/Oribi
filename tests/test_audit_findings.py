import sqlite3
from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

from oribi import inspect


def test_dedup_per_entity_excludes_null_entity_from_numerator():
    df = pd.DataFrame({
        "order_id": [1, 1, 2, 2, 3, 3, None],
        "customer_id": ["C1", "C1", "C2", "C2", None, None, "C3"],
        "order_revenue": [100.0, 100.0, 200.0, 200.0, 300.0, 300.0, None],
    })
    ctx = inspect(df)
    metric = next(m for m in ctx.metrics if m.name == "order_revenue_per_customer")
    conn = sqlite3.connect(":memory:")
    df.to_sql("dataset", conn, index=False)
    assert conn.execute(metric.sql).fetchone()[0] == pytest.approx(100.0)


def test_dedup_per_entity_non_determinant_excludes_null_entity_from_numerator():
    df = pd.DataFrame({
        "order_id": [1, 1, 2, 2, 3, 3],
        "customer_id": ["C1", "C1", "C2", "C3", None, None],
        "order_revenue": [100.0, 100.0, 200.0, 200.0, 300.0, 300.0],
    })
    ctx = inspect(df)
    metric = next(m for m in ctx.metrics if m.name == "order_revenue_per_customer")
    conn = sqlite3.connect(":memory:")
    df.to_sql("dataset", conn, index=False)
    assert conn.execute(metric.sql).fetchone()[0] == pytest.approx(100.0)


@pytest.mark.parametrize("col_name", ["account_num", "account_no", "account_code", "zip_code", "product_code"])
def test_nullable_float_upcast_integer_id_not_classified_as_measure(col_name):
    df = pd.DataFrame({
        col_name: [1001, 1002, 1003, 1004, 1005, np.nan],
        "revenue": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
    })
    col = inspect(df).get_column(col_name)
    assert col.semantic.role == "identifier"


def test_nullable_int64_soft_identifier_not_classified_as_measure():
    df = pd.DataFrame({
        "account_num": pd.Series([1001, 1002, 1003, 1004, 1005, pd.NA], dtype="Int64"),
        "revenue": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
    })
    assert inspect(df).get_column("account_num").semantic.role in {"identifier", "unknown"}


def test_empty_dataframe_integer_column_is_unknown():
    df = pd.DataFrame({
        "order_id": pd.Series([], dtype="int64"),
        "quantity": pd.Series([], dtype="int64"),
    })
    ctx = inspect(df)
    assert ctx.get_column("order_id").semantic.role == "unknown"
    assert ctx.get_column("quantity").semantic.role == "unknown"


def test_single_row_measures_do_not_produce_estimated_grain():
    df = pd.DataFrame({"quantity": [5], "price": [10]})
    ctx = inspect(df)
    assert ctx.grain.status == "undetermined"
    assert ctx.get_column("quantity").semantic.role != "dimension"
    assert ctx.get_column("price").semantic.role != "dimension"


def test_negative_float_unknown_column_not_selected_as_grain():
    df = pd.DataFrame({
        "customer_id": [-1.5, -2.7, 3.1, 4.9, 5.2],
        "amount": [10.0, 20.0, 30.0, 40.0, 50.0],
    })
    ctx = inspect(df)
    assert ctx.grain.status == "undetermined"


def test_dict_column_not_classified_as_text_dimension():
    df = pd.DataFrame({
        "id": [1, 2, 3, 4],
        "payload": [{"a": 1}, {"b": 2}, {"a": 1}, {"c": 3}],
    })
    col = inspect(df).get_column("payload")
    assert col.logical_type == "unknown"
    assert col.semantic.role == "unknown"
