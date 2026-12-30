"""Masked entries must stay missing even when users opt in to local samples."""

import json

import numpy as np
import pandas as pd
import pytest

from oribi import inspect


def _profile(sample):
    frame = pd.DataFrame({"signal": pd.Series([sample], dtype=object)})
    return inspect(frame)


def _check_exports(context, expected):
    exported = context.to_dict(include_values=True)
    assert exported["columns"][0]["statistics"]["top_values"] == [[expected, 1]]
    assert json.loads(context.to_json(include_values=True)) == exported

    default = context.to_dict()
    assert default["columns"][0]["statistics"]["top_values"] == []
    assert json.loads(context.to_json()) == default


@pytest.mark.parametrize(
    ("shape", "expected"),
    [
        ((), None),
        ((1,), [None]),
        ((1, 1), [[None]]),
        ((1, 1, 1), None),
    ],
)
@pytest.mark.parametrize(
    ("dtype", "payload"),
    [
        ("datetime64[ns]", 12345),
        ("timedelta64[M]", 19),
        ("timedelta64[ns]", -98765),
        ("int64", 7654321),
        ("float64", 55.25),
        ("bool", True),
        ("U12", "hidden"),
        ("object", "private"),
    ],
)
def test_masked_singleton_does_not_export_underlying_item(dtype, payload, shape, expected):
    sample = np.ma.array([payload], dtype=dtype, mask=[True]).reshape(shape)
    context = _profile(sample)
    _check_exports(context, expected)
    # Neither inspection nor either export may change the input buffer or mask.
    assert sample.data.flat[0] == np.asarray(payload, dtype=dtype)[()]
    assert sample.mask.all()


@pytest.mark.parametrize("container", ["list", "mapping", "tuple"])
def test_masked_scalar_in_nested_sample(container):
    entry = np.ma.masked
    if container == "mapping":
        value = {"first": entry, "last": 7}
        expected = {"first": None, "last": 7}
    else:
        value = (entry, 7) if container == "tuple" else [entry, 7]
        expected = [None, 7]
    _check_exports(_profile(value), expected)


@pytest.mark.parametrize(
    ("values", "mask", "expected"),
    [
        ([0, 17, 2], [False, True, False], [0, None, 2]),
        ([[True, False]], [[True, False]], [[None, False]]),
        ([[1.25], [9.5]], [[False], [True]], [[1.25], [None]]),
        ([np.inf, 1.5, np.nan], [False, False, True], [None, 1.5, None]),
    ],
)
def test_partial_numeric_masks_preserve_visible_values(values, mask, expected):
    sample = np.ma.array(values, mask=mask)
    _check_exports(_profile(sample), expected)


@pytest.mark.parametrize("mask", [np.ma.nomask, [False]])
def test_unmasked_numeric_singleton_keeps_value_and_nesting(mask):
    sample = np.ma.array([42], mask=mask)
    _check_exports(_profile(sample), [42])


@pytest.mark.parametrize("dtype", ["int64", "datetime64[ns]", "timedelta64[us]"])
def test_unmasking_source_after_inspection_does_not_change_report(dtype):
    source = np.ma.array([45678], dtype=dtype, mask=[True])
    context = _profile(source)
    snapshot, count = context.get_column("signal").statistics.top_values[0]
    assert count == 1
    assert isinstance(snapshot, np.ma.MaskedArray)
    assert not np.shares_memory(snapshot.data, source.data)
    assert not np.shares_memory(snapshot.mask, source.mask)
    before = context.to_json(include_values=True)
    before_markdown = context.to_markdown(include_values=True)
    before_compact = context.to_context(include_values=True)

    source.mask[0] = False
    source[0] = 99

    assert snapshot.mask[0]
    assert context.to_json(include_values=True) == before
    assert context.to_markdown(include_values=True) == before_markdown
    assert context.to_context(include_values=True) == before_compact
    _check_exports(context, [None])


def test_nested_masks_keep_shared_snapshot_without_retaining_source():
    source = np.ma.array([11, 12], mask=[True, False])
    context = _profile({"a": source, "b": [source]})
    snapshot, _ = context.get_column("signal").statistics.top_values[0]
    assert snapshot["a"] is snapshot["b"][0]
    assert snapshot["a"] is not source
    source.mask[:] = [False, True]
    source.data[:] = 77
    _check_exports(context, {"a": [None, 12], "b": [[None, 12]]})


def test_masked_object_does_not_visit_hidden_payload():
    class Hidden:
        def item(self):
            raise AssertionError("must not unwrap the hidden object")

    sample = np.ma.array([Hidden()], dtype=object, mask=[True])
    _check_exports(_profile({"reading": sample}), {"reading": [None]})


@pytest.mark.parametrize("dtype", ["datetime64[ns]", "timedelta64[ns]"])
def test_plain_temporal_array_is_stable_when_source_changes(dtype):
    source = np.array([12345], dtype=dtype)
    context = _profile(source)
    before = context.to_json(include_values=True)

    source[0] = 99

    snapshot, _ = context.get_column("signal").statistics.top_values[0]
    assert not np.shares_memory(snapshot, source)
    assert snapshot[0] == np.asarray(12345, dtype=dtype)[()]
    assert context.to_json(include_values=True) == before
