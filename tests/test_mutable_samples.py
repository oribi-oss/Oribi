"""An inspection result must keep its samples when a source cell changes."""

import pandas as pd
import pytest

from oribi import inspect


@pytest.mark.parametrize("factory", [bytearray, set])
@pytest.mark.parametrize("nested", [False, True])
def test_samples_detach_mutable_builtins(factory, nested):
    source = factory([65, 66, 67])
    cell = {"values": [source, (source,)]} if nested else source
    frame = pd.DataFrame({"payload": pd.Series([cell], dtype=object)})
    context = inspect(frame)
    before = context.to_dict(include_values=True)
    local = context.to_json(include_values=True)
    markdown = context.to_markdown(include_values=True)
    compact = context.to_context(include_values=True)

    source.clear()

    sample, count = context.get_column("payload").statistics.top_values[0]
    assert count == 1
    snapshot = sample["values"][0] if nested else sample
    assert type(snapshot) is factory
    assert snapshot == factory([65, 66, 67])
    assert snapshot is not source
    if nested:
        assert snapshot is sample["values"][1][0]
    assert context.to_dict(include_values=True) == before
    assert context.to_json(include_values=True) == local
    assert context.to_markdown(include_values=True) == markdown
    assert context.to_context(include_values=True) == compact
    assert context.to_dict()["columns"][0]["statistics"]["top_values"] == []


def test_snapshot_avoids_user_defined_copy_hooks():
    from oribi.profiling.columns import _snapshot_top_value

    class CustomSet(set):
        def copy(self):
            raise AssertionError("custom copy should not run during profiling")

    class CustomBuffer(bytearray):
        def copy(self):
            raise AssertionError("custom copy should not run during profiling")

    for value in (CustomSet([1]), CustomBuffer(b"x")):
        assert _snapshot_top_value(value, {}) is value
