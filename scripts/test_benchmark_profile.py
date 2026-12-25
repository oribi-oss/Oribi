"""Opt-in checks for the benchmark harness. No timing thresholds or large frames."""

import json

import pandas as pd
import pytest

from scripts import benchmark_profile as bench


@pytest.mark.parametrize("case", bench.CASES)
@pytest.mark.parametrize("rows", [1, 101])
def test_workloads_are_reproducible(case, rows):
    build = bench.CASES[case]
    first = build(rows)
    assert len(first) == rows
    pd.testing.assert_frame_equal(first, build(rows))


def test_orders_requires_two_columns_for_a_line():
    frame = bench.orders(21)
    assert frame.order_id.duplicated().any()
    assert frame.line_id.duplicated().any()
    assert not frame.duplicated(["order_id", "line_id"]).any()
    assert frame.amount.isna().any()
    assert frame.amount.notna().any()


def test_temporal_gaps_are_independent_of_row_order():
    frame = bench.temporal(202)
    assert frame.recorded_at.is_monotonic_decreasing
    intervals = frame.recorded_at.sort_values().diff().dropna()
    assert (intervals == pd.Timedelta(minutes=2)).sum() == 2
    assert (intervals == pd.Timedelta(minutes=1)).sum() == 199


def test_sparse_workload_uses_implicit_fills():
    frame = bench.sparse(101)
    assert frame.state.sparse.fill_value == "idle"
    assert frame.state.sparse.npoints == 2
    assert frame.quantity.sparse.npoints == 2


def test_clock_samples_exclude_workload_setup(monkeypatch):
    ticks = iter([0, 2_000_000, 5_000_000, 9_000_000])
    monkeypatch.setattr(bench, "perf_counter_ns", lambda: next(ticks))
    assert bench._timings(lambda: None, 2) == [2, 4]


def test_renderers_reuse_the_untimed_profile(monkeypatch):
    calls = []
    original = bench.inspect

    def record(*args, **kwargs):
        calls.append(kwargs["options"])
        return original(*args, **kwargs)

    monkeypatch.setattr(bench, "inspect", record)
    options = bench.ProfileOptions(max_exact_rows=10)
    result = bench.benchmark("orders", 11, options, ["context", "json", "markdown"], 1, False)
    assert calls == [options]
    assert result["exact_row_limit_exceeded"]
    assert set(result["stages"]) == {"context", "json", "markdown"}


def test_measurement_releases_tracer_after_failure():
    if bench.tracemalloc.is_tracing():
        pytest.skip("already tracing allocations outside this test")

    def fail():
        assert bench.tracemalloc.is_tracing()
        raise ValueError("profile failed")

    with pytest.raises(ValueError, match="profile failed"):
        bench._peak_bytes(fail)
    assert not bench.tracemalloc.is_tracing()


def test_memory_probe_does_not_stop_external_tracer(monkeypatch):
    monkeypatch.setattr(bench.tracemalloc, "is_tracing", lambda: True)
    monkeypatch.setattr(bench.tracemalloc, "stop", lambda: pytest.fail("external tracer stopped"))
    with pytest.raises(RuntimeError, match="existing tracemalloc"):
        bench._peak_bytes(lambda: None)


def test_json_sweep_keeps_results_in_requested_order(capsys):
    bench.main([
        "--rows", "9", "--rows", "8", "--max-exact-rows", "8", "--case", "orders",
        "--stage", "inspect", "--stage", "inspect", "--repeat", "1", "--json",
    ])
    result = json.loads(capsys.readouterr().out)
    assert result["environment"]["pandas"] == pd.__version__
    assert result["options"]["max_exact_rows"] == 8
    large, small = result["results"]
    assert (large["rows"], small["rows"]) == (9, 8)
    assert large["exact_row_limit_exceeded"]
    assert not small["exact_row_limit_exceeded"]
    for measurement in result["results"]:
        assert list(measurement["stages"]) == ["inspect"]
        timing = measurement["stages"]["inspect"]
        assert timing["samples_ms"] == [timing["median_ms"]]
        assert timing["peak_traced_bytes"] is None


@pytest.mark.parametrize("flag", ["--repeat", "--rows", "--max-exact-rows"])
def test_nonpositive_settings_fail_before_profiling(flag, capsys):
    with pytest.raises(SystemExit) as exc:
        bench.main([flag, "0"])
    assert exc.value.code == 2
    assert "positive integer" in capsys.readouterr().err
