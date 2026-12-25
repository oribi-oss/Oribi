"""Time Oribi on reproducible synthetic frames. Run as python -m scripts.benchmark_profile."""

import argparse
import gc
import json
import platform
import statistics
import sys
import tracemalloc
from collections.abc import Callable, Sequence
from dataclasses import asdict
from time import perf_counter_ns
from typing import Any

import numpy as np
import pandas as pd

import oribi
from oribi import ProfileOptions, inspect


def orders(rows: int) -> pd.DataFrame:
    """Repeated order IDs, distinct line items, categorical dimensions and missing amounts."""
    positions = np.arange(rows)
    order = positions // 4
    amounts = pd.Series((positions * 73 % 10007) / 100, dtype="Float64")
    amounts.iloc[::37] = pd.NA
    return pd.DataFrame({
        "order_id": order + 1000,
        "line_id": positions % 4 + 1,
        "customer_id": order % 503,
        "region": pd.Categorical.from_codes(order % 4, ["east", "west", "north", "south"]),
        "amount": amounts,
        "quantity": positions * 13 % 19 + 1,
    })


def temporal(rows: int) -> pd.DataFrame:
    """Regular minute readings with known gaps, presented in reverse order."""
    times = pd.date_range("2020-01-01", periods=rows, freq="min", tz="UTC")
    offsets = pd.to_timedelta(np.arange(rows) // 97, unit="min")
    return pd.DataFrame({
        "recorded_at": (times + offsets)[::-1],
        "temperature": np.sin(np.arange(rows) / 50) * 10 + 15,
    })


def wide(rows: int) -> pd.DataFrame:
    """Enough dimensions to exercise the default relationship-column limit."""
    positions = np.arange(rows)
    return pd.DataFrame({
        f"group_{i}": pd.Categorical(positions % (i + 2)) for i in range(48)
    })


def sparse(rows: int) -> pd.DataFrame:
    """Compare sparse object metadata and implicit fills with dense profiling."""
    positions = np.arange(rows)
    states = np.where(positions % 100 == 0, "active", "idle")
    return pd.DataFrame({
        "state": pd.arrays.SparseArray(states, dtype=pd.SparseDtype(object, "idle")),
        "quantity": pd.arrays.SparseArray(np.where(positions % 53 == 0, 1, 0)),
    })


def high_cardinality(rows: int) -> pd.DataFrame:
    """High-cardinality text with ties for the last top-k slot."""
    return pd.DataFrame({
        "reference": [f"ref-{i // 2:08d}" for i in range(rows)],
        "state": [f"state-{i % 17}" for i in range(rows)],
    })


CASES = {
    "orders": orders,
    "temporal": temporal,
    "wide": wide,
    "sparse": sparse,
    "text": high_cardinality,
}
STAGES = ("inspect", "json", "context", "markdown")


def _timings(run: Callable[[], Any], repeat: int) -> list[float]:
    """Time only the operation. Drop the result outside each timed interval."""
    samples = []
    for _ in range(repeat):
        gc.collect()
        start = perf_counter_ns()
        result = run()
        elapsed = perf_counter_ns() - start
        del result
        samples.append(elapsed / 1_000_000)
    return samples


def _peak_bytes(run: Callable[[], Any]) -> int:
    """Measure a separate invocation so allocation tracing cannot distort timings."""
    if tracemalloc.is_tracing():
        raise RuntimeError("Run --memory without an existing tracemalloc session")
    gc.collect()
    tracemalloc.start()
    try:
        run()
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


def benchmark(
    case: str,
    rows: int,
    options: ProfileOptions,
    stages: Sequence[str],
    repeat: int,
    memory: bool,
) -> dict[str, Any]:
    frame = CASES[case](rows)

    def profile():
        return inspect(frame, options=options)

    # This untimed inspection also supplies the snapshot shared by all renderers.
    context = profile()
    operations = {
        "inspect": profile,
        "json": context.to_json,
        "context": context.to_context,
        "markdown": context.to_markdown,
    }
    results = {}
    for stage in stages:
        run = operations[stage]
        if stage != "inspect":
            run()
        samples = _timings(run, repeat)
        results[stage] = {
            "median_ms": statistics.median(samples),
            "samples_ms": samples,
            "peak_traced_bytes": _peak_bytes(run) if memory else None,
        }

    return {
        "case": case,
        "rows": len(frame),
        "columns": len(frame.columns),
        "exact_row_limit_exceeded": context.profile.exact_row_limit_exceeded,
        "warning_count": len(context.warnings),
        "metric_count": len(context.metrics),
        "stages": results,
    }


def _positive(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return value


def _table(report: dict[str, Any]) -> str:
    versions = report["environment"]
    lines = [
        "  ".join(f"{name} {version}" for name, version in versions.items()),
        f"Median of {report['repeat']} runs, max_exact_rows={report['options']['max_exact_rows']}",
        f"{'case':<10} {'rows':>9} {'cols':>4} {'over limit':>10} {'stage':<10} "
        f"{'median ms':>11} {'traced MiB':>11}",
    ]
    for result in report["results"]:
        for stage, timing in result["stages"].items():
            peak = timing["peak_traced_bytes"]
            memory = "-" if peak is None else f"{peak / (1024 ** 2):.2f}"
            over = "yes" if result["exact_row_limit_exceeded"] else "no"
            lines.append(
                f"{result['case']:<10} {result['rows']:>9} {result['columns']:>4} "
                f"{over:>10} {stage:<10} {timing['median_ms']:>11.3f} {memory:>11}"
            )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", action="append", choices=CASES, help="repeat to select several")
    parser.add_argument("--stage", action="append", choices=STAGES, help="default: inspect only")
    parser.add_argument("--rows", type=_positive, action="append", help="repeat for a size sweep")
    parser.add_argument("--repeat", type=_positive, default=5)
    parser.add_argument("--max-exact-rows", type=_positive, default=ProfileOptions().max_exact_rows)
    parser.add_argument("--memory", action="store_true", help="trace Python allocations separately")
    parser.add_argument("--json", action="store_true", help="include all timing samples")
    args = parser.parse_args(argv)
    if args.memory and tracemalloc.is_tracing():
        parser.error("--memory needs a fresh tracemalloc session")

    options = ProfileOptions(max_exact_rows=args.max_exact_rows)
    cases = list(dict.fromkeys(args.case or ["orders"]))
    sizes = list(dict.fromkeys(args.rows or [10_000]))
    stages = list(dict.fromkeys(args.stage or ["inspect"]))
    report = {
        "environment": {
            "python": platform.python_version(),
            "platform": sys.platform,
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "oribi": oribi.__version__,
        },
        "repeat": args.repeat,
        "options": asdict(options),
        "results": [
            benchmark(case, rows, options, stages, args.repeat, args.memory)
            for case in cases for rows in sizes
        ],
    }
    print(json.dumps(report, indent=2, allow_nan=False) if args.json else _table(report))


if __name__ == "__main__":
    main()
