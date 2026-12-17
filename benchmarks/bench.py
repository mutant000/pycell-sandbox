"""Micro-benchmarks for pycell-sandbox. Standard library only; prints Markdown.

    PYTHONPATH=src python3 benchmarks/bench.py [--quick]
"""

from __future__ import annotations

import argparse
import os
import platform
import statistics
import subprocess
import sys
import time

from pycell_sandbox import Sandbox, SandboxPolicy, SandboxPool, Status, __version__


def summarize(samples: list[float]) -> tuple[str, str]:
    """p50 and p95, formatted."""
    p95 = statistics.quantiles(samples, n=20, method="inclusive")[18]
    return tuple(f"{s * 1e3:.1f} ms" if s >= 1e-3 else f"{s * 1e6:.0f} µs"
                 for s in (statistics.median(samples), p95))


def cpu_name() -> str:
    try:
        if sys.platform == "darwin":
            out = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True)
            return out.stdout.strip()
        with open("/proc/cpuinfo") as f:
            return next(line.split(":", 1)[1].strip() for line in f if line.startswith("model name"))
    except (OSError, StopIteration):
        return platform.processor() or "unknown CPU"


def bench_cold_start(n: int) -> list[float]:
    samples = []
    for _ in range(n):
        started = time.perf_counter()
        sandbox = Sandbox().start()
        samples.append(time.perf_counter() - started)
        sandbox.close()
    return samples


def bench_round_trip(n: int, code: str) -> list[float]:
    samples = []
    with Sandbox() as sandbox:
        for _ in range(50):
            sandbox.run(code)
        for _ in range(n):
            started = time.perf_counter()
            result = sandbox.run(code)
            samples.append(time.perf_counter() - started)
            assert result.ok, result
    return samples


def bench_rebuild(n: int, history: int, timeout: float) -> list[float]:
    """Time from the deadline to run() returning: kill, reap, respawn, replay."""
    samples = []
    with Sandbox(SandboxPolicy(timeout_s=timeout)) as sandbox:
        for i in range(history):
            sandbox.run(f"v{i} = {i}")
        for _ in range(n):
            started = time.perf_counter()
            result = sandbox.run("while True: pass")
            samples.append(time.perf_counter() - started - timeout)
            assert result.status is Status.TIMEOUT and result.restarted, result
    return samples


def bench_pool(jobs: int, cells: int, workers: int) -> float:
    """Cells per second, each job in a fresh sandbox (start-up included)."""
    batch = [["total = 0"] + ["total += sum(range(1000))"] * (cells - 1) for _ in range(jobs)]
    started = time.perf_counter()
    with SandboxPool(max_workers=workers) as pool:
        results = pool.run_many(batch)
    elapsed = time.perf_counter() - started
    assert all(r.ok for job in results for r in job)
    return jobs * cells / elapsed


def bench_hook_overhead(calls: int) -> tuple[float, float]:
    """Mean cost of open(os.devnull).close() in microseconds: plain interpreter vs sandbox."""
    loop = (
        "import os, time\n"
        "started = time.perf_counter()\n"
        f"for _ in range({calls}):\n"
        "    open(os.devnull).close()\n"
    )
    mean = f"(time.perf_counter() - started) / {calls} * 1e6"
    plain = subprocess.run([sys.executable, "-I", "-c", f"{loop}print({mean})"],
                           capture_output=True, text=True, check=True)
    with Sandbox() as sandbox:
        sandboxed = float(sandbox.run(loop + mean).value)
    return float(plain.stdout), sandboxed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quick", action="store_true", help="fewer iterations, for CI smoke runs")
    args = parser.parse_args()
    scale = 0.1 if args.quick else 1.0

    def n(count: int) -> int:
        return max(5, int(count * scale))

    workers = os.cpu_count() or 1

    print(f"pycell-sandbox {__version__}, Python {platform.python_version()} "
          f"({platform.python_implementation()}), {platform.platform()}")
    print(f"{cpu_name()}, {workers} logical CPUs\n")
    print("| Measurement | p50 | p95 | n |")
    print("|---|---:|---:|---:|")
    rows = [
        ("Cold start: spawn + setup + ready", bench_cold_start(n(100))),
        ("Round trip, `x = 1`", bench_round_trip(n(2000), "x = 1")),
        ("Round trip, a line of stdout and a value", bench_round_trip(n(2000), "i = 7\nprint(i)\ni")),
        ("Timeout recovery: kill + respawn, empty history", bench_rebuild(n(30), 0, 0.2)),
        ("Timeout recovery: kill + respawn + replay 20 cells", bench_rebuild(n(30), 20, 0.2)),
    ]
    for label, samples in rows:
        p50, p95 = summarize(samples)
        print(f"| {label} | {p50} | {p95} | {len(samples)} |")

    print("\n| Throughput (`SandboxPool`, max_workers = CPUs) | Cells/s |")
    print("|---|---:|")
    for jobs, cells in ((n(200), 1), (n(200), 20)):
        print(f"| {jobs} jobs x {cells} cell{'s' if cells > 1 else ''}, fresh sandbox per job "
              f"| {bench_pool(jobs, cells, workers):,.0f} |")

    plain, sandboxed = bench_hook_overhead(n(20000))
    print(f"\n`open(os.devnull).close()`: {plain:.2f} µs plain, {sandboxed:.2f} µs sandboxed "
          f"(+{sandboxed - plain:.2f} µs for the audit hook's path check)")


if __name__ == "__main__":
    main()
