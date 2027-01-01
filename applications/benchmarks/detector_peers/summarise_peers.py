# summarise_peers.py
# SushiAI - https://github.com/SushiSystems/SushiAI
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.
"""Prints the tables of docs/reference/BENCHMARKS.md from the CSV files of `run_peers.py`."""

from __future__ import annotations

import csv
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path

K_RESAMPLES = 10000
K_SEED = 1
K_HEADER = "| Case | SushiAI | Peer | Peer time | Peer / SushiAI (95% interval) | Faster |"


def interval_of_ratio(peer: list[float], own: list[float]) -> tuple[float, float, float]:
    """Returns the ratio of two medians and its 95% interval, by resampling the runs of both."""
    draw = random.Random(K_SEED)
    ratios = sorted(
        statistics.median(draw.choices(peer, k=len(peer)))
        / statistics.median(draw.choices(own, k=len(own)))
        for _ in range(K_RESAMPLES)
    )
    low, high = ratios[round(0.025 * K_RESAMPLES)], ratios[round(0.975 * K_RESAMPLES) - 1]
    return statistics.median(peer) / statistics.median(own), low, high


def read_runs(path: Path, column: str) -> tuple[dict[tuple[str, str, str], list[float]], set]:
    """Returns the medians of each side of each case, and the sides that gave an error."""
    runs: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    failed = set()
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            key = (row["case"], row["side"], row["variant"])
            if row["error"]:
                failed.add(key)
            elif row[column]:
                runs[key].append(float(row[column]))
    return runs, failed


def print_table(path: Path, column: str) -> None:
    """Prints one row per peer variant, against SushiAI at the same precision or at its only one."""
    runs, failed = read_runs(path, column)
    print(K_HEADER)
    print("| --- | ---: | --- | ---: | ---: | --- |")
    for (case, side, variant), times in runs.items():
        if side == "sushiai":
            continue
        precision = "fp16" if variant.startswith("fp16") else "fp32"
        if (case, "sushiai", precision) not in runs:
            precision = "fp32"
        own = runs[(case, "sushiai", precision)]
        ratio, low, high = interval_of_ratio(times, own)
        faster = "SushiAI" if low > 1 else side.capitalize() if high < 1 else "equal"
        print(
            f"| {case} | {statistics.median(own):.2f} ms {precision} | {side.capitalize()} "
            f"{variant} | {statistics.median(times):.2f} ms "
            f"| {ratio:.2f} ({low:.2f} to {high:.2f}) | {faster} |"
        )
    for case, side, variant in sorted(failed):
        print(f"| {case} | | {side} {variant} | did not run | | |")


def main() -> int:
    """Prints the whole-time table, then the device-time table, of a results folder."""
    timings = Path(sys.argv[1]) / "timings.csv"
    print_table(timings, "median_ms")
    print()
    print_table(timings, "device_median_ms")
    return 0


if __name__ == "__main__":
    sys.exit(main())
