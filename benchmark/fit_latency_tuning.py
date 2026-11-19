#!/usr/bin/env python3
"""Fit scalar latency rows from compare_revisions.py --calibrate samples.

Float and double have equal weight in the real-valued fit. Each candidate's
median latency is normalized to Horner at that degree and width before taking
the geometric mean. Adjacent degrees share a strategy when it is within 1% of
the fastest at every sampled degree. The output uses the existing width-neutral
latency rows; inspect both widths in the separate validation run.
"""
from __future__ import annotations

import argparse
import csv
import math
import re
import statistics
from pathlib import Path

from fit_batch_tuning import choose_segments
from scalar_calibration import LEGACY_STRATEGIES, STRATEGIES


def fit(path: Path, variant: str) -> str:
    samples: dict[tuple[str, int, str, int], list[float]] = {}
    seen_rounds: set[tuple[str, str]] = set()
    with path.open(newline="") as source:
        for row in csv.DictReader(source):
            match = re.fullmatch(r"cal_(f32|f64|complex)_(\d+)_(\w+)", row["case"])
            if match is None or match.group(3) not in STRATEGIES:
                raise ValueError(f"not a scalar calibration case: {row['case']}")
            domain, raw_degree, name = match.groups()
            strategy, stride = STRATEGIES[name]
            if sample := row.get("sample"):
                round_id = (row["case"], sample)
                if round_id in seen_rounds:
                    raise ValueError(f"duplicate sample {sample} for {row['case']}")
                seen_rounds.add(round_id)
            elapsed = float(row[f"{variant}_ns"] or "")
            if not math.isfinite(elapsed) or elapsed <= 0:
                raise ValueError(f"invalid latency for {row['case']}")
            samples.setdefault((domain, int(raw_degree), strategy, stride), []).append(elapsed)
    if not samples or any(len(values) < 3 for values in samples.values()):
        raise ValueError("at least three samples per case are required")
    medians = {key: statistics.median(values) for key, values in samples.items()}
    degrees = {domain: {key[1] for key in medians if key[0] == domain}
               for domain in ("f32", "f64", "complex")}
    if not degrees["complex"] or not degrees["f32"] or degrees["f32"] != degrees["f64"]:
        raise ValueError("expected matching float/double degrees and complex cases")
    measured = {(strategy, stride) for _, _, strategy, stride in medians}
    strategies = (LEGACY_STRATEGIES if measured == set(LEGACY_STRATEGIES.values())
                  else STRATEGIES).values()
    expected = {(domain, degree, strategy, stride)
                for domain, values in degrees.items() for degree in values
                for strategy, stride in strategies}
    if set(medians) != expected:
        raise ValueError("each observed degree must contain the same complete legacy or expanded candidate set")

    lines = []
    for family, domains in (("floating", ("f32", "f64")), ("complex", ("complex",))):
        scores = {
            degree: {
                (degree, strategy, stride, 1, 1): math.exp(statistics.mean(
                    math.log(medians[(domain, degree, strategy, stride)] /
                             medians[(domain, degree, "horner", 0)])
                    for domain in domains))
                for strategy, stride in strategies}
            for degree in degrees[domains[0]]}
        choices = sorted(choose_segments(scores).items())
        first = 0
        previous_degree, active = choices[0]
        for degree, selected in choices[1:]:
            if selected != active:
                boundary = (previous_degree + degree + 1) // 2
                lines.append(f"      {family}_latency_row({first}, {boundary}, strategy_category::{active[0]}, {active[1]}),")
                first, active = boundary, selected
            previous_degree = degree
        lines.append(f"      {family}_latency_row({first}, any_degree, strategy_category::{active[0]}, {active[1]}),")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=("baseline", "proposal"), required=True)
    parser.add_argument("csv", type=Path)
    args = parser.parse_args()
    try:
        print(fit(args.csv, args.variant), end="")
    except (OSError, ValueError, KeyError) as error:
        parser.exit(2, f"error: {error}\n")


if __name__ == "__main__":
    main()
