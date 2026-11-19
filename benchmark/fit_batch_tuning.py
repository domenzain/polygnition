#!/usr/bin/env python3
"""Fit one profile width from complete batch-throughput probe runs.

The checked-in C++ table is the source of truth. This tool validates one or
more independent CSV runs, normalizes each run against its scalar Horner row,
and prints only the patch-ready ``floating_throughput_row`` entries requested.
"""
from __future__ import annotations

import argparse
import csv
import math
import statistics
import sys
from pathlib import Path
from typing import TextIO

ANY_DEGREE = "any_degree"
DEGREES = (4, 12, 20, 32, 48, 80)
STRATEGIES = (("horner", 0), ("dorn", 2), ("dorn", 4), ("dorn", 5), ("dorn", 6))
LANES = (1, 2, 4, 8)
UNROLLS = (1, 2, 4, 8)
INDIFFERENCE_RATIO = 1.01

Plan = tuple[str, int, int, int]
Candidate = tuple[int, str, int, int, int]
FittedRow = tuple[int, int | str, Plan]


class FitError(ValueError):
    pass


def parse_mode(mode: str) -> tuple[str, int] | None:
    if mode == "batch_explicit_horner":
        return "horner", 0
    known = {f"batch_dorn{stride}": ("dorn", stride) for _, stride in STRATEGIES[1:]}
    if mode in known:
        return known[mode]
    if mode.startswith(("batch_explicit_", "batch_dorn")):
        raise FitError(f"unsupported explicit mode {mode!r}")
    return None


def expected_candidates(native_lanes: int) -> set[Candidate]:
    plans = tuple(
        (strategy, stride, lanes, unroll)
        for strategy, stride in STRATEGIES
        for lanes in LANES
        if lanes <= native_lanes
        for unroll in ((1,) if lanes == 1 else UNROLLS)
    )
    return {(degree, *plan) for degree in DEGREES for plan in plans}


def field(row: dict[str, str | None], name: str) -> str:
    value = row.get(name)
    return value.strip() if value is not None else ""


def integer(row: dict[str, str | None], name: str, context: str) -> int:
    value = field(row, name)
    try:
        return int(value)
    except ValueError as error:
        raise FitError(f"{context}: {name} must be an integer, observed {value!r}") from error


def read_run(
    path: Path, profile: str, element_bits: int
) -> tuple[int, dict[Candidate, float]]:
    required_columns = {
        "profile",
        "mode",
        "degree",
        "element_bits",
        "lanes",
        "unroll",
        "native_lane_count",
        "ns_per_eval",
    }
    try:
        source = path.open(newline="")
    except OSError as error:
        raise FitError(f"{path}: {error.strerror}") from error

    with source:
        reader = csv.DictReader(
            line for line in source if line.strip() and not line.startswith("#")
        )
        missing_columns = required_columns - set(reader.fieldnames or ())
        if missing_columns:
            raise FitError(f"{path}: missing column(s): {', '.join(sorted(missing_columns))}")

        measurements: dict[Candidate, float] = {}
        native_counts: set[int] = set()
        for line_number, row in enumerate(reader, start=2):
            context = f"{path}:{line_number}"
            mode = field(row, "mode")
            if mode == "mode" and field(row, "profile") == "profile":
                raise FitError(f"{context}: repeated CSV header; use one file per run")
            strategy = parse_mode(mode)
            if strategy is None:
                continue
            row_profile = field(row, "profile")
            if row_profile != profile:
                raise FitError(
                    f"{context}: explicit row has profile={row_profile!r}, expected {profile!r}"
                )
            row_bits = integer(row, "element_bits", context)
            if row_bits != element_bits:
                continue

            degree = integer(row, "degree", context)
            lanes = integer(row, "lanes", context)
            unroll = integer(row, "unroll", context)
            native_lanes = integer(row, "native_lane_count", context)
            if native_lanes <= 0:
                raise FitError(f"{context}: native_lane_count must be positive")
            if lanes <= 0 or unroll <= 0:
                raise FitError(f"{context}: lanes and unroll must be positive")
            if lanes == 1 and unroll != 1:
                raise FitError(
                    f"{context}: lane-1 is the scalar plan and requires unroll=1"
                )
            if lanes > native_lanes:
                raise FitError(
                    f"{context}: lanes={lanes} exceeds native_lane_count={native_lanes}"
                )
            native_counts.add(native_lanes)

            raw_ns = field(row, "ns_per_eval")
            try:
                ns_per_eval = float(raw_ns)
            except ValueError as error:
                raise FitError(
                    f"{context}: ns_per_eval must be numeric, observed {raw_ns!r}"
                ) from error
            if not math.isfinite(ns_per_eval) or ns_per_eval <= 0.0:
                raise FitError(f"{context}: ns_per_eval must be finite and positive")

            candidate = (degree, *strategy, lanes, unroll)
            if candidate in measurements:
                raise FitError(f"{context}: duplicate candidate {describe(candidate)}")
            measurements[candidate] = ns_per_eval

    if len(native_counts) != 1:
        observed = ", ".join(str(value) for value in sorted(native_counts)) or "none"
        raise FitError(f"{path}: expected one native_lane_count, observed {observed}")
    native_lanes = next(iter(native_counts))
    expected = expected_candidates(native_lanes)
    observed = set(measurements)
    missing = sorted(expected - observed)
    extra = sorted(observed - expected)
    if missing:
        raise FitError(
            f"{path}: missing {len(missing)} candidate(s); "
            f"first is {describe(missing[0])}"
        )
    if extra:
        raise FitError(f"{path}: unexpected candidate {describe(extra[0])}")
    return native_lanes, measurements


def describe(candidate: Candidate) -> str:
    degree, strategy, stride, lanes, unroll = candidate
    mode = "batch_explicit_horner" if strategy == "horner" else f"batch_dorn{stride}"
    return f"degree={degree} mode={mode} lanes={lanes} unroll={unroll}"


def normalize(measurements: dict[Candidate, float]) -> dict[Candidate, float]:
    references = {
        degree: measurements[(degree, "horner", 0, 1, 1)] for degree in DEGREES
    }
    return {
        candidate: elapsed / references[candidate[0]]
        for candidate, elapsed in measurements.items()
    }


def plan(candidate: Candidate) -> Plan:
    return candidate[1:]


def preference(value: Plan) -> tuple[int, int, int, int]:
    strategy, stride, lanes, unroll = value
    return (strategy != "horner", stride, lanes, unroll)


def eligible_plans(scores: dict[Candidate, float]) -> set[Plan]:
    fastest = min(scores.values())
    return {
        plan(candidate)
        for candidate, score in scores.items()
        if score <= fastest * INDIFFERENCE_RATIO
    }


def choose_segments(
    scores_by_degree: dict[int, dict[Candidate, float]],
) -> dict[int, Plan]:
    choices: dict[int, Plan] = {}
    segment_degrees: list[int] = []
    intersection: set[Plan] = set()

    def commit() -> None:
        selected = min(intersection, key=preference)
        for degree in segment_degrees:
            choices[degree] = selected

    for degree in sorted(scores_by_degree):
        eligible = eligible_plans(scores_by_degree[degree])
        shared = intersection & eligible if segment_degrees else eligible
        if segment_degrees and not shared:
            commit()
            segment_degrees = [degree]
            intersection = eligible
        else:
            segment_degrees.append(degree)
            intersection = shared
    if segment_degrees:
        commit()
    return choices


def fit(runs: list[dict[Candidate, float]]) -> list[FittedRow]:
    normalized_runs = [normalize(run) for run in runs]
    scores = {
        candidate: statistics.median(run[candidate] for run in normalized_runs)
        for candidate in normalized_runs[0]
    }

    by_degree = {
        degree: {
            candidate: score
            for candidate, score in scores.items()
            if candidate[0] == degree
            and (degree != DEGREES[0] or candidate[1] == "horner")
        }
        for degree in DEGREES
    }
    choices = choose_segments(by_degree)
    sampled = sorted(choices.items())
    rows: list[FittedRow] = []
    active_start = 0
    previous_degree, active_plan = sampled[0]
    for degree, selected in sampled[1:]:
        if selected != active_plan:
            boundary = (previous_degree + degree) // 2
            rows.append((active_start, boundary, active_plan))
            active_start = boundary
            active_plan = selected
        previous_degree = degree
    rows.append((active_start, ANY_DEGREE, active_plan))
    return rows


def render(element_bits: int, rows: list[FittedRow], out: TextIO) -> None:
    for first, last, fitted_plan in rows:
        strategy, stride, lanes, unroll = fitted_plan
        out.write(
            f"      floating_throughput_row({element_bits}, {first}, {last}, "
            f"strategy_category::{strategy}, {stride}, {lanes}, {unroll}),\n"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--element-bits", required=True, type=int)
    parser.add_argument(
        "csv", nargs="+", type=Path, help="one complete probe run per file"
    )
    args = parser.parse_args()
    try:
        parsed = [read_run(path, args.profile, args.element_bits) for path in args.csv]
        native_counts = {native for native, _ in parsed}
        if len(native_counts) != 1:
            observed = ", ".join(str(value) for value in sorted(native_counts))
            raise FitError(f"runs disagree on native_lane_count: {observed}")
        render(
            args.element_bits,
            fit([measurements for _, measurements in parsed]),
            sys.stdout,
        )
    except FitError as error:
        parser.exit(2, f"error: {error}\n")


if __name__ == "__main__":
    main()
