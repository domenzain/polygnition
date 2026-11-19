#!/usr/bin/env python3
"""Build and measure two header trees in one process, with separate namespaces.

The same benchmark source, compiler, flags, inputs, and iteration counts exercise
both revisions. --calibrate measures explicit scalar strategies; the default
case set validates selected and explicit public operations in separate runs.
CPU affinity is optional and applies only to measurement, never compilation.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import platform
import random
import statistics
import subprocess
from pathlib import Path

from scalar_calibration import STRATEGIES


def calibration_cases() -> str:
    real_degrees = (
        2, 4, 6, 8, 10, 12, 13, 14, 15, 16, 17, 18, 20, 24, 32, 40, 47, 48, 64, 79, 80, 128,
    )
    complex_degrees = (2, 4, 6, 8, 10, 12, 16, 20, 24, 32, 48, 80, 128)
    lines = []
    for domain, degrees in (
        ("f32", real_degrees), ("f64", real_degrees), ("complex", complex_degrees),
    ):
        for degree in degrees:
            kernel = (
                f"complex_point<{degree}, true>" if domain == "complex"
                else f"scalar<{'float' if domain == 'f32' else 'double'}, {degree}>"
            )
            for name, (strategy, stride) in STRATEGIES.items():
                algorithm = f"poly::{strategy}<{stride}>" if stride else f"poly::{strategy}"
                lines.append(
                    f"PG_CASE(cal_{domain}_{degree}_{name}, 1, "
                    f"{kernel}(iterations, seed, {algorithm}))"
                )
    return "\n".join(lines) + "\n"


def summarize(path: Path) -> dict:
    rows: dict[str, list[dict[str, str]]] = {}
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            rows.setdefault(row["case"], []).append(row)
    rng = random.Random(20260904)
    results = {}
    for name, samples in rows.items():
        ratios = [float(s["ratio"]) for s in samples]
        if any(not math.isfinite(r) or r <= 0 for r in ratios):
            raise ValueError(f"invalid timing ratio in {name}")
        boot = sorted(
            statistics.median(rng.choices(ratios, k=len(ratios)))
            for _ in range(4000)
        )
        results[name] = {
            "baseline_ns": statistics.median(float(s["baseline_ns"]) for s in samples),
            "proposal_ns": statistics.median(float(s["proposal_ns"]) for s in samples),
            "paired_ratio": statistics.median(ratios),
            "ratio_ci95": [boot[100], boot[3899]],
            "samples": len(samples),
        }
    return {
        "cases": results,
        "geomean_paired_ratio": math.exp(statistics.mean(
            math.log(v["paired_ratio"]) for v in results.values()
        )),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--proposal", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cxx", default="g++-15")
    parser.add_argument("--profile", type=int, choices=range(6), required=True)
    parser.add_argument("--samples", type=int, default=31)
    parser.add_argument("--milliseconds", type=float, default=5.0)
    parser.add_argument("--calibrate", action="store_true")
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--skip-build", action="store_true")
    parser.add_argument("--cpu", type=int)
    parser.add_argument("--case", type=int)
    args = parser.parse_args()
    if args.samples < 3 or args.milliseconds <= 0:
        parser.error("samples must be at least 3 and milliseconds must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    source = Path(__file__).resolve().parent
    cases = args.output.resolve() / "cases.inc"
    if not args.skip_build:
        cases.write_text(
            calibration_cases() if args.calibrate
            else (source / "regression_cases.inc").read_text()
        )
    binary = args.output.resolve() / "compare"
    commands = []
    if not args.skip_build:
        flags = [
            "-std=c++23", "-O3", "-march=native", "-fno-ipa-icf",
            f"-DPOLYGNITION_TARGET_PROFILE={args.profile}",
            f'-DPG_CASES_FILE="{cases}"',
        ]
        for variant, root in (("baseline", args.baseline), ("proposal", args.proposal)):
            command = [
                args.cxx, *flags, f"-Dpolygnition={variant}_polygnition",
                f"-DPG_VARIANT={variant}", "-I", str(root.resolve() / "include"),
                "-c", str(source / "regression_kernel.cpp"),
                "-o", str(args.output / f"{variant}.o"),
            ]
            commands.append(command)
            completed = subprocess.run(command, text=True, capture_output=True)
            (args.output / f"{variant}-build.log").write_text(
                completed.stdout + completed.stderr
            )
            if completed.returncode:
                raise SystemExit(completed.stderr[-12000:])
            print(f"compiled {variant}", flush=True)
        command = [
            args.cxx, *flags, f"-DPG_MEASUREMENT_GROUP={len(STRATEGIES) if args.calibrate else 1}",
            str(source / "regression_driver.cpp"), str(args.output / "baseline.o"),
            str(args.output / "proposal.o"), "-o", str(binary),
        ]
        commands.append(command)
        subprocess.run(command, check=True)
        compiler = subprocess.run(
            [args.cxx, "--version"], capture_output=True, text=True, check=True
        ).stdout
        (args.output / "build.json").write_text(json.dumps({
            "commands": commands, "compiler": compiler,
            "platform": platform.platform(),
        }, indent=2) + "\n")
    if args.compile_only:
        return
    command = [str(binary), str(args.samples), str(args.milliseconds)]
    if args.case is not None:
        command.append(str(args.case))
    if args.cpu is not None:
        command = ["taskset", "-c", str(args.cpu), *command]
    with (args.output / "samples.csv").open("w") as stream:
        subprocess.run(command, stdout=stream, check=True)
    summary = summarize(args.output / "samples.csv")
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"{len(summary['cases'])} cases, geometric mean ratio "
          f"{summary['geomean_paired_ratio']:.4f}")
    slowest = sorted(
        summary["cases"].items(), key=lambda item: item[1]["paired_ratio"], reverse=True
    )[:10]
    for name, result in slowest:
        print(name, result)


if __name__ == "__main__":
    main()
