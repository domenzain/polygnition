#!/usr/bin/env python3
"""Black-box laws for the offline batch tuning fitter."""
from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

HEADER = (
    "profile,mode,degree,element_bits,lanes,unroll,native_lane_count,"
    "ns_per_eval,eval_per_second"
)
DEGREES = (4, 12, 20, 32, 48, 80)
STRATEGIES = (("horner", 0), ("dorn", 2), ("dorn", 4), ("dorn", 5), ("dorn", 6))
LANES = (1, 2, 4, 8)
UNROLLS = (1, 2, 4, 8)


def mode(strategy: str, stride: int) -> str:
    return "batch_explicit_horner" if strategy == "horner" else f"batch_dorn{stride}"


def probe_rows(native_lanes: int, score, scale: float = 1.0) -> list[str]:
    rows: list[str] = []
    for degree in DEGREES:
        for strategy, stride in STRATEGIES:
            for lanes in LANES:
                if lanes > native_lanes:
                    continue
                for unroll in ((1,) if lanes == 1 else UNROLLS):
                    candidate = (degree, strategy, stride, lanes, unroll)
                    ns = scale * score(candidate)
                    rows.append(
                        f"generic,{mode(strategy, stride)},{degree},64,{lanes},"
                        f"{unroll},{native_lanes},{ns},{1e9 / ns}"
                    )
    return rows


def write_csv(directory: Path, name: str, rows: list[str]) -> Path:
    path = directory / name
    path.write_text("\n".join((HEADER, *rows, "")))
    return path


def run(script: Path, paths: list[Path]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            str(script),
            "--profile",
            "generic",
            "--element-bits",
            "64",
            *(str(path) for path in paths),
        ],
        text=True,
        capture_output=True,
        check=False,
    )


def require_success(result: subprocess.CompletedProcess[str]) -> str:
    if result.returncode:
        raise AssertionError(result.stderr)
    return result.stdout


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--script", required=True, type=Path)
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as temporary:
        directory = Path(temporary)

        def segmented(candidate) -> float:
            degree, strategy, stride, lanes, unroll = candidate
            if degree == 4 and (strategy, lanes, unroll) == ("horner", 2, 1):
                return 1.0
            if degree in (12, 20, 32) and candidate[1:] == ("dorn", 4, 4, 2):
                return 1.0
            if degree in (48, 80) and candidate[1:] == ("dorn", 6, 4, 1):
                return 1.0
            if candidate[1:] == ("horner", 0, 1, 1):
                return 10.0
            return 100.0

        rows = probe_rows(4, segmented)
        ordinary = write_csv(directory, "ordinary.csv", rows)
        expected = (
            "      floating_throughput_row(64, 0, 8, "
            "strategy_category::horner, 0, 2, 1),\n"
            "      floating_throughput_row(64, 8, 40, "
            "strategy_category::dorn, 4, 4, 2),\n"
            "      floating_throughput_row(64, 40, any_degree, "
            "strategy_category::dorn, 6, 4, 1),\n"
        )
        if require_success(run(args.script, [ordinary])) != expected:
            raise AssertionError("the fitted piecewise rows were not patch-ready")

        # Calibration is a statement about relative performance, so changing a
        # run's time unit or row order cannot change the fitted table.
        scaled = write_csv(directory, "scaled.csv", probe_rows(4, segmented, 137.0))
        reversed_rows = write_csv(directory, "reversed.csv", list(reversed(rows)))
        for paths in ([ordinary, scaled], [reversed_rows], [scaled, ordinary]):
            if require_success(run(args.script, list(paths))) != expected:
                raise AssertionError("fit depended on run scale, file order, or row order")

        # Lane one is the scalar evaluator. Its unroll is therefore quotient to
        # one, and a native-width-one sweep reduces to a single scalar row.
        scalar = write_csv(directory, "scalar.csv", probe_rows(1, lambda _: 1.0))
        scalar_expected = (
            "      floating_throughput_row(64, 0, any_degree, "
            "strategy_category::horner, 0, 1, 1),\n"
        )
        if require_success(run(args.script, [scalar])) != scalar_expected:
            raise AssertionError("a width-one batch did not reduce to the scalar plan")

        invalid_scalar_rows = probe_rows(1, lambda _: 1.0)
        invalid_scalar_rows.append(
            "generic,batch_explicit_horner,4,64,1,2,1,1.0,1000000000"
        )
        invalid_scalar = write_csv(directory, "invalid-scalar.csv", invalid_scalar_rows)
        rejected = run(args.script, [invalid_scalar])
        if rejected.returncode == 0:
            raise AssertionError("a non-canonical scalar plan was accepted")

        incomplete = write_csv(directory, "incomplete.csv", rows[:-1])
        rejected = run(args.script, [incomplete])
        if rejected.returncode == 0:
            raise AssertionError("an incomplete run did not fail immediately")

        repeated_header = write_csv(
            directory, "two-runs.csv", [*rows[:10], HEADER, *rows[10:]]
        )
        if run(args.script, [repeated_header]).returncode == 0:
            raise AssertionError("two header-delimited runs were treated as one run")

        malformed_rows = rows.copy()
        fields = malformed_rows[0].split(",")
        fields[7] = "nan"
        malformed_rows[0] = ",".join(fields)
        malformed = write_csv(directory, "malformed.csv", malformed_rows)
        rejected = run(args.script, [malformed])
        if rejected.returncode == 0:
            raise AssertionError("a malformed measurement did not fail at its row")

        # Adjacent degrees share one plan when their 1% eligibility sets share
        # one plan, even if their individually fastest plans alternate.
        common = ("dorn", 4, 2, 1)

        def shared_plan(candidate) -> float:
            degree = candidate[0]
            if degree == 4:
                return 1.0 if candidate[1:] == ("horner", 0, 1, 1) else 100.0
            local = ("dorn", 2, 2, 1) if degree in (12, 32, 80) else ("dorn", 6, 4, 1)
            if candidate[1:] == local:
                return 1.0
            if candidate[1:] == common:
                return 1.005
            return 100.0

        shared = write_csv(directory, "shared.csv", probe_rows(4, shared_plan))
        shared_expected = (
            "      floating_throughput_row(64, 0, 8, "
            "strategy_category::horner, 0, 1, 1),\n"
            "      floating_throughput_row(64, 8, any_degree, "
            "strategy_category::dorn, 4, 2, 1),\n"
        )
        if require_success(run(args.script, [shared])) != shared_expected:
            raise AssertionError("shared eligibility did not collapse adjacent segments")


if __name__ == "__main__":
    main()
