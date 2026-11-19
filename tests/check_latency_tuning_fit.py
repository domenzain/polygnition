"""Verify scalar calibration through the fitter's command-line interface."""
import csv
from pathlib import Path
import subprocess
import sys
import tempfile


def fit(script, path):
    return subprocess.run(
        [sys.executable, str(script), "--variant", "proposal", str(path)],
        capture_output=True,
        text=True,
    )


def main():
    script = Path(sys.argv[1])
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "samples.csv"
        rows = []
        for domain, baseline in (("f32", 10), ("f64", 100), ("complex", 1000)):
            for degree in (4, 20):
                for name in ("horner", "dorn2", "dorn4", "dorn5", "dorn6"):
                    cost = baseline if name == "horner" else baseline * 2
                    if degree == 20 and name == "dorn2" and domain != "complex":
                        cost = baseline / 2
                    for sample in range(3):
                        rows.append((f"cal_{domain}_{degree}_{name}", sample, cost))
        with path.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("case", "sample", "proposal_ns"))
            writer.writerows(rows)
        result = fit(script, path)
        assert result.returncode == 0, result.stderr
        assert result.stdout.split() == """
            floating_latency_row(0, 12, strategy_category::horner, 0),
            floating_latency_row(12, any_degree, strategy_category::dorn, 2),
            complex_latency_row(0, any_degree, strategy_category::horner, 0),
        """.split(), result.stdout

        with path.open("a", newline="") as stream:
            csv.writer(stream).writerow(rows[0])
        duplicate = fit(script, path)
        assert duplicate.returncode != 0 and "duplicate sample" in duplicate.stderr


if __name__ == "__main__":
    main()
