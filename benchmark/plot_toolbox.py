"""Render the measured toolbox atlas; run with `uv run --with matplotlib python benchmark/plot_toolbox.py`."""
import argparse
import csv
import math
import os
from pathlib import Path
import tempfile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "polygnition-mpl"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BLUE, ORANGE, GREEN, PURPLE, RED = "#176d91", "#ce6c32", "#39856b", "#8561a2", "#af4960"
INK, MUTED, GRID = "#202d3a", "#586673", "#e4e8eb"
COLORS = {"horner": BLUE, "automatic": INK, "estrin": ORANGE, "dorn2": PURPLE,
          "dorn4": RED, "compensated": GREEN, "centered_horner": INK,
          "newton_native": BLUE, "expanded_horner": ORANGE,
          "expanded_estrin": PURPLE, "expanded_compensated": GREEN,
          "geometric_sum": PURPLE, "quotient": ORANGE}
LABELS = {"horner": "Horner", "automatic": "Automatic", "estrin": "Estrin",
          "dorn2": "Dorn 2", "dorn4": "Dorn 4", "knuth": "Knuth",
          "knuth_unit_circle": "Knuth, known unit norm", "compensated": "Compensated",
          "centered_horner": "Horner after centering", "newton_native": "Retained Newton",
          "expanded_horner": "Expanded + Horner", "expanded_estrin": "Expanded + Estrin",
          "expanded_compensated": "Expanded + compensated", "geometric_sum": "Binary geometric sum",
          "quotient": "Quotient formula"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
    "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": "#aeb8bf", "axes.spines.top": False, "axes.spines.right": False,
    "axes.titleweight": "bold", "axes.titlesize": 12, "axes.labelsize": 10,
    "grid.color": GRID, "grid.linewidth": 0.7, "lines.linewidth": 2,
    "legend.frameon": False, "savefig.facecolor": "white", "svg.fonttype": "none",
    "svg.hashsalt": "polygnition-toolbox"})


def rows(path):
    with path.open() as f:
        result = list(csv.DictReader(line for line in f if not line.startswith("#")))
    if not result or any(None in r for r in result):
        raise ValueError(f"Empty or malformed CSV: {path}")
    if path.name == "performance.csv":
        seen = set()
        for row in result:
            key = tuple(row[k] for k in ("coefficient_type", "argument_type", "domain", "degree", "algorithm"))
            if key in seen:
                raise ValueError(f"Duplicate performance row: {key}")
            seen.add(key)
            if row.get("spotcheck_status") != "ok":
                raise ValueError(f"Failed performance spot check: {row}")
            for key in ("median_ns_per_eval", "min_ns_per_eval", "max_ns_per_eval"):
                if not math.isfinite(float(row[key])) or float(row[key]) <= 0:
                    raise ValueError(f"Invalid timing {key}: {row}")
    return result


def number(row, key):
    return float(row[key])


def title(fig, heading, subtitle, footer):
    fig.suptitle(heading, x=0.07, y=0.975, ha="left", fontsize=22, weight="bold")
    fig.text(0.07, 0.919, subtitle, ha="left", va="top", fontsize=11, color=MUTED)
    fig.text(0.07, 0.025, footer, ha="left", va="bottom", fontsize=9, color=MUTED)


def legend(fig, handles, labels=None, columns=4, y=0.865):
    fig.legend(handles, labels if labels is not None else [h.get_label() for h in handles], loc="upper left", bbox_to_anchor=(0.065, y),
               ncol=columns, fontsize=10, handlelength=2.5, columnspacing=1.8)


def save(fig, output, name):
    for suffix in ("svg", "png"):
        fig.savefig(output / f"{name}.{suffix}", dpi=160,
                    metadata={"Date": None} if suffix == "svg" else None)
    plt.close(fig)


def performance(data, output):
    values = rows(data / "performance.csv")
    domains = ["real_interior", "disk_interior", "unit_circle"]
    names = ["Real arguments", "Complex interior disk", "Complex unit circle"]
    algorithms = ["automatic", "estrin", "dorn2", "dorn4", "knuth", "knuth_unit_circle"]
    degrees = sorted({int(r["degree"]) for r in values})
    cmap = LinearSegmentedColormap.from_list("speedup", ["#bd6132", "#f5f5f2", "#247590"])
    cmap.set_bad("#eef0f2")
    fig, axes = plt.subplots(2, 3, figsize=(14, 9))
    fig.subplots_adjust(left=0.20, right=0.96, top=0.80, bottom=0.20, wspace=0.15, hspace=0.43)
    for row, dtype in enumerate(("float", "double")):
        for col, domain in enumerate(domains):
            ax = axes[row, col]
            subset = [r for r in values if r["coefficient_type"] == dtype and r["domain"] == domain]
            timing = {(int(r["degree"]), r["algorithm"]): number(r, "median_ns_per_eval") for r in subset}
            ratios = np.array([[timing[(d, "horner")] / timing[(d, a)]
                                if (d, a) in timing else np.nan for d in degrees] for a in algorithms])
            image = ax.imshow(np.log2(ratios), cmap=cmap, norm=Normalize(-3, 3), aspect="auto")
            for (i, j), value in np.ndenumerate(ratios):
                unsampled = domain != "real_interior" and algorithms[i] in {"estrin", "dorn2", "dorn4"}
                label = ("·" if unsampled else "—") if not np.isfinite(value) else f"{value:.1f}"
                color = "white" if np.isfinite(value) and abs(math.log2(value)) > 1.8 else INK
                ax.text(j, i, label, ha="center", va="center", color=color, fontsize=9)
            ax.set_xticks(range(len(degrees)), degrees)
            ax.set_yticks(range(len(algorithms)), [LABELS[a] for a in algorithms] if col == 0 else [])
            ax.set_title(f"{names[col]} · {'float32' if row == 0 else 'float64'}", pad=10, fontsize=11)
            ax.set_xlabel("Polynomial degree")
            ax.tick_params(length=0)
            for spine in ax.spines.values():
                spine.set_visible(False)
    cax = fig.add_axes((0.29, 0.11, 0.47, 0.021))
    bar = fig.colorbar(image, cax=cax, orientation="horizontal", ticks=range(-3, 4))
    bar.ax.set_xticklabels(["⅛×", "¼×", "½×", "1×", "2×", "4×", "8×"])
    bar.set_label("Speedup over Horner: orange is slower · blue is faster", fontsize=10)
    title(fig, "Degree and domain change which strategy is fastest",
          "Default explicit batch plans versus throughput-tuned automatic. Each cell uses the same inputs; 1.0 means tied with Horner.",
          "Medians of seven cached-buffer measurements on one machine; preparation excluded. Colors saturate beyond ⅛×–8×.\n"
          "— inapplicable; · unsampled (complex Estrin/Dorn: degrees 2 and 128 only). Unit norm is explicitly promised.")
    save(fig, output, "performance")


def throughput(data, output):
    values = rows(data / "performance.csv")
    fig, axes = plt.subplots(1, 3, figsize=(13.4, 6.6))
    fig.subplots_adjust(left=0.075, right=0.97, top=0.73, bottom=0.19, wspace=0.32)
    for ax, domain, name in zip(axes, ["real_interior", "disk_interior", "unit_circle"],
                                 ["Real arguments", "Complex interior disk", "Complex unit circle"]):
        for dtype, color in [("float", BLUE), ("double", ORANGE)]:
            subset = [r for r in values if r["coefficient_type"] == dtype and r["domain"] == domain]
            degrees = sorted({int(r["degree"]) for r in subset})
            auto, low, high, best = [], [], [], []
            for degree in degrees:
                group = [r for r in subset if int(r["degree"]) == degree]
                row = next(r for r in group if r["algorithm"] == "automatic")
                auto.append(number(row, "median_ns_per_eval"))
                low.append(number(row, "min_ns_per_eval"))
                high.append(number(row, "max_ns_per_eval"))
                best.append(min(number(r, "median_ns_per_eval") for r in group))
            ax.errorbar(degrees, auto, yerr=[np.array(auto)-low, np.array(high)-auto],
                        color=color, marker="o", markersize=4, capsize=2, linewidth=1.8)
            ax.plot(degrees, best, color=color, linestyle="--", marker="s", markersize=3)
        ax.set(xscale="log", yscale="log", xlabel="Polynomial degree", title=name)
        ax.set_xticks(degrees, degrees)
        ax.grid(True, which="major")
    axes[0].set_ylabel("Nanoseconds per evaluated point")
    handles = [Line2D([], [], color=c, linestyle=s, marker=m, label=f"{d} · {v}")
               for d, c in [("float32", BLUE), ("float64", ORANGE)]
               for v, s, m in [("automatic", "-", "o"), ("fastest tested", "--", "s")]]
    legend(fig, handles, columns=4, y=0.835)
    title(fig, "Type and domain change the price of a point",
          "Automatic selection is a portable policy. The fastest tested choice can also use knowledge supplied by the caller.",
          "Cached prepared batches; lower is faster. Bars show min–max of seven repeats, not confidence intervals.\n"
          "The unit-circle panel admits the explicit norm promise; small differences within the spread are not decisive wins.")
    save(fig, output, "throughput")


FIGURES = {f.__name__: f for f in [performance, throughput]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "docs/toolbox/data")
    parser.add_argument("--output", type=Path, default=ROOT / "docs/toolbox/figures")
    parser.add_argument("--figures", nargs="+", choices=FIGURES, default=list(FIGURES))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for name in args.figures:
        FIGURES[name](args.data, args.output)
        print(args.output / f"{name}.svg")


if __name__ == "__main__":
    main()
