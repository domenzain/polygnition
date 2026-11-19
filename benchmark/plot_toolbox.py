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


def grading(data, output):
    values = rows(data / "grading.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 6.8))
    fig.subplots_adjust(left=0.08, right=0.96, top=0.73, bottom=0.20, wspace=0.30)
    for order, color in [(1, BLUE), (2, ORANGE), (4, PURPLE)]:
        for algebra, style in [("polynomial", "-"), ("taylor", "--")]:
            subset = sorted((r for r in values if int(r["argument_order"]) == order and r["algebra"] == algebra),
                            key=lambda r: int(r["outer_degree"]))
            degrees = [int(r["outer_degree"]) for r in subset]
            for ax, key in zip(axes, ["result_degree", "products"]):
                ax.plot(degrees, [number(r, key) for r in subset], color=color, linestyle=style,
                        marker="o" if algebra == "polynomial" else "s", markersize=4)
    for ax in axes:
        ax.set(xscale="log", yscale="log", xlabel="Outer polynomial degree N")
        ax.set_xticks(degrees, degrees)
        ax.grid(True, which="major")
    axes[0].set(title="What the result type retains", ylabel="Result degree / retained Taylor order")
    axes[1].set(title="What the shared fold computes", ylabel="Counted scalar products")
    handles = [Line2D([], [], color=c, label=f"Argument order {m}") for m, c in [(1, BLUE), (2, ORANGE), (4, PURPLE)]]
    handles += [Line2D([], [], color=INK, label="Full polynomial", linestyle="-"),
                Line2D([], [], color=INK, label="Taylor truncation", linestyle="--")]
    legend(fig, handles, columns=5, y=0.835)
    title(fig, "The same FMA fold answers two different questions",
          "Full composition retains degree N × M. Taylor composition retains only terms through order M.",
          "Exact counts from a custom scalar, including zero coefficients—not CPU instruction counts. The retained coefficients agree.\n"
          "At N=32 and M=2: 3,072 products for the full degree-64 result; 192 for its order-2 Taylor prefix.")
    save(fig, output, "grading")


def conditioning(data, output):
    values = rows(data / "accuracy" / "repeated_root.csv")
    algorithms = ["horner", "estrin", "dorn2", "compensated", "centered_horner"]
    fig, axes = plt.subplots(2, 3, figsize=(13.6, 9))
    fig.subplots_adjust(left=0.075, right=0.97, top=0.76, bottom=0.16, wspace=0.23, hspace=0.39)
    for i, dtype in enumerate(("float", "double")):
        cap = -math.log10(np.finfo(np.float32 if dtype == "float" else np.float64).eps)
        for j, degree in enumerate((4, 8, 16)):
            ax = axes[i, j]
            for algorithm in algorithms:
                subset = [r for r in values if r["type"] == dtype and int(r["degree"]) == degree
                          and r["algorithm"] == algorithm and number(r, "delta") > 0]
                unique = {number(r, "delta"): r for r in subset}
                xs = sorted(unique, reverse=True)
                ys = []
                for x in xs:
                    r = unique[x]
                    relative = number(r, "relative_error")
                    floor = number(r, "reference_floor") / abs(number(r, "reference"))
                    ys.append(max(0, min(cap, -math.log10(max(relative, floor, 1e-300)))))
                ax.plot(xs, ys, color=COLORS[algorithm], label=LABELS[algorithm],
                        linestyle="--" if algorithm == "centered_horner" else "-", linewidth=1.7)
            ax.set(xscale="log", xlim=(0.3, 1e-16), ylim=(-0.3, cap+0.6),
                   title=f"N = {degree} · {'float32' if i == 0 else 'float64'}")
            if dtype == "float":
                ax.axvspan(1e-16, np.finfo(np.float32).eps, color=GRID, alpha=0.7, zorder=-1)
                ax.text(2e-12, cap*0.45, "No representable x > 1", rotation=0, ha="center", color=MUTED, fontsize=9)
            ax.set_xticks([1e-2, 1e-6, 1e-10, 1e-14])
            ax.grid(True, which="major")
            if j == 0:
                ax.set_ylabel("Correct relative digits (capped)")
            if i == 1:
                ax.set_xlabel("Distance x − 1 → approaching the root")
    handles = [Line2D([], [], color=COLORS[a], label=LABELS[a],
                      linestyle="--" if a == "centered_horner" else "-") for a in algorithms]
    legend(fig, handles, columns=5, y=0.853)
    title(fig, "A better representation can beat more careful arithmetic",
          "The same polynomial (x − 1)ᴺ, evaluated in its expanded coefficients or as a monomial after centering x.",
          "Values use the actual rounded input. Digits = −log₁₀(relative error), capped at −log₁₀ ε and the reference precision.\n"
          "Zero digits means relative error ≥ 1. At the exact root relative error is undefined, so those samples are omitted.")
    save(fig, output, "conditioning")


def representations(data, output):
    newton = rows(data / "accuracy" / "newton_shifted.csv")
    geometric = rows(data / "accuracy" / "geometric_sum.csv")
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.7))
    fig.subplots_adjust(left=0.085, right=0.97, top=0.77, bottom=0.22, wspace=0.35)
    methods = ["newton_native", "expanded_horner", "expanded_compensated"]
    for method in methods:
        subset = sorted([r for r in newton if r["type"] == "double" and r["method"] == method],
                        key=lambda r: number(r, "x"))
        axes[0].plot([number(r, "x")-1e6 for r in subset], [number(r, "abs_error") for r in subset],
                     color=COLORS[method], label=LABELS[method], linewidth=1.5)
    axes[0].set(yscale="symlog", title="Keep the shifted cubic in its Newton basis",
                xlabel="Local coordinate t = x − 1,000,000", ylabel="Absolute error against 1 + t + t³")
    axes[0].set_yscale("symlog", linthresh=1e-15)
    axes[0].set_yticks([0, 1e-15, 1e-12, 1e-9, 1e-6, 1e-3, 1, 1e3])
    axes[0].legend(fontsize=9)
    for method in ["geometric_sum", "horner", "quotient"]:
        subset = [r for r in geometric if r["type"] == "double" and int(r["terms"]) == 256
                  and r["method"] == method and 1 < number(r, "x") <= 1.25]
        unique = {number(r, "x")-1: r for r in subset}
        xs = sorted(unique, reverse=True)
        ys = [max(number(unique[x], "relative_error"), number(unique[x], "reference_floor") /
                  abs(number(unique[x], "reference")), 1e-20) for x in xs]
        axes[1].plot(xs, ys, color=COLORS[method],
                     label=LABELS[method], marker=".", markersize=4)
    axes[1].set(xscale="log", yscale="log", title="Geometric sums near one",
                xlabel="Represented distance x − 1", ylabel="Relative error · 256 terms")
    axes[1].invert_xaxis()
    axes[1].legend(fontsize=9)
    for ax in axes:
        ax.grid(True, which="major")
    title(fig, "Retain the useful structure before choosing a recurrence",
          "Coordinate centering and a division-free sum are reusable transformations, not special cases inside every evaluator.",
          "Left: total error includes rounding introduced by expansion; compensation cannot recover lost coefficients. Zero lies on the axis.\n"
          "Right: values below the long-double reference floor sit at that floor. At x=1 the quotient is 0/0; the geometric sum is exactly 256.")
    save(fig, output, "representations")


def sensor_response(data, output):
    values = rows(data / "applied" / "frequency.csv")
    x = np.array([number(r, "normalized_frequency") for r in values])
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 6.8))
    fig.subplots_adjust(left=0.085, right=0.96, top=0.77, bottom=0.21, wspace=0.29)
    for key, label, color, style in [("moving_average_gain_db", "One 3-sample average", ORANGE, "--"),
                                    ("gain_db", "Two cascaded averages · H(z)", BLUE, "-"),
                                    ("alias_pair_gain_db", "Opposite point · H(−z)", PURPLE, ":")]:
        axes[0].plot(x, [number(r, key) for r in values], label=label, color=color, linestyle=style)
    axes[0].set(ylim=(-80, 3), title="Multiplication becomes filter cascading", ylabel="Gain (dB)")
    axes[0].legend(loc="lower left", fontsize=9)
    delay = np.array([number(r, "group_delay_samples") for r in values])
    finite_delay = delay[np.isfinite(delay)]
    if len(finite_delay) == 0 or np.any(np.abs(finite_delay - 2) > 1e-8):
        raise ValueError("Sensor delay differs from the checked linear-phase result")
    axes[1].plot(x, delay, color=GREEN, linewidth=2.3)
    axes[1].set(ylim=(1.7, 2.3), title="A Taylor jet measures the causal delay", ylabel="Group delay (samples)")
    axes[1].axvline(2/3, color=MUTED, linewidth=1, linestyle=":")
    axes[1].plot([2/3], [2], marker="o", markersize=8, markerfacecolor="white", markeredgecolor=GREEN)
    axes[1].annotate("Undefined at the zero of H\n(limit: 2 samples)", (2/3, 2.01), xytext=(0.43, 2.18),
                      fontsize=10, color=INK, arrowprops={"arrowstyle": "-", "color": MUTED})
    for ax in axes:
        ax.set(xlabel="Normalized frequency ω / π", xlim=(0, 1))
        ax.grid(True, which="major")
    title(fig, "One filter, several useful ways to evaluate it",
          "H(z) = (1 + z + z²)² / 9, with z = exp(−iω). A positive polynomial exponent represents a sample delay.",
          "Prepared split-complex batches produce the response; even/odd residues produce H(z) and H(−z); a complex dual supplies dH/dω.\n"
          "The unit-circle relation is explicitly promised. Plotting clips gains below −80 dB; group delay is masked at response zeros.")
    save(fig, output, "sensor_response")


def sensor_trace(data, output):
    values = rows(data / "applied" / "signal.csv")
    sample = np.array([number(r, "sample") for r in values])
    clean, noisy, filtered, delayed = [np.array([number(r, k) for r in values])
                                        for k in ["clean", "noisy", "filtered", "ideal_delayed"]]
    fig, axes = plt.subplots(2, 1, figsize=(12.5, 8), gridspec_kw={"height_ratios": [1.7, 1]})
    fig.subplots_adjust(left=0.085, right=0.96, top=0.76, bottom=0.17, hspace=0.44)
    axes[0].plot(sample, noisy, color="#aab5bd", linewidth=1.1, label="Noisy input")
    axes[0].plot(sample, delayed, color=INK, linestyle="--", linewidth=1.5, label="Clean reference delayed by 2 samples")
    axes[0].plot(sample, filtered, color=BLUE, linewidth=2, label="Causal filtered output")
    axes[0].axvspan(0, 4, color=GRID, alpha=0.7)
    axes[0].set(ylabel="Sensor units", title="Noise falls; fast features are also smoothed", xlim=(0, sample[-1]))
    residual = filtered-delayed
    axes[1].plot(sample, noisy-clean, color=ORANGE, linewidth=1.3, label="Input noise")
    axes[1].plot(sample, residual, color=BLUE, linewidth=1.7, label="Output minus delayed clean reference")
    axes[1].axhline(0, color=MUTED, linewidth=0.7)
    axes[1].axvspan(0, 4, color=GRID, alpha=0.7)
    axes[1].set(xlabel="Sample index", ylabel="Residual (sensor units)", xlim=(0, sample[-1]))
    for ax in axes:
        ax.grid(True, which="major")
        ax.legend(loc="upper right", fontsize=9, ncol=2)
    title(fig, "Smoothing reduces noise and softens fast features",
          "The reference is shifted by the known two-sample delay. Remaining transient error is distortion, not an alignment mistake.",
          "Deterministic synthetic trace; zero initial history (gray region). The residual includes filtered noise and smoothing distortion.\n"
          "Circular convolution is a separate boundary model, checked by reducing the signal/filter polynomial product modulo z⁴ − 1.")
    save(fig, output, "sensor_trace")


FIGURES = {f.__name__: f for f in [performance, throughput, grading, conditioning,
                                   representations, sensor_response, sensor_trace]}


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
