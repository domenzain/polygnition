"""Render cyclic-point measurements: uv run --with matplotlib python benchmark/plot_cyclic_points.py."""
import argparse
import csv
import math
from pathlib import Path
import plot_toolbox as style
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D

plt = style.plt

ROOT = Path(__file__).resolve().parents[1]
DOMAINS = (("roots_of_unity", "Roots of unity · x = 1"),
           ("interior_circles", "Interior circles"),
           ("unit_circle", "Rotated unit circles"))


def read(path):
    with path.open() as stream:
        rows = list(csv.DictReader(line for line in stream if not line.startswith("#")))
    keys = set()
    for row in rows:
        key = tuple(row[k] for k in ("type", "domain", "degree", "points", "method"))
        if key in keys or None in row:
            raise ValueError(f"Malformed or duplicate row: {row}")
        keys.add(key)
        for field in ("median_ns_per_point", "min_ns_per_point", "max_ns_per_point"):
            if not math.isfinite(float(row[field])) or float(row[field]) <= 0:
                raise ValueError(f"Invalid timing: {row}")
        if not math.isfinite(float(row["max_abs_error"])):
            raise ValueError(f"Nonfinite error: {row}")
    return rows


def speedup(rows, output):
    degrees = sorted({int(r["degree"]) for r in rows})
    counts = sorted({int(r["points"]) for r in rows})
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    fig.subplots_adjust(left=0.12, right=0.97, top=0.78, bottom=0.22, hspace=0.35, wspace=0.13)
    cmap = LinearSegmentedColormap.from_list("cyclic_speedup", ["#bd6132", "#f5f5f2", "#247590"])
    for i, dtype in enumerate(("float", "double")):
        for j, (domain, name) in enumerate(DOMAINS):
            ax = axes[i, j]
            ratios = np.empty((len(counts), len(degrees)))
            for a, count in enumerate(counts):
                for b, degree in enumerate(degrees):
                    group = [r for r in rows if r["type"] == dtype and r["domain"] == domain
                             and int(r["points"]) == count and int(r["degree"]) == degree]
                    shared = next(float(r["median_ns_per_point"]) for r in group if r["method"] == "cyclic")
                    best = min(float(r["median_ns_per_point"]) for r in group if r["method"] != "cyclic")
                    ratios[a,b] = best / shared
            img = ax.imshow(np.log2(ratios), cmap=cmap, norm=Normalize(-3,3), aspect="auto")
            for (a,b), ratio in np.ndenumerate(ratios):
                ax.text(b,a,f"{ratio:.2f}×", ha="center", va="center", fontsize=11,
                        color="white" if abs(math.log2(ratio)) > 1.8 else style.INK)
            ax.set_xticks(range(len(degrees)), degrees)
            ax.set_yticks(range(len(counts)), [f"{n}" if n != 3 else "3 · direct DFT" for n in counts] if j == 0 else [])
            ax.set_xlabel("Polynomial degree D")
            if j == 0: ax.set_ylabel("Simultaneous point count N")
            ax.set_title(f"{name} · {'float32' if i == 0 else 'float64'}", pad=10)
            ax.tick_params(length=0)
            for spine in ax.spines.values(): spine.set_visible(False)
    cax = fig.add_axes((0.29,0.125,0.45,0.021))
    bar = fig.colorbar(img,cax=cax,orientation="horizontal",ticks=range(-3,4))
    bar.ax.set_xticklabels(["⅛×","¼×","½×","1×","2×","4×","8×"])
    bar.set_label("Speedup over fastest independent path · blue is faster", fontsize=10)
    style.title(fig, "Share a remainder across a cyclic sequence",
        "P(xωᵏ), k = 0…N−1: residue folds + powers of x + a small Fourier transform.",
        "Best baseline: independent Horner, independent automatic, automatic batch, and unit-circle Knuth batch where valid.\n"
        "Seven repeats; retained plans; setup excluded. One canonical grid or 128 varying orbits per call. The x = 1 fold keeps real coefficients real.\n"
        "One machine and coefficient set per degree. Colors saturate beyond ⅛×–8×; values below 1 are slowdowns.")
    style.save(fig,output,"cyclic_speedup")


def accuracy(rows,output):
    methods = ["independent_horner","automatic_batch","unit_circle_batch","cyclic"]
    labels = ["Independent Horner","Automatic batch","Unit-circle Knuth batch","Shared cyclic evaluation"]
    colors = [style.BLUE,style.ORANGE,style.GREEN,style.PURPLE]
    fig,axes=plt.subplots(2,3,figsize=(16,9))
    fig.subplots_adjust(left=0.08,right=0.97,top=0.74,bottom=0.17,wspace=0.24,hspace=0.35)
    for i,dtype in enumerate(("float","double")):
        for j,(domain,name) in enumerate(DOMAINS):
            ax=axes[i,j]
            for method,label,color in zip(methods,labels,colors):
                group=sorted([r for r in rows if r["type"]==dtype and r["domain"]==domain
                              and int(r["degree"])==128 and r["method"]==method],key=lambda r:int(r["points"]))
                if not group: continue
                ax.plot([int(r["points"]) for r in group], [float(r["max_abs_error"]) or np.nan for r in group],
                        color=color,marker="o",markersize=4,label=label)
            ax.set(xscale="log",yscale="log",title=f"{name} · {'float32' if i==0 else 'float64'}")
            ax.set_xticks([2,3,4,8,16,32],[2,3,4,8,16,32])
            if j==0: ax.set_ylabel("Maximum absolute error")
            if i==1: ax.set_xlabel("Simultaneous point count N")
            ax.grid(True,which="major")
    style.legend(fig,[Line2D([],[],color=c,marker="o",label=l) for c,l in zip(colors,labels)],columns=2,y=0.86)
    style.title(fig,"Measure accuracy alongside the speedup",
        "Degree 128 · each method is compared with an independent long-double power sum at the same rounded points.",
        "Maxima cover every output: one canonical grid or 128 varying orbits. Different N values sample different grids. Exact zeros are omitted on log axes.\n"
        "Cyclic identities are exact in the algebra and approximate for rounded complex roots. Absolute error also depends on coefficient scale.")
    style.save(fig,output,"cyclic_accuracy")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=ROOT/"docs/toolbox/data/cyclic_points.csv")
    parser.add_argument("--output",type=Path,default=ROOT/"docs/toolbox/figures")
    args=parser.parse_args()
    rows=read(args.data)
    args.output.mkdir(parents=True,exist_ok=True)
    speedup(rows,args.output)
    accuracy(rows,args.output)
    print(f"Wrote cyclic speedup and accuracy figures to {args.output}")


if __name__ == "__main__": main()
