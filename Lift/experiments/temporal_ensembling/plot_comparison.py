"""Compare the two 20 Hz Lift experiments using their saved summaries."""

import argparse
import csv
from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

HERE = Path(__file__).resolve().parent
WINDOWS = (10, 20, 40, 100)
INK, MUTED = "#17354d", "#4e6476"
BASE, ENSEMBLE = "#729ab8", "#18588a"


def read_rates(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return {
            (int(row["checkpoint_step"]), int(row["n_action_steps"])): float(row["success_rate"])
            for row in csv.DictReader(file) if row["seed"] == "all"
        }


def plot(baseline, ensemble, output):
    fig = Figure(figsize=(8.3, 4.1), facecolor="white")
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, 2, sharey=True)
    fig.subplots_adjust(left=0.12, right=0.96, top=0.73, bottom=0.26, wspace=0.15)
    fig.text(0.12, 0.94, "Panda Lift | Temporal ensembling at 20 Hz", color=INK,
             fontsize=16, fontweight="bold", va="top")
    fig.text(0.12, 0.855, "250 shared initial scenes per setting; up to 200 steps per episode",
             color=MUTED, fontsize=9)

    x = range(len(WINDOWS))
    for ax, step in zip(axes, (5000, 10000), strict=True):
        ax.plot(x, [baseline[step, n] for n in WINDOWS], color=BASE, marker="o", ms=3.4,
                lw=1.6, label="Baseline")
        ax.plot(x, [ensemble[step, n] for n in WINDOWS], color=ENSEMBLE, linestyle=(0, (4, 2)), lw=1.7,
                marker="o", ms=5.2, markerfacecolor="none", label="Temporal ensembling (50% overlap)")
        ax.set_title(f"{step:,}-step checkpoint", loc="left", color=INK, fontsize=10.5, fontweight="bold", pad=9)
        ax.set(xticks=list(x), xticklabels=WINDOWS, xlim=(-0.24, 3.30), ylim=(0.832, 1.025),
               yticks=(.85, .90, .95, 1))
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e2ebf2", lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#adbfcc")
        ax.tick_params(labelsize=9, labelcolor=INK, color="#adbfcc", length=3)

        gain = (ensemble[step, 40] - baseline[step, 40]) * 100
        ax.annotate(f"{gain:+.1f} pp", (2, (ensemble[step, 40] + baseline[step, 40]) / 2),
                    xytext=(10, -3), textcoords="offset points", ha="left", va="center", color=ENSEMBLE,
                    fontsize=8.5, bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5})

    axes[0].set_ylabel("Pooled success rate", color=INK, fontsize=10)
    fig.text(0.54, 0.13, "Prediction chunk length (n_action_steps)", ha="center", color=INK, fontsize=10)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncols=2, loc="lower center", bbox_to_anchor=(0.54, 0.035),
               frameon=False, fontsize=9, handlelength=2.5, labelcolor=INK)
    output.mkdir(parents=True, exist_ok=True)
    fig.savefig(output / "temporal_ensembling_comparison.png", dpi=250)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=HERE.parent / "action_step" / "results" / "summary.csv")
    parser.add_argument("--ensemble", type=Path, default=HERE / "results" / "summary.csv")
    parser.add_argument("--output", type=Path, default=HERE / "results")
    args = parser.parse_args()
    plot(read_rates(args.baseline), read_rates(args.ensemble), args.output)
