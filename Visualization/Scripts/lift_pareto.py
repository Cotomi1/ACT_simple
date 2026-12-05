"""Plot the Pareto frontier of current and archived Lift evaluations."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib as mpl
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import NullLocator, PercentFormatter, StrMethodFormatter

VIZ = Path(__file__).resolve().parents[1]
SCENES = {(seed, episode) for seed in (42, 7, 123, 2025, 2026) for episode in range(1, 51)}
BLUE, LIGHT, INK = "#18588a", "#7da9cb", "#17354d"


def read_points(outputs):
    points, reference = [], {}
    for run in sorted(outputs.iterdir()):
        outcomes = defaultdict(dict)
        sources = (run / "evaluation_episodes.csv", *sorted(run.glob("seed_eval_*/episodes.csv")))
        for source in sources:
            if not source.is_file():
                continue
            with source.open(encoding="utf-8-sig", newline="") as file:
                for row in csv.DictReader(file):
                    step = int(row["checkpoint_step"])
                    key = int(row["seed"]), int(row["episode"])
                    if key not in SCENES:
                        continue
                    initial, success = row["initial_state_sha256"], int(row["success"])
                    if reference.setdefault(key, initial) != initial:
                        raise ValueError(f"Different initial states for seed/episode {key}: {source}")
                    if success not in (0, 1) or outcomes[step].setdefault(key, success) != success:
                        raise ValueError(f"Inconsistent success entry at {run.name}, step {step}, scene {key}")
        for step, scenes in sorted(outcomes.items()):
            if scenes.keys() != SCENES:
                raise ValueError(f"{run.name}, step {step}: expected all {len(SCENES)} paired scenes")
            points.append((step, sum(scenes.values()), run.name))
    if not points:
        raise ValueError(f"No paired Lift evaluations found in {outputs}")
    return sorted(points)


def pareto_front(points):
    # Collapse ties at each step, then keep only strict improvements over earlier steps.
    best_at_step = {}
    for step, successes, _ in points:
        best_at_step[step] = max(best_at_step.get(step, 0), successes)
    front, best = [], -1
    for step, successes in sorted(best_at_step.items()):
        if successes > best:
            front.append((step, successes))
            best = successes
    return front


def rate(successes):
    return 100 * successes / len(SCENES)


def draw(points, front, destination):
    mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "svg.fonttype": "none"})
    fig = Figure(figsize=(9.2, 4.25), facecolor="white")
    FigureCanvasAgg(fig)
    overview, zoom = fig.subplots(1, 2, sharey=True, gridspec_kw={"width_ratios": [1.22, 1]})
    fig.subplots_adjust(left=0.087, right=0.975, bottom=0.24, top=0.77, wspace=0.19)
    fig.text(0.087, 0.95, "Panda Lift  |  Training steps vs. success rate", fontsize=17,
             fontweight="bold", color=INK)
    fig.text(0.087, 0.874, "Five fixed seeds · 250 paired scenes per checkpoint · up to 200 steps per episode",
             fontsize=9, color="#4d667a")

    styles = {
        "act_lift_20k": ("o", 63, "white", BLUE, "20k run", 4),
        "act_lift_5200_fine": ("D", 23, LIGHT, BLUE, "5.2k run", 5),
        "act_lift_7k_fine": ("^", 72, "none", "#5684a6", "7k run (archived)", 3),
    }
    # Layer markers so the nearly coincident results at 5,000 steps remain visible.
    for ax in (overview, zoom):
        ax.plot([step for step, _ in front], [rate(n) for _, n in front],
                color=BLUE, linewidth=1.7, label="Pareto frontier", zorder=2)
        for run in sorted({run for _, _, run in points}):
            marker, size, face, edge, label, layer = styles.get(run, ("s", 28, LIGHT, BLUE, run, 3))
            selected = [(step, rate(n)) for step, n, name in points if name == run]
            x, y = zip(*selected)
            ax.scatter(x, y, s=size, marker=marker, facecolors=face, edgecolors=edge,
                       linewidths=1.05, label=label, zorder=layer)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e3eaf0", linewidth=0.75)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#99aaba")
        ax.tick_params(length=3, color="#99aaba", labelcolor=INK)
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax.set(xlabel="Training steps", ylim=(55, 102), yticks=range(60, 101, 10))
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))

    overview.set_xscale("log")
    overview.set(xticks=[3000, 4000, 5000, 7000, 10000, 15000, 20000],
                 xlim=(2750, max(p[0] for p in points) * 1.1), xlabel="Training steps (log scale)",
                 ylabel="Pooled success rate")
    overview.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    overview.xaxis.set_minor_locator(NullLocator())
    overview.set_title("A  All evaluated checkpoints", loc="left", color=INK, fontweight="bold", pad=10)
    zoom.set(xlim=(4750, 5250), xticks=range(4800, 5201, 100))
    zoom.set_title("B  Detail near 5,000 steps", loc="left", color=INK, fontweight="bold", pad=10)
    for step, successes, run in points:
        if run == "act_lift_5200_fine" and step <= 5000:
            dx, dy, ha = {4800: (9, -1, "left"), 4900: (-9, 3, "right")}.get(step, (0, 8, "center"))
            zoom.annotate(f"{rate(successes):.1f}%", (step, rate(successes)), xytext=(dx, dy),
                          textcoords="offset points", ha=ha, va="bottom", color=INK, fontsize=8.5)

    handles, labels = overview.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower left", bbox_to_anchor=(0.083, 0.087),
               ncols=len(labels), frameon=False, borderaxespad=0, columnspacing=2.0)
    ties = [(step, n) for step, n in front if sum((x, y) == (step, n) for x, y, _ in points) > 1]
    if ties:
        note = "; ".join(f"{step:,} steps ({n}/{len(SCENES)})" for step, n in ties)
        fig.text(0.087, 0.038, f"Overlapping frontier markers: {note}.", fontsize=8, color="#4d667a")
    destination.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "svg"):
        fig.savefig(destination / f"lift_pareto.{extension}", dpi=300)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=VIZ.parent / "Lift" / "outputs")
    parser.add_argument("--out-dir", type=Path, default=VIZ / "Plots")
    args = parser.parse_args()
    points = read_points(args.runs)
    front = pareto_front(points)
    draw(points, front, args.out_dir)
    for step, successes, run in points:
        marker = "frontier" if (step, successes) in front else "dominated"
        print(f"{run:22s} {step:>6,d}  {successes}/{len(SCENES)} ({rate(successes):.1f}%)  {marker}")


if __name__ == "__main__":
    main()
