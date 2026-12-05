"""Compare the same Lift checkpoints on paired scenes across several seeds."""

import argparse
import csv
import hashlib
import sys
from pathlib import Path

VIZ = Path(__file__).resolve().parents[1]
LIFT = VIZ.parent / "Lift"
sys.path.insert(0, str(LIFT))

from environment import make_lift
from infer import load_policy, run_episode

STEPS = (5000, 10000, 15000, 20000)
EPISODES, LIMIT = 50, 200


def evaluate(run, seeds, output):
    from torch import set_num_threads

    set_num_threads(2)
    reference = {}
    counts = {seed: [] for seed in seeds}
    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("seed", "checkpoint_step", "episode", "initial_state_sha256", "success"))
        for step in STEPS:
            policy = load_policy(run / "checkpoints" / f"{step:06d}" / "pretrained_model", "cpu")
            for seed in seeds:
                env = make_lift(images=True, seed=seed)
                reset = env.reset
                initial = ""

                def record_reset():
                    nonlocal initial
                    obs = reset()
                    initial = hashlib.sha256(env.sim.get_state().flatten().tobytes()).hexdigest()
                    return obs

                env.reset = record_reset
                successes = 0
                try:
                    for episode in range(1, EPISODES + 1):
                        success = int(run_episode(env, policy, LIMIT))
                        key = seed, episode
                        if reference.setdefault(key, initial) != initial:
                            raise RuntimeError(f"Unmatched scene: seed {seed}, episode {episode}, step {step}")
                        successes += success
                        writer.writerow((seed, step, episode, initial, success))
                finally:
                    env.close()
                file.flush()
                counts[seed].append(successes)
                print(f"Step {step:>5} | seed {seed:>4}: {successes}/{EPISODES}", flush=True)
    if len(set(reference.values())) != len(seeds) * EPISODES:
        raise RuntimeError("Repeated initial scene across evaluation episodes")
    return counts


def save_plot(counts, baseline, path):
    import numpy as np
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    rates = np.array(list(counts.values())) * 100 / EPISODES
    figure = Figure(figsize=(10, 4.9), layout="constrained")
    FigureCanvasAgg(figure)
    heat, summary = figure.subplots(1, 2)
    xlabels = [f"{step // 1000}k" for step in STEPS]
    heat.imshow(rates, cmap="Blues", vmin=min(60, rates.min()), vmax=100, aspect="auto")
    heat.set(xticks=range(len(STEPS)), xticklabels=xlabels, yticks=range(len(counts)),
             yticklabels=list(counts), xlabel="Checkpoint step", ylabel="Reset seed", title="Each new seed")
    for (row, col), rate in np.ndenumerate(rates):
        heat.text(col, row, f"{rate:.0f}%", ha="center", va="center",
                  color="white" if rate >= 85 else "#14324b", fontweight="bold")

    for col, values in enumerate(rates.T):
        summary.scatter(col + np.linspace(-0.11, 0.11, len(counts)), values,
                        color="#5292b3", alpha=0.75, label="New seeds" if col == 0 else None)
    means = rates.mean(axis=0)
    summary.plot(range(len(STEPS)), means, "D-", color="#1f5b4e", lw=2, label="Mean of new seeds")
    if baseline:
        summary.scatter(range(len(STEPS)), baseline, facecolors="none", edgecolors="#a85836",
                        marker="s", s=42, label="Previous seed 42")
    for col, rate in enumerate(means):
        summary.annotate(f"{rate:.1f}%", (col, rate), xytext=(11, 5), textcoords="offset points", fontsize=9)
    summary.set(xticks=range(len(STEPS)), xticklabels=xlabels, xlim=(-0.4, 3.62),
                ylim=(min(60, rates.min() - 5, min(baseline, default=60) - 5), 104),
                xlabel="Checkpoint step", ylabel="Success rate (%)", title="Across seeds")
    summary.grid(axis="y", alpha=0.22)
    summary.legend(loc="lower center", frameon=False, fontsize=8)
    figure.suptitle(f"Panda Lift | {EPISODES} paired scenes per seed, up to {LIMIT} steps", fontweight="bold")
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=180)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=LIFT / "outputs" / "act_lift_20k")
    parser.add_argument("--seeds", type=int, nargs="+", default=[7, 123, 2025, 2026])
    parser.add_argument("--plot", type=Path, default=VIZ / "Plots" / "lift_seed_comparison.png")
    args = parser.parse_args()
    if min(args.seeds) < 0 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Seeds must be distinct nonnegative integers")

    folder = args.run / ("seed_eval_" + "_".join(map(str, args.seeds)))
    folder.mkdir()
    counts = evaluate(args.run, args.seeds, folder / "episodes.csv")
    with (folder / "summary.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("seed", "checkpoint_step", "successes", "failures", "success_rate"))
        for seed, values in counts.items():
            for step, n in zip(STEPS, values, strict=True):
                writer.writerow((seed, step, n, EPISODES - n, n / EPISODES))
    baseline = []
    old = args.run / "evaluation_summary.csv"
    if old.is_file() and 42 not in args.seeds:
        with old.open(encoding="utf-8") as file:
            rates = {int(row["checkpoint_step"]): float(row["success_rate"]) * 100 for row in csv.DictReader(file)}
        if all(step in rates for step in STEPS):
            baseline = [rates[step] for step in STEPS]
    save_plot(counts, baseline, args.plot)


if __name__ == "__main__":
    main()
