"""Re-evaluate the dense Lift checkpoints on 500 held-out reset scenes."""

import argparse
import csv
import hashlib
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter, StrMethodFormatter

STEPS = tuple(range(4900, 5101, 20))
SEEDS = (73, 137, 211, 307, 419, 557, 661, 773, 887, 991)
EPISODES, LIMIT = 50, 200


def evaluate_checkpoint(run, step):
    import torch

    sys.path.insert(0, str(run.parents[1]))
    from environment import make_lift
    from infer import load_policy, run_episode

    checkpoint = run / "checkpoints" / f"{step:06d}"
    torch.set_num_threads(2)
    policy = load_policy(checkpoint / "pretrained_model", "cpu")
    if policy.config.n_action_steps != 100 or policy.config.temporal_ensemble_coeff is not None:
        raise RuntimeError("Expected the original 100-action inference setting")
    details, counts = [], []
    for seed in SEEDS:
        env = make_lift(images=True, seed=seed)
        reset = env.reset
        initial = ""

        def checked_reset():
            nonlocal initial
            # Preserve the original hard reset while releasing the old render context.
            env._destroy_sim()
            obs = reset()
            initial = hashlib.sha256(env.sim.get_state().flatten().tobytes()).hexdigest()
            return obs

        try:
            if env.control_freq != 20 or env.horizon < LIMIT:
                raise RuntimeError("Unexpected control frequency or episode limit")
            env.reset = checked_reset
            successes = 0
            for episode in range(1, EPISODES + 1):
                success = int(run_episode(env, policy, LIMIT))
                details.append((step, seed, episode, initial, success))
                successes += success
        finally:
            env.close()
        counts.append(successes)
        print(f"Step {step} | seed {seed}: {successes}/{EPISODES}", flush=True)
    return step, details, counts


def evaluate(run, output, workers):
    expected = {(seed, episode) for seed in SEEDS for episode in range(1, EPISODES + 1)}
    with (run / "evaluation_episodes.csv").open(encoding="utf-8-sig", newline="") as file:
        old = list(csv.DictReader(file))
    if set(SEEDS) & {int(row["seed"]) for row in old}:
        raise ValueError("A new seed overlaps the original evaluation")
    old_states = {row["initial_state_sha256"] for row in old}
    reference = None
    counts = {}
    with (output / "evaluation_episodes.csv").open("x", newline="", encoding="utf-8") as episodes, (
        output / "evaluation_summary.csv"
    ).open("x", newline="", encoding="utf-8") as summary, ProcessPoolExecutor(max_workers=workers) as pool:
        detail, table = csv.writer(episodes), csv.writer(summary)
        detail.writerow(("checkpoint_step", "seed", "episode", "initial_state_sha256", "success"))
        table.writerow(("checkpoint_step", "seed", "successes", "failures", "success_rate"))
        jobs = [pool.submit(evaluate_checkpoint, run, step) for step in STEPS]
        for job in as_completed(jobs):
            step, rows, by_seed = job.result()
            states = {(seed, episode): initial for _, seed, episode, initial, _ in rows}
            if states.keys() != expected or len(rows) != len(expected) or len(set(states.values())) != len(expected):
                raise RuntimeError(f"Incomplete or repeated initial states at checkpoint {step}")
            if reference is None:
                if old_states.intersection(states.values()):
                    raise RuntimeError("A held-out scene matches an original scene")
                reference = states
            elif states != reference:
                raise RuntimeError(f"Initial states differ at checkpoint {step}")
            detail.writerows(rows)
            for seed, successes in zip(SEEDS, by_seed, strict=True):
                table.writerow((step, seed, successes, EPISODES - successes, successes / EPISODES))
            total, n = sum(by_seed), EPISODES * len(SEEDS)
            table.writerow((step, "all", total, n - total, total / n))
            episodes.flush()
            summary.flush()
            counts[step] = by_seed
            print(f"Complete {step}: {total}/{n} ({total / n:.1%})", flush=True)
    return np.array([counts[step] for step in STEPS]).T


def plot(counts, output):
    rates = counts * 100 / EPISODES
    means = rates.mean(axis=0)
    figure = Figure(figsize=(9.2, 8), layout="constrained")
    FigureCanvasAgg(figure)
    line, heat = figure.subplots(2, 1, sharex=True, gridspec_kw={"height_ratios": [1.55, 1]})
    lower = min(75, rates.min() - 3)
    heat.imshow(rates, cmap="Blues", vmin=lower, vmax=100, aspect="auto",
                extent=(STEPS[0] - 10, STEPS[-1] + 10, len(SEEDS) - 0.5, -0.5))
    for (row, col), rate in np.ndenumerate(rates):
        heat.text(STEPS[col], row, f"{rate:.0f}%", ha="center", va="center", fontweight="bold", fontsize=8,
                  color="white" if rate >= (lower + 100) / 2 else "#142c43")
    heat.set(xticks=STEPS, yticks=range(len(SEEDS)), yticklabels=SEEDS,
             xlabel="Training steps", ylabel="Reset seed", title="B  Success rate by seed")
    heat.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    for col, values in enumerate(rates.T):
        line.scatter(STEPS[col] + np.linspace(-2.4, 2.4, len(SEEDS)), values, color="#7da9cb",
                     alpha=0.68, label="Individual seeds" if col == 0 else None)
    line.plot(STEPS, means, "D-", lw=1.7, ms=4.5, color="#18588a", label="Pooled success rate")
    peak = int(means.argmax())
    line.annotate(f"{STEPS[peak]:,} steps · {means[peak]:.1f}%", (STEPS[peak], means[peak]), xytext=(0, 12),
                  textcoords="offset points", ha="center", fontsize=9, color="#18588a", fontweight="bold")
    line.set(xlim=(STEPS[0] - 10, STEPS[-1] + 10), ylim=(lower - 5, 108),
             ylabel="Success rate", title="A  Across 500 new paired scenes")
    line.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    line.set_yticks([p for p in range(0, 101, 10) if p >= lower - 5])
    line.spines[["top", "right"]].set_visible(False)
    line.grid(axis="y", alpha=0.24)
    line.legend(loc="lower center", ncols=2, frameon=False, fontsize=8)
    figure.suptitle("Panda Lift | Dense checkpoint retest on 10 new seeds", fontsize=15, fontweight="bold")
    for extension in ("png", "svg"):
        figure.savefig(output / f"dense_checkpoint_new_seeds.{extension}", dpi=240)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run = args.run.resolve()
    output = (args.output or run / "new_seeds_10").resolve()
    output.mkdir(parents=True, exist_ok=True)
    plot(evaluate(run, output, args.workers), output)
