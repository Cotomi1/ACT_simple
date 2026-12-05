"""Evaluate the dense checkpoint sweep on the original 250 Lift scenes."""

import csv
import hashlib
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter, StrMethodFormatter

OUTPUT = Path(sys.argv[1]).resolve()
STEPS = tuple(range(4900, 5101, 20))
SEEDS = (42, 7, 123, 2025, 2026)
EPISODES, LIMIT = 50, 200
sys.path.insert(0, str(OUTPUT.parents[1]))


def reference_states(previous):
    states = {}
    for path in (previous / "evaluation_episodes.csv",
                 previous / "seed_eval_7_123_2025_2026" / "episodes.csv"):
        with path.open(encoding="utf-8") as file:
            for row in csv.DictReader(file):
                key = int(row["seed"]), int(row["episode"])
                initial = row["initial_state_sha256"]
                if states.setdefault(key, initial) != initial:
                    raise RuntimeError(f"Previous records disagree for {key}")
    expected = {(seed, i) for seed in SEEDS for i in range(1, EPISODES + 1)}
    if set(states) != expected or len(set(states.values())) != len(expected):
        raise RuntimeError("Expected 250 distinct previous scenes")
    return states


def wait_for_checkpoint(log, checkpoint):
    deadline = time.monotonic() + 3600
    marker = f"Checkpoint: {checkpoint}"
    while True:
        content = log.read_text(encoding="utf-8-sig", errors="replace") if log.is_file() else ""
        if marker in content:
            return
        if "Traceback (most recent call last)" in content or time.monotonic() > deadline:
            raise RuntimeError(f"Training did not produce {checkpoint}")
        time.sleep(5)


def evaluate_checkpoint(step, reference, log):
    import torch

    from environment import make_lift
    from infer import load_policy, run_episode

    checkpoint = OUTPUT / "checkpoints" / f"{step:06d}"
    wait_for_checkpoint(log, checkpoint)
    torch.set_num_threads(2)
    policy = load_policy(checkpoint / "pretrained_model", "cpu")
    if policy.config.n_action_steps != 100 or policy.config.temporal_ensemble_coeff is not None:
        raise RuntimeError("Expected the original 100-action inference setting")
    details, counts = [], []
    for seed in SEEDS:
        env = make_lift(images=True, seed=seed)
        reset = env.reset
        episode = 0

        def checked_reset():
            # Preserve the original hard reset while releasing the old render context.
            env._destroy_sim()
            obs = reset()
            digest = hashlib.sha256(env.sim.get_state().flatten().tobytes()).hexdigest()
            if digest != reference[seed, episode]:
                raise RuntimeError(f"Scene mismatch: step {step}, seed {seed}, episode {episode}")
            return obs

        try:
            if env.control_freq != 20 or env.horizon < LIMIT:
                raise RuntimeError("Unexpected control frequency or episode limit")
            env.reset = checked_reset
            successes = 0
            for episode in range(1, EPISODES + 1):
                success = int(run_episode(env, policy, LIMIT))
                details.append((step, seed, episode, reference[seed, episode], success))
                successes += success
        finally:
            env.close()
        counts.append(successes)
        print(f"Step {step} | seed {seed}: {successes}/{EPISODES}", flush=True)
    return step, details, counts


def evaluate(previous, log, workers):
    reference = reference_states(previous)
    counts = {}
    with (OUTPUT / "evaluation_episodes.csv").open("x", newline="", encoding="utf-8") as episodes, (
        OUTPUT / "evaluation_summary.csv"
    ).open("x", newline="", encoding="utf-8") as summary, ProcessPoolExecutor(max_workers=workers) as pool:
        detail, table = csv.writer(episodes), csv.writer(summary)
        detail.writerow(("checkpoint_step", "seed", "episode", "initial_state_sha256", "success"))
        table.writerow(("checkpoint_step", "seed", "successes", "failures", "success_rate"))
        jobs = [pool.submit(evaluate_checkpoint, step, reference, log) for step in STEPS]
        for job in as_completed(jobs):
            step, rows, by_seed = job.result()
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


def plot(counts):
    rates = counts * 100 / EPISODES
    means = rates.mean(axis=0)
    figure = Figure(figsize=(9.2, 6.6), layout="constrained")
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
             ylabel="Success rate", title="A  Across the same 250 scenes")
    line.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    line.set_yticks([p for p in range(0, 101, 10) if p >= lower - 5])
    line.spines[["top", "right"]].set_visible(False)
    line.grid(axis="y", alpha=0.24)
    line.legend(loc="lower center", ncols=2, frameon=False, fontsize=8)
    figure.suptitle("Panda Lift | Dense checkpoint sweep near 5,000 steps", fontsize=15, fontweight="bold")
    for extension in ("png", "svg"):
        figure.savefig(OUTPUT / f"dense_checkpoint_success.{extension}", dpi=240)


if __name__ == "__main__":
    previous = OUTPUT.parent / "act_lift_20k"
    log = Path(sys.argv[2]) if len(sys.argv) > 2 else OUTPUT / "training.log"
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    plot(evaluate(previous, log, workers))
