"""Re-evaluate the five early checkpoints on the previous 250 Lift scenes."""

import csv
import hashlib
import sys
import time
from pathlib import Path

import numpy as np
import torch
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

OUTPUT = Path(sys.argv[1]).resolve()
STEPS = (3000, 4000, 5000, 6000, 7000)
SEEDS = (42, 7, 123, 2025, 2026)
EPISODES, LIMIT = 50, 200
sys.path.insert(0, str(OUTPUT.parents[1]))
from environment import make_lift
from infer import load_policy, run_episode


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


def evaluate(previous, log):
    torch.set_num_threads(2)
    reference = reference_states(previous)
    counts = []
    with (OUTPUT / "evaluation_episodes.csv").open("x", newline="", encoding="utf-8") as episodes, (
        OUTPUT / "evaluation_summary.csv"
    ).open("x", newline="", encoding="utf-8") as summary:
        detail, table = csv.writer(episodes), csv.writer(summary)
        detail.writerow(("checkpoint_step", "seed", "episode", "initial_state_sha256", "success"))
        table.writerow(("checkpoint_step", "seed", "successes", "failures", "success_rate"))
        for step in STEPS:
            checkpoint = OUTPUT / "checkpoints" / f"{step:06d}"
            wait_for_checkpoint(log, checkpoint)
            policy = load_policy(checkpoint / "pretrained_model", "cpu")
            by_seed = []
            for seed in SEEDS:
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
                        if initial != reference[seed, episode]:
                            raise RuntimeError(f"Scene mismatch: step {step}, seed {seed}, episode {episode}")
                        detail.writerow((step, seed, episode, initial, success))
                        successes += success
                finally:
                    env.close()
                table.writerow((step, seed, successes, EPISODES - successes, successes / EPISODES))
                episodes.flush()
                summary.flush()
                print(f"Step {step} | seed {seed}: {successes}/{EPISODES}", flush=True)
                by_seed.append(successes)
            counts.append(by_seed)
    return np.array(counts).T


def plot(counts):
    rates = counts * 100 / EPISODES
    means = rates.mean(axis=0)
    labels = [f"{step // 1000}k" for step in STEPS]
    figure = Figure(figsize=(10.8, 4.7), layout="constrained")
    FigureCanvasAgg(figure)
    heat, line = figure.subplots(1, 2)
    lower = min(75, rates.min() - 3)
    heat.imshow(rates, cmap="Blues", vmin=lower, vmax=100, aspect="auto")
    for (row, col), rate in np.ndenumerate(rates):
        heat.text(col, row, f"{rate:.0f}%", ha="center", va="center", fontweight="bold",
                  color="white" if rate >= (lower + 100) / 2 else "#142c43")
    heat.set(xticks=range(len(STEPS)), xticklabels=labels, yticks=range(len(SEEDS)), yticklabels=SEEDS,
             xlabel="Checkpoint", ylabel="Reset seed", title="Success rate by seed")
    for col, values in enumerate(rates.T):
        line.scatter(col + np.linspace(-0.14, 0.14, len(SEEDS)), values, color="#5595b8",
                     alpha=0.68, label="Individual seeds" if col == 0 else None)
    line.plot(range(len(STEPS)), means, "D-", lw=2, color="#22665a", label="Mean across five seeds")
    for col, rate in enumerate(means):
        line.annotate(f"{rate:.1f}%", (col, rate), xytext=(8, 7), textcoords="offset points", fontsize=9)
    line.set(xticks=range(len(STEPS)), xticklabels=labels, xlim=(-0.35, 4.6), ylim=(lower, 104),
             xlabel="Checkpoint", ylabel="Success rate (%)", title="Across the same 250 scenes")
    line.grid(axis="y", alpha=0.24)
    line.legend(loc="lower center", frameon=False, fontsize=8)
    figure.suptitle("Panda Lift | Early checkpoint comparison", fontsize=15, fontweight="bold")
    figure.savefig(OUTPUT / "early_checkpoint_success.png", dpi=180)


if __name__ == "__main__":
    previous = OUTPUT.parent / "act_lift_20k"
    log = Path(sys.argv[2]) if len(sys.argv) > 2 else OUTPUT / "training.log"
    plot(evaluate(previous, log))
