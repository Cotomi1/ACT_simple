"""Evaluate the four Lift checkpoints on the same 50 seeded resets."""

import csv
import hashlib
import sys
from pathlib import Path

import numpy as np
import torch
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure


output = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(output.parents[1]))
from environment import make_lift
from infer import load_policy, run_episode

STEPS = (5000, 10000, 15000, 20000)
SEED, EPISODES, LIMIT = 42, 50, 200


def evaluate():
    torch.set_num_threads(2)
    results = []
    reference = []
    with (output / "evaluation_episodes.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("checkpoint_step", "seed", "episode", "initial_state_sha256", "success"))
        for step in STEPS:
            policy = load_policy(output / "checkpoints" / f"{step:06d}" / "pretrained_model", "cpu")
            env = make_lift(images=True, seed=SEED)
            reset = env.reset
            state_hash = ""

            def record_reset():
                nonlocal state_hash
                obs = reset()
                state_hash = hashlib.sha256(env.sim.get_state().flatten().tobytes()).hexdigest()
                return obs

            # Verify the same initial simulator state for each paired episode.
            env.reset = record_reset
            successes = 0
            try:
                for episode in range(1, EPISODES + 1):
                    success = run_episode(env, policy, LIMIT)
                    if step == STEPS[0]:
                        reference.append(state_hash)
                    elif state_hash != reference[episode - 1]:
                        raise RuntimeError(f"Initial state mismatch at checkpoint {step}, episode {episode}")
                    successes += int(success)
                    writer.writerow((step, SEED, episode, state_hash, int(success)))
            finally:
                env.close()
            file.flush()
            results.append((step, successes, EPISODES - successes, successes / EPISODES))
            print(f"Checkpoint {step}: {successes}/{EPISODES} ({successes / EPISODES:.0%})", flush=True)
    assert len(set(reference)) == EPISODES
    with (output / "evaluation_summary.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("checkpoint_step", "successes", "failures", "success_rate"))
        writer.writerows(results)
    return results


def plot(results):
    loss = np.genfromtxt(output / "loss.csv", delimiter=",", names=True)
    figure = Figure(figsize=(8, 7), layout="constrained")
    FigureCanvasAgg(figure)
    loss_ax, eval_ax = figure.subplots(2, 1)
    loss_ax.plot(loss["step"], loss["loss"], color="#3977ac", alpha=0.28, lw=0.7, label="Per-step loss")
    window = 200
    mean = np.convolve(loss["loss"], np.ones(window) / window, mode="valid")
    loss_ax.plot(loss["step"][window - 1:], mean, color="#163f66", lw=1.6, label="200-step mean")
    for step in STEPS:
        loss_ax.axvline(step, color="#89949d", ls="--", lw=0.8)
    loss_ax.set(xlabel="Training step", ylabel="ACT loss (log scale)", yscale="log", xlim=(0, 20500))
    loss_ax.legend(loc="upper right", frameon=False)
    categories = [f"{step:,}" for step, *_ in results]
    success = [count for _, count, _, _ in results]
    failed = [count for _, _, count, _ in results]
    bars = eval_ax.bar(categories, success, color="#217a72", label="Success", width=0.58)
    eval_ax.bar(categories, failed, bottom=success, color="#bd5544", label="Failure", width=0.58)
    eval_ax.bar_label(bars, labels=[f"{n}/{EPISODES} ({n / EPISODES:.0%})" for n in success],
                      label_type="center", color="white", fontsize=10)
    eval_ax.set(xlabel="Checkpoint step", ylabel="Episodes", ylim=(0, 57),
                title=f"Paired Lift evaluation: seed {SEED}, {EPISODES} resets, up to {LIMIT} steps")
    eval_ax.legend(loc="upper right", frameon=False, ncols=2)
    figure.suptitle("Panda Lift | ACT from 0 to 20,000 steps", fontsize=15, fontweight="bold")
    figure.savefig(output / "training_and_success.png", dpi=180)


if __name__ == "__main__":
    plot(evaluate())
