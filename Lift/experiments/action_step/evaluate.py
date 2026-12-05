"""Compare ACT execution horizons on the same 250 Panda Lift initial scenes."""

import argparse
import csv
import hashlib
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
LIFT = HERE.parents[1]
sys.path.insert(0, str(LIFT))

CHECKPOINTS = (5000, 10000)
HORIZONS = (10, 20, 40, 100)
SEEDS = (42, 7, 123, 2025, 2026)
EPISODES, LIMIT, CONTROL_HZ = 50, 200, 20


def read_reference(run):
    reference = {}
    paths = (run / "evaluation_episodes.csv", run / "seed_eval_7_123_2025_2026" / "episodes.csv")
    for path in paths:
        with path.open(encoding="utf-8-sig", newline="") as file:
            for row in csv.DictReader(file):
                key = int(row["seed"]), int(row["episode"])
                digest = row["initial_state_sha256"]
                if reference.setdefault(key, digest) != digest:
                    raise ValueError(f"Previous evaluations disagree about scene {key}")
    expected = {(seed, episode) for seed in SEEDS for episode in range(1, EPISODES + 1)}
    if reference.keys() != expected or len(set(reference.values())) != len(expected):
        raise ValueError("Expected 250 distinct reference scenes")
    return reference


def evaluate(run, step, horizon, reference, control_hz=CONTROL_HZ, policy_wrapper=None):
    import torch

    from environment import make_lift
    from infer import load_policy, run_episode

    torch.set_num_threads(2)
    model = run / "checkpoints" / f"{step:06d}" / "pretrained_model"
    policy = load_policy(model, "cpu")
    if policy.config.chunk_size != 100 or policy.config.temporal_ensemble_coeff is not None:
        raise ValueError(f"Expected ACT chunk size 100 without temporal ensembling: {model}")
    # ACT still predicts 100 actions; its queue takes the first `horizon` on each replan.
    policy.config.n_action_steps = horizon
    if policy_wrapper is not None:
        policy = policy_wrapper(policy, horizon)
    rows = []
    for seed in SEEDS:
        env = make_lift(images=True, seed=seed, control_freq=control_hz)
        try:
            if env.control_freq != control_hz or env.control_timestep != 1 / control_hz or env.horizon < LIMIT:
                raise RuntimeError("The Lift control frequency or episode limit changed")
            reset = env.reset

            def verify_reset():
                # robosuite's mjviewer reset rebuilds the sim without freeing the old render context.
                env._destroy_sim()
                obs = reset()
                digest = hashlib.sha256(env.sim.get_state().flatten().tobytes()).hexdigest()
                if digest != reference[seed, episode]:
                    raise RuntimeError(f"Initial state mismatch: seed {seed}, episode {episode}")
                return obs

            env.reset = verify_reset
            successes = 0
            for episode in range(1, EPISODES + 1):
                success = int(run_episode(env, policy, LIMIT))
                successes += success
                rows.append((step, horizon, seed, episode, reference[seed, episode], success))
        finally:
            env.close()
        print(f"RESULT checkpoint={step} n_action_steps={horizon} seed={seed} {successes}/{EPISODES}", flush=True)
    return rows


def summarize(rows, destination):
    path = destination / "episodes.csv"
    with path.open("x", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("checkpoint_step", "n_action_steps", "seed", "episode", "initial_state_sha256", "success"))
        writer.writerows(rows)

    results = {}
    with (destination / "summary.csv").open("x", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("checkpoint_step", "n_action_steps", "seed", "successes", "episodes", "success_rate"))
        for step in CHECKPOINTS:
            for horizon in HORIZONS:
                selected = [row for row in rows if row[:2] == (step, horizon)]
                for seed in (*SEEDS, "all"):
                    outcomes = [row[-1] for row in selected if seed == "all" or row[2] == seed]
                    count = EPISODES * (len(SEEDS) if seed == "all" else 1)
                    if len(outcomes) != count:
                        raise RuntimeError(f"Incomplete result: {step}, {horizon}, {seed}")
                    rate = sum(outcomes) / count
                    writer.writerow((step, horizon, seed, sum(outcomes), count, rate))
                    if seed == "all":
                        results[step, horizon] = rate
    return results


def plot(results, destination, control_hz=CONTROL_HZ, figure_name="action_step_success.png", *,
         title="Action execution horizon", x_label="Actions executed per observation (n_action_steps)",
         reference_ylim=None):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import PercentFormatter

    fig = Figure(figsize=(7.3, 4.0), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    x = range(len(HORIZONS))
    wide_range = min(results.values()) < 0.7
    for step, marker, color in zip(CHECKPOINTS, ("o", "s"), ("#18588a", "#6298bf"), strict=True):
        rates = [results[step, horizon] for horizon in HORIZONS]
        marker_style = {"markerfacecolor": "none", "markersize": 7} if wide_range and marker == "s" else {}
        ax.plot(x, rates, marker=marker, color=color, lw=1.8, label=f"{step:,}-step weights", **marker_style)
        for i, rate in enumerate(rates):
            tied = wide_range and results[CHECKPOINTS[0], HORIZONS[i]] == results[CHECKPOINTS[1], HORIZONS[i]]
            if tied and step == CHECKPOINTS[1]:
                continue
            above = (rate >= results[CHECKPOINTS[1], HORIZONS[i]]) if step == CHECKPOINTS[0] else (
                rate > results[CHECKPOINTS[0], HORIZONS[i]]
            )
            right = wide_range and above and not tied and i == 1
            ax.annotate(f"{rate:.1%}" + (" (both)" if tied else ""), (i, rate),
                        xytext=(8 if right else 0, 9 if above else -12),
                        textcoords="offset points", ha="left" if right else "center",
                        va="center", color=color, fontsize=8)
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax.set(xticks=list(x), xticklabels=HORIZONS, xlabel=x_label,
           ylabel="Pooled success rate", ylim=(-0.08 if wide_range else max(0, min(results.values()) - 0.06),
                                               1.045 if wide_range else 1.025))
    if reference_ylim is not None and min(results.values()) - 0.045 >= reference_ylim[0]:
        ax.set_ylim(reference_ylim)
    ax.set_yticks([p / 100 for p in range(0, 101, 20 if wide_range else 5) if p / 100 >= ax.get_ylim()[0]])
    ax.set_title(f"Panda Lift | {title}", loc="left", color="#17354d", fontweight="bold", pad=27)
    ax.text(0, 1.025, f"250 paired scenes per setting · {control_hz} Hz · up to 200 steps", transform=ax.transAxes,
            color="#4d667a", fontsize=8.5)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e3eaf0", lw=0.75)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper right" if wide_range else "lower center", frameon=False, ncols=2, fontsize=8.5)
    fig.savefig(destination / figure_name, dpi=250)


def main(control_hz=CONTROL_HZ, output=HERE / "results", figure_name="action_step_success.png", *,
         policy_wrapper=None, **plot_options):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=LIFT / "outputs" / "act_lift_20k")
    parser.add_argument("--output", type=Path, default=output)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    reference = read_reference(args.run)
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        parser.error("--output must be empty")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(evaluate, args.run, step, horizon, reference, control_hz, policy_wrapper)
                for step in CHECKPOINTS for horizon in HORIZONS]
        rows = sorted(row for job in as_completed(jobs) for row in job.result())
    plot(summarize(rows, args.output), args.output, control_hz, figure_name, **plot_options)


if __name__ == "__main__":
    main()
