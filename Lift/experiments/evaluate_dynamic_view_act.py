"""Closed-loop evaluation for the randomized ACT architecture comparison."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from correction import EPISODE_LIMIT, HOLD_STEPS, capture, make_scene, reset_scene, state_hash
from dynamic_view_act import VIEWS, load_experiment
from environment import controller_action
from residual_lift import append_csv
from temporal_ensemble import TemporalEnsemble, observation_due


PHASES = ("approach", "align", "grasp", "hold")
CONDITIONS = ("clear", "mask_third", "mask_wrist")
MASKED_VIEW = dict(zip(CONDITIONS[1:], VIEWS, strict=True))


def tensor_batch(raw, condition, device):
    batch = {}
    for key, value in raw.items():
        tensor = torch.from_numpy(value)
        if key in VIEWS:
            tensor = tensor.permute(2, 0, 1).float().div_(255)
            if key == MASKED_VIEW.get(condition):
                tensor.zero_()
        batch[key] = tensor.unsqueeze(0).to(device)
    return batch


def grasp_phase(env, obs, world_action, phase):
    if phase >= 2:
        return phase
    near = np.linalg.norm(obs["robot0_eef_pos"] - obs["cube_pos"]) <= 0.06
    gripper = env.robots[0].gripper
    if isinstance(gripper, dict):
        gripper = gripper["right"]
    contact = any(env.check_contact(gripper.important_geoms[f"{side}_finger"], env.cube.contact_geoms)
                  for side in ("left", "right"))
    if contact or (near and world_action[6] > 0):
        return 2
    return max(phase, int(near))


def rollout(env, policy, obs, condition, trace):
    policy.reset()
    overlap = isinstance(policy, TemporalEnsemble)
    model = policy.policy if overlap else policy
    first = None
    hold = longest = phase = 0
    max_z = float(obs["cube_pos"][2])
    history = []
    with torch.inference_mode():
        for step in range(1, EPISODE_LIMIT + 1):
            replanned = observation_due(policy)
            batch = tensor_batch(capture(env, obs), condition, policy.config.device) if replanned else {}
            action = policy.select_action(batch)[0].cpu().numpy()
            if not np.isfinite(action).all():
                raise ValueError("Invalid ACT action during closed-loop evaluation.")
            if trace:
                if replanned:
                    if overlap and policy.replans > 1:
                        previous = source_step, third, wrist
                    else:
                        previous = None
                    third, wrist = model.model.encoder.last_weights[0].cpu().tolist()
                    if min(third, wrist) < 0 or not np.isclose(third + wrist, 2, atol=1e-6, rtol=0):
                        raise ValueError("Invalid dynamic camera weights.")
                    source_step = step
                phase = grasp_phase(env, obs, action, phase)
                history.append(dict(step=step, source_step=source_step, phase=PHASES[phase],
                                    third_person=third, wrist=wrist))
                if overlap:
                    old_step, old_third, old_wrist = previous or (None, None, None)
                    history[-1].update(older_source_step=old_step, older_third_person=old_third,
                                       older_wrist=old_wrist, newer_action_weight=policy.new_weight if previous else 1.)
            obs, reward, done, _ = env.step(controller_action(env, action))
            max_z = max(max_z, float(obs["cube_pos"][2]))
            lifted = reward > 0
            if trace:
                history[-1]["lifted"] = int(lifted)
            if lifted and first is None:
                first = step
                phase = len(PHASES) - 1
                if trace:
                    history[-1]["phase"] = PHASES[phase]
            hold = hold + 1 if lifted else 0
            longest = max(hold, longest)
            if longest >= HOLD_STEPS or done:
                break
    if trace and longest >= HOLD_STEPS:
        stable_start = step - HOLD_STEPS + 1
        for row in history:
            if row["step"] >= stable_start:
                row["phase"] = "hold"
            elif row["phase"] == "hold":
                row["phase"] = "grasp"
    result = dict(first_lift_step=first, hold_step=step if longest >= HOLD_STEPS else None,
                  longest_hold_steps=longest, max_cube_z=max_z)
    if overlap:
        if policy.replans != (step + 9) // 10 or policy.blends != max(step - 10, 0):
            raise RuntimeError("Invalid overlap observation cadence.")
        result.update(executed_steps=step, observation_queries=policy.replans, blended_steps=policy.blends)
    return result, history


def write_trace(path, seed, episode, success, history):
    first = not path.exists()
    fields = ["seed", "episode", "success", *history[0]]
    with path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        if first:
            writer.writeheader()
        writer.writerows({"seed": seed, "episode": episode, "success": int(success), **row} for row in history)


def evaluate(args):
    policy, metadata = load_experiment(args.checkpoint, args.device)
    if args.overlap_ensemble:
        policy = TemporalEnsemble(policy)
    if args.trace and metadata["variant"] != "gated":
        raise ValueError("Gate traces require a gated ACT checkpoint.")
    args.output.mkdir(parents=True, exist_ok=False)
    env = make_scene(args.seed)
    try:
        if args.overlap_ensemble and (env.control_freq != 20 or policy.config.chunk_size != 100):
            raise ValueError("Aligned evaluation requires 20 Hz and 100 ACT output steps.")
        for episode in range(1, args.episodes + 1):
            obs = reset_scene(env, args.seed, episode, args.wide)
            initial = state_hash(env)
            xy = obs["cube_pos"][:2].copy()
            result, history = rollout(env, policy, obs, args.condition, args.trace)
            if history:
                write_trace(args.output / "gate_trace.csv", args.seed, episode, bool(result["hold_step"]), history)
            append_csv(args.output / "episodes.csv", dict(seed=args.seed, episode=episode, wide=int(args.wide),
                                                           initial_sha256=initial, initial_x=xy[0], initial_y=xy[1],
                                                           **result))
            print(f"{args.seed}/{episode} first={result['first_lift_step']} hold={result['hold_step']}", flush=True)
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--episodes", type=int, required=True)
    parser.add_argument("--wide", action="store_true")
    parser.add_argument("--condition", choices=CONDITIONS, default="clear")
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--overlap-ensemble", action="store_true")
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be positive")
    evaluate(args)


if __name__ == "__main__":
    main()
