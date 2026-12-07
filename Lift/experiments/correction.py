"""Collect scripted corrections after failed Lift rollouts and evaluate ACT."""

import argparse
import csv
import hashlib
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

LIFT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LIFT))

from environment import CAMERAS, IMAGE_SIZE, controller_action, make_lift, policy_observation
from infer import DEFAULT_CHECKPOINT, load_policy
from temporal_ensemble import observation_due


HOLD_STEPS = 10  # 0.5 seconds at 20 Hz.
ACTION_STEPS = 20
EPISODE_LIMIT = 200
TAKEOVER_STEP = 65


def make_scene(seed):
    env = make_lift(images=True, seed=seed)
    env.hard_reset = False
    # Only render when ACT replans or an expert training frame is saved.
    for camera in CAMERAS:
        env.modify_observable(f"{camera}_image", "enabled", False)
    return env


def reset_scene(env, seed, episode, wide):
    obs = env.reset()
    if wide:
        rng = np.random.default_rng([seed, episode, 84])
        offset = rng.uniform(-0.07, 0.07, size=2)
        if np.max(np.abs(offset)) <= 0.03:
            axis = np.argmax(np.abs(offset))
            offset[axis] = np.copysign(0.035, offset[axis])
        joint = env.cube.joints[0]
        target = env.sim.data.get_joint_qpos(joint).copy()
        target[:2] = offset
        env.sim.data.set_joint_qpos(joint, target)
        env.sim.forward()
        obs = env._get_observations(force_update=True)
    return obs


def capture(env, obs):
    frames = dict(obs)
    for camera in CAMERAS:
        image = env.sim.render(width=IMAGE_SIZE, height=IMAGE_SIZE, camera_name=camera)
        frames[f"{camera}_image"] = np.ascontiguousarray(image[::-1])
    return policy_observation(frames)


def state_hash(env):
    return hashlib.sha256(env.sim.get_state().flatten().tobytes()).hexdigest()


def scripted_expert(env, obs, reference_quat, budget, record):
    """Open and retreat, approach from above, grip, lift, and hold."""
    reference = Rotation.from_quat(reference_quat)
    phase = "retreat"
    samples = []
    first_lift = None
    consecutive = 0
    close_steps = 0
    reached = None
    target = None
    for step in range(1, budget + 1):
        eef = obs["robot0_eef_pos"]
        cube = obs["cube_pos"]
        if phase == "retreat":
            if target is None:
                target = eef.copy()
                target[2] = max(target[2], 0.95)
            if step >= 8 and eef[2] >= target[2] - 0.017:
                phase = "approach"
        if phase == "approach":
            target = cube + [0, 0, 0.095]
            if np.linalg.norm(target - eef) < 0.014:
                phase = "descend"
        if phase == "descend":
            target = cube + [0, 0, 0.003]
            if np.linalg.norm(target - eef) < 0.010:
                phase = "grip"
                reached = target.copy()
        if phase == "grip":
            target = reached
            close_steps += 1
            if close_steps >= 10:
                phase = "lift"
        if phase == "lift":
            target = reached + [0, 0, 0.13]

        action = np.zeros(7, dtype=np.float32)
        action[:3] = np.clip(1.4 * (target - eef) / 0.05, -0.65, 0.65)
        rotation = reference * Rotation.from_quat(obs["robot0_eef_quat"]).inv()
        action[3:6] = np.clip(rotation.as_rotvec() / 0.5, -0.35, 0.35)
        action[6] = 1 if phase in ("grip", "lift") else -1
        if record:
            samples.append({**capture(env, obs), "action": action.copy()})
        obs, reward, done, _ = env.step(controller_action(env, action))
        first_lift = first_lift or (step if reward > 0 else None)
        consecutive = consecutive + 1 if reward > 0 else 0
        if consecutive >= HOLD_STEPS:
            return samples, first_lift, step, phase
        if done:
            break
    return samples, first_lift, None, phase


def run_policy(env, policy, obs, observe=None):
    import torch

    first_lift = None
    consecutive = longest = 0
    actions, takeover_state = [], None
    max_height = float(obs["cube_pos"][2])
    policy.reset()
    with torch.inference_mode():
        for step in range(1, EPISODE_LIMIT + 1):
            batch = {}
            if observation_due(policy):
                for key, value in capture(env, obs).items():
                    value = torch.from_numpy(value)
                    if key.startswith("observation.images."):
                        value = value.permute(2, 0, 1).float().div(255)
                    batch[key] = value.unsqueeze(0).to(policy.config.device)
            action = policy.select_action(batch)[0].cpu().numpy().copy()
            actions.append(action)
            obs, reward, done, _ = env.step(controller_action(env, action))
            max_height = max(max_height, float(obs["cube_pos"][2]))
            if step == TAKEOVER_STEP:
                takeover_state = state_hash(env)
            first_lift = first_lift or (step if reward > 0 else None)
            consecutive = consecutive + 1 if reward > 0 else 0
            longest = max(longest, consecutive)
            if observe is not None:
                observe(step, obs, action, reward, consecutive)
            if longest >= HOLD_STEPS or done:
                break
    return {
        "first_lift_step": first_lift, "hold_step": step if longest >= HOLD_STEPS else None,
        "longest_hold_steps": longest, "max_cube_z": max_height,
    }, actions, takeover_state


def run_scenarios(args):
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    if args.mode == "collect":
        (out / "corrections").mkdir()
    policy = load_policy(args.checkpoint, args.device)
    if policy.config.temporal_ensemble_coeff is not None:
        raise ValueError("Use an ACT checkpoint with the standard action queue.")
    policy.config.n_action_steps = ACTION_STEPS
    n_corrections = 0
    for seed in args.seeds:
        env = make_scene(seed)
        replay = make_scene(seed) if args.mode == "collect" else None
        try:
            for episode in range(1, args.episodes + 1):
                obs = reset_scene(env, seed, episode, args.wide)
                initial = state_hash(env)
                initial_xy = obs["cube_pos"][:2].copy()
                if replay:
                    replay_obs = reset_scene(replay, seed, episode, args.wide)
                    if initial != state_hash(replay):
                        raise RuntimeError(f"Initial replay state differs for {seed}/{episode}")
                    reference_quat = replay_obs["robot0_eef_quat"].copy()
                result, actions, takeover_state = run_policy(env, policy, obs)
                correction = ""
                takeover = expert_steps = None
                if replay and result["hold_step"] is None:
                    takeover = TAKEOVER_STEP
                    for action in actions[:takeover]:
                        replay_obs, _, _, _ = replay.step(controller_action(replay, action))
                    if state_hash(replay) != takeover_state:
                        raise RuntimeError(f"Replay diverged before correction for {seed}/{episode}")
                    samples, _, expert_steps, phase = scripted_expert(
                        replay, replay_obs, reference_quat, EPISODE_LIMIT - takeover, record=True
                    )
                    if expert_steps is not None:
                        correction = f"seed{seed}_episode{episode}.npz"
                        arrays = {key: np.stack([sample[key] for sample in samples]) for key in samples[0]}
                        np.savez_compressed(out / "corrections" / correction, **arrays)
                        n_corrections += 1
                    print(f"  expert: {expert_steps or phase} ({n_corrections} saved)", flush=True)
                row = dict(seed=seed, episode=episode, wide=int(args.wide), initial_sha256=initial,
                           initial_x=initial_xy[0], initial_y=initial_xy[1], **result,
                           takeover_step=takeover, expert_steps=expert_steps, correction=correction)
                path = out / "episodes.csv"
                new = not path.exists()
                with path.open("a", newline="", encoding="utf-8") as file:
                    writer = csv.DictWriter(file, fieldnames=row)
                    if new:
                        writer.writeheader()
                    writer.writerow(row)
                print(f"{seed}/{episode} first={result['first_lift_step']} hold={result['hold_step']}", flush=True)
                if args.mode == "collect" and n_corrections >= args.target:
                    return
        finally:
            env.close()
            if replay:
                replay.close()


def check_expert(args):
    env = make_scene(args.seeds[0])
    try:
        for episode in range(1, args.episodes + 1):
            obs = reset_scene(env, args.seeds[0], episode, args.wide)
            _, first, held, phase = scripted_expert(env, obs, obs["robot0_eef_quat"], 135, False)
            print(f"expert {episode}: first={first}, hold={held}, final phase={phase}", flush=True)
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("expert", "collect", "evaluate"))
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--episodes", type=int, default=25)
    parser.add_argument("--target", type=int, default=20)
    parser.add_argument("--wide", action="store_true", help="Use a wider initial cube placement distribution.")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    if args.episodes < 1 or args.target < 1:
        parser.error("--episodes and --target must be positive")
    if args.mode == "expert":
        check_expert(args)
    elif args.output is None:
        parser.error("--output is required for collection and evaluation")
    else:
        args.output = args.output.resolve()
        run_scenarios(args)


if __name__ == "__main__":
    main()
