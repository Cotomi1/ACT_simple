"""Frozen ACT with a visual residual policy trained by off-policy SAC."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import time

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback
from stable_baselines3.common.monitor import Monitor

from correction import (
    ACTION_STEPS, DEFAULT_CHECKPOINT, EPISODE_LIMIT, HOLD_STEPS,
    capture, controller_action, make_scene, reset_scene, run_policy, state_hash,
)
from environment import CAMERAS
from infer import load_policy


ALPHA = 0.20
PENALTY = 0.05
VISUAL_PERIOD = 4
FEATURE_CHANNELS = 256
OBS_SIZE = len(CAMERAS) * FEATURE_CHANNELS * 3 + 9 + 7
MODEL_SHA256 = "2ae5b521b0b686c333e79788a8d70c7d244f2479373778d08589c7d11e4bb445"


def spatial_features(features):
    """Per-channel expected XY positions plus log-mean activation."""
    _, _, height, width = features.shape
    values = features.flatten(2)
    logits = 4 * values / values.amax(dim=2, keepdim=True).clamp_min(1e-4)
    weights = torch.softmax(logits, dim=2)
    y, x = torch.meshgrid(torch.linspace(-1, 1, height, device=features.device),
                          torch.linspace(-1, 1, width, device=features.device), indexing="ij")
    xy = weights @ torch.stack((x.flatten(), y.flatten()), dim=-1)
    return torch.cat((xy, values.mean(dim=2, keepdim=True).clamp_min(0).log1p()), dim=2).flatten()


def shaped_reward(distance_m, both_pads, height_m, consecutive, delta):
    return {
        "reach": 0.25 * (1 - np.tanh(10 * distance_m)),
        "grasp": 0.35 * both_pads,
        "lift": np.clip(height_m / 0.04, 0, 1),
        "hold": 0.5 * (height_m > 0.04) + 5.0 * (consecutive >= HOLD_STEPS),
        "residual": -PENALTY * float(delta @ delta),
    }


def frozen_digest(policy):
    digest = hashlib.sha256()
    for name, tensor in policy.state_dict().items():
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def get_frozen_act(device):
    with (DEFAULT_CHECKPOINT / "model.safetensors").open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != MODEL_SHA256:
            raise RuntimeError("Unexpected ACT starting checkpoint.")
    policy = load_policy(DEFAULT_CHECKPOINT, device)
    if policy.config.temporal_ensemble_coeff is not None:
        raise RuntimeError("Expected the standard ACT action queue.")
    policy.config.n_action_steps = ACTION_STEPS
    return policy.eval().requires_grad_(False)


class ResidualLiftEnv(gym.Env):
    def __init__(self, seed, policy, wide=None, alpha=ALPHA):
        super().__init__()
        self.sim = make_scene(seed)
        self.policy = policy
        self.scene_seed = seed
        self.wide = wide
        self.alpha = alpha
        self.episode = 0
        self.action_space = gym.spaces.Box(-1, 1, (7,), dtype=np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (OBS_SIZE,), dtype=np.float32)

    @torch.inference_mode()
    def _observe(self, obs):
        # The camera renderer and proprioception are the only observation sources.
        proprio = np.concatenate((obs["robot0_joint_pos"], obs["robot0_gripper_qpos"]), dtype=np.float32)
        device = self.policy.config.device
        batch = {"observation.state": torch.from_numpy(proprio).unsqueeze(0).to(device)}
        refresh = self.steps % VISUAL_PERIOD == 0 or not self.policy._action_queue
        if refresh:
            frames = capture(self.sim, obs)
            for camera in CAMERAS:
                key = f"observation.images.{camera}"
                batch[key] = torch.from_numpy(frames[key]).permute(2, 0, 1).float().div(255).unsqueeze(0).to(device)
        self.base_action = self.policy.select_action(batch)[0].cpu().numpy().copy()
        normalized = self.policy.normalize_inputs(batch)
        if refresh:
            x = torch.cat([normalized[f"observation.images.{name}"] for name in CAMERAS], dim=0)
            for name, layer in self.policy.model.backbone.named_children():
                x = layer(x)
                if name == "layer3":
                    break
            if x.ndim != 4 or x.shape[1] != FEATURE_CHANNELS or x.shape[-1] <= 1:
                raise RuntimeError(f"Unexpected spatial ACT feature layout: {x.shape}")
            self.visual = spatial_features(x).cpu().numpy()
        state = normalized["observation.state"][0].cpu().numpy()
        values = np.concatenate((self.visual, state, self.base_action)).astype(np.float32, copy=False)
        if values.shape != self.observation_space.shape:
            raise RuntimeError("Unexpected residual observation dimension.")
        return values

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.episode += 1
        self.is_wide = self.wide if self.wide is not None else self.episode % 2 == 0
        obs = reset_scene(self.sim, self.scene_seed, self.episode, self.is_wide)
        self.initial = state_hash(self.sim)
        self.initial_xy = obs["cube_pos"][:2].copy()
        self.steps = self.hold = self.longest = 0
        self.first = None
        self.max_z = float(obs["cube_pos"][2])
        self.policy.reset()
        return self._observe(obs), {"initial_sha256": self.initial}

    def step(self, residual):
        self.steps += 1
        delta = np.clip(np.asarray(residual, dtype=np.float32), -1, 1)
        executed = self.base_action + self.alpha * delta
        obs, _, done, _ = self.sim.step(controller_action(self.sim, executed))
        # Simulator object geometry is read here for reward and logged outcomes.
        cube = obs["cube_pos"]
        height = float(cube[2] - self.sim.model.mujoco_arena.table_offset[2])
        self.max_z = max(self.max_z, float(cube[2]))
        lifted = height > 0.04
        if self.first is None and lifted:
            self.first = self.steps
        self.hold = self.hold + 1 if lifted else 0
        self.longest = max(self.longest, self.hold)
        terminated = self.hold >= HOLD_STEPS
        truncated = not terminated and (self.steps >= EPISODE_LIMIT or done)
        distance = float(np.linalg.norm(obs["robot0_eef_pos"] - cube))
        grasp = self.sim._check_grasp(self.sim.robots[0].gripper, self.sim.cube)
        parts = shaped_reward(distance, grasp, height, self.hold, delta)
        info = dict(parts, first_lift_step=self.first, hold_step=self.steps if terminated else None,
                    longest_hold_steps=self.longest, max_cube_z=self.max_z, wide=int(self.is_wide),
                    residual_norm=float(np.linalg.norm(delta)))
        return self._observe(obs), float(sum(parts.values())), terminated, truncated, info

    def close(self):
        self.sim.close()


def zero_actor_output(model):
    with torch.no_grad():
        model.actor.mu.weight.zero_()
        model.actor.mu.bias.zero_()
        model.actor.log_std.weight.zero_()
        model.actor.log_std.bias.fill_(-2.0)


class TrainingTrace(BaseCallback):
    def __init__(self, path):
        super().__init__()
        self.path = path

    def _on_step(self):
        info = self.locals["infos"][0]
        if self.locals["dones"][0]:
            stats = info["episode"]
            record = dict(timestep=self.num_timesteps, wide=info["wide"], reward=stats["r"],
                          length=stats["l"], first_lift_step=info["first_lift_step"], hold_step=info["hold_step"],
                          longest_hold_steps=info["longest_hold_steps"])
            append_csv(self.path, record)
        return True


def append_csv(path, row):
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(row))
        if new:
            writer.writeheader()
        writer.writerow(row)


def train(args):
    args.output.mkdir(parents=True, exist_ok=False)
    policy = get_frozen_act(args.device)
    before = frozen_digest(policy)
    env = ResidualLiftEnv(args.seeds[0], policy)
    try:
        model = SAC("MlpPolicy", Monitor(env), device=args.device, seed=7100, learning_rate=3e-4,
                    gamma=0.70, ent_coef=0.02, buffer_size=max(args.timesteps, 1024), learning_starts=512,
                    train_freq=4, gradient_steps=4, batch_size=128, policy_kwargs={"net_arch": [128, 128]},
                    verbose=1)
        zero_actor_output(model)
        # Use a valid observation as a cold-start test without consuming a training reset.
        delta = model.predict(np.zeros(OBS_SIZE, np.float32), deterministic=True)[0]
        if not np.array_equal(delta, np.zeros(7)):
            raise RuntimeError("Residual actor must start at zero.")
        callbacks = CallbackList([TrainingTrace(args.output / "training_episodes.csv"),
                                  CheckpointCallback(save_freq=args.save_every, save_path=args.output,
                                                     name_prefix="sac")])
        start = time.monotonic()
        model.learn(total_timesteps=args.timesteps, callback=callbacks, log_interval=20)
        model.save(args.output / "sac_final")
        after = frozen_digest(policy)
        if before != after or any(p.requires_grad for p in policy.parameters()):
            raise RuntimeError("Frozen ACT changed during training.")
        elapsed = time.monotonic() - start
        (args.output / "training_summary.json").write_text(json.dumps({
            "steps": model.num_timesteps, "elapsed_s": elapsed, "frozen_act_state_sha256": after,
            "features": OBS_SIZE, "visual_update_period_steps": VISUAL_PERIOD,
            "alpha": ALPHA, "lambda": PENALTY, "gamma": model.gamma,
            "seed": 7100, "sim_seed": args.seeds[0], "batch_size": model.batch_size,
            "train_freq": model.train_freq.frequency, "gradient_steps": model.gradient_steps,
            "learning_starts": model.learning_starts, "fixed_entropy_coefficient": model.ent_coef,
        }, indent=2) + "\n", encoding="utf-8")
        print(f"Trained {model.num_timesteps} transitions in {elapsed:.1f} s.")
    finally:
        env.close()


def evaluate(args):
    args.output.mkdir(parents=True, exist_ok=False)
    policy = get_frozen_act(args.device)
    model = SAC.load(args.model, device=args.device)
    for seed in args.seeds:
        env = ResidualLiftEnv(seed, policy, wide=args.wide)
        try:
            for episode in range(1, args.episodes + 1):
                obs, _ = env.reset()
                while True:
                    action = model.predict(obs, deterministic=True)[0]
                    obs, _, terminated, truncated, metrics = env.step(action)
                    if terminated or truncated:
                        break
                append_csv(args.output / "episodes.csv", dict(
                    seed=seed, episode=episode, wide=int(args.wide), initial_sha256=env.initial,
                    initial_x=env.initial_xy[0], initial_y=env.initial_xy[1],
                    **{key: metrics[key] for key in ("first_lift_step", "hold_step", "longest_hold_steps", "max_cube_z")}
                ))
                print(f"{seed}/{episode} first={metrics['first_lift_step']} hold={metrics['hold_step']}", flush=True)
        finally:
            env.close()


def smoke(args):
    # Hash and endpoint parity with zero residual on an independent wide initial state.
    policy = get_frozen_act(args.device)
    seed = args.seeds[0]
    baseline = make_scene(seed)
    env = ResidualLiftEnv(seed, policy, wide=True)
    try:
        base_obs = reset_scene(baseline, seed, 1, True)
        initial = state_hash(baseline)
        expected, actions, _ = run_policy(baseline, policy, base_obs)
        obs, _ = env.reset()
        assert initial == env.initial
        assert obs.shape == (OBS_SIZE,) and np.isfinite(obs).all()
        for base_action in actions:
            np.testing.assert_allclose(base_action, env.base_action, rtol=0, atol=1e-6)
            _, reward, terminated, truncated, info = env.step(np.zeros(7, np.float32))
            assert np.isfinite(reward)
        assert terminated or truncated
        for key, value in expected.items():
            if isinstance(value, float):
                np.testing.assert_allclose(info[key], value, rtol=0, atol=1e-6)
            elif info[key] != value:
                raise AssertionError(f"Zero residual changed {key}: {info[key]} != {value}")
        peak = shaped_reward(0, True, 0.05, 10, np.zeros(7))
        assert np.isclose(sum(peak.values()), 7.1)
        print(f"Zero residual matched {len(actions)} ACT actions and rollout results. Observation size {OBS_SIZE}.")
    finally:
        baseline.close()
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("smoke", "train", "evaluate"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    parser.add_argument("--timesteps", type=int, default=12000)
    parser.add_argument("--save-every", type=int, default=4000)
    parser.add_argument("--episodes", type=int, default=25)
    parser.add_argument("--wide", action="store_true")
    args = parser.parse_args()
    if args.mode != "smoke" and args.output is None:
        parser.error("--output is required for training and evaluation")
    if args.mode == "evaluate" and args.model is None:
        parser.error("--model is required for evaluation")
    if args.mode != "evaluate" and len(args.seeds) != 1:
        parser.error("Use exactly one seed for training or a smoke run")
    if min(args.timesteps, args.save_every, args.episodes) < 1:
        parser.error("Training and evaluation lengths must be positive")
    {"smoke": smoke, "train": train, "evaluate": evaluate}[args.mode](args)


if __name__ == "__main__":
    main()
