"""Asymmetric residual SAC with a visual-only deployable Actor."""

import argparse
import copy
from functools import partial
from hashlib import file_digest
import json
from pathlib import Path
import time
from unittest.mock import patch

from gymnasium import spaces
import numpy as np
from scipy.spatial.transform import Rotation
import torch
from torch import nn
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.vec_env import SubprocVecEnv
from stable_baselines3.sac.policies import SACPolicy

from correction import capture, make_scene, reset_scene, run_policy, state_hash
from environment import CAMERAS
from residual_lift import (
    ALPHA, PENALTY, ResidualLiftEnv, append_csv, frozen_digest, get_frozen_act,
    shaped_reward, spatial_features, zero_actor_output,
)


ACT_FEATURE_CHANNELS = 256
VISUAL_GROUPS = 64
ACTOR_DIM = len(CAMERAS) * VISUAL_GROUPS * 3 + 9 + 7
CRITIC_DIM = 49
GAMMA = 0.95


class ObsKey(BaseFeaturesExtractor):
    """Select exactly one branch from a replay-buffer observation."""

    def __init__(self, observation_space, key):
        super().__init__(observation_space, features_dim=observation_space[key].shape[0])
        self.key = key

    def forward(self, observations):
        return observations[self.key]


class AsymmetricPolicy(SACPolicy):
    def make_actor(self, features_extractor=None):
        return super().make_actor(ObsKey(self.observation_space, "actor"))

    def make_critic(self, features_extractor=None):
        return super().make_critic(ObsKey(self.observation_space, "critic"))


class AsymmetricLiftEnv(ResidualLiftEnv):
    def __init__(self, seed, policy, wide=None, privileged=False, worker=0):
        self.mixed = wide is None
        self.privileged = privileged
        self.worker = worker
        super().__init__(seed, policy, wide=wide)
        actor = spaces.Box(-np.inf, np.inf, (ACTOR_DIM,), dtype=np.float32)
        self.observation_space = actor
        if privileged:
            critic = spaces.Box(-np.inf, np.inf, (CRITIC_DIM,), dtype=np.float32)
            self.observation_space = spaces.Dict({"actor": actor, "critic": critic})

    def reset(self, *, seed=None, options=None):
        if self.mixed:
            self.wide = (self.episode + self.worker) % 5 != 0
        return super().reset(seed=seed, options=options)

    def _select_base_action(self, batch):
        return self.policy.select_action(batch)

    @torch.inference_mode()
    def _observe(self, obs):
        # All Actor tensors come from render, robot proprioception, and frozen ACT.
        device = self.policy.config.device
        batch = {}
        for key, item in capture(self.sim, obs).items():
            tensor = torch.from_numpy(item)
            if key.startswith("observation.images."):
                tensor = tensor.permute(2, 0, 1).float().div(255)
            batch[key] = tensor.unsqueeze(0).to(device)
        self.base_action = self._select_base_action(batch)[0].cpu().numpy().copy()
        normalized = self.policy.normalize_inputs(batch)
        x = torch.cat([normalized[f"observation.images.{name}"] for name in CAMERAS], dim=0)
        for name, layer in self.policy.model.backbone.named_children():
            x = layer(x)
            if name == "layer3":
                break
        views, channels, height, width = x.shape
        if channels != ACT_FEATURE_CHANNELS or min(height, width) < 2:
            raise RuntimeError(f"Unexpected ACT spatial feature shape: {x.shape}")
        grouped = x.reshape(views, VISUAL_GROUPS, channels // VISUAL_GROUPS, height, width).mean(dim=2)
        visual = spatial_features(grouped).cpu().numpy()
        proprio = normalized["observation.state"][0].cpu().numpy()
        actor = np.concatenate((visual, proprio, self.base_action)).astype(np.float32, copy=False)
        if not self.privileged:
            return actor
        return {"actor": actor, "critic": self._physical_state(obs, proprio)}

    def _physical_state(self, obs, proprio):
        cube_position = obs["cube_pos"]
        cube_rotation = Rotation.from_quat(obs["cube_quat"])
        eef_rotation = Rotation.from_quat(obs["robot0_eef_quat"])
        relative_position = eef_rotation.inv().apply(cube_position - obs["robot0_eef_pos"])
        relative_rotation = (eef_rotation.inv() * cube_rotation).as_quat()
        table_offset = self.sim.model.mujoco_arena.table_offset
        gripper = self.sim.robots[0].gripper
        if isinstance(gripper, dict):
            gripper = gripper["right"]
        pads = [self.sim.check_contact(gripper.important_geoms[f"{side}_fingerpad"],
                                       self.sim.cube.contact_geoms) for side in ("left", "right")]
        cube_velocity = self.sim.sim.data.get_joint_qvel(self.sim.cube.joints[0])
        physical = np.concatenate(((cube_position - table_offset) * 10, obs["cube_quat"],
                                   relative_position * 10, relative_rotation, proprio,
                                   obs["robot0_joint_vel"], obs["robot0_gripper_qvel"],
                                   self.base_action, cube_velocity, pads,
                                   [self.hold / 10, self.steps / 200])).astype(np.float32)
        if physical.shape != (CRITIC_DIM,):
            raise RuntimeError(f"Unexpected Critic-only state dimension: {physical.shape}")
        return physical

    def act_state(self):
        if any(parameter.requires_grad for parameter in self.policy.parameters()):
            raise RuntimeError("ACT must be frozen within every worker.")
        return frozen_digest(self.policy)


def export_actor(actor, path=None):
    """Export the deterministic Actor as a single-tensor TorchScript module."""
    network = nn.Sequential(copy.deepcopy(actor.latent_pi), copy.deepcopy(actor.mu), nn.Tanh()).cpu().eval()
    example = torch.zeros(2, ACTOR_DIM)
    frozen = torch.jit.freeze(torch.jit.trace(network, example))
    if path is not None:
        tmp = path.with_suffix(".partial")
        frozen.save(str(tmp))
        tmp.replace(path)
    return frozen


def build_model(env, device, budget):
    model = SAC(AsymmetricPolicy, env, device=device, seed=8100, learning_rate=3e-4,
                gamma=GAMMA, ent_coef=0.02, buffer_size=max(budget, 2048), learning_starts=1024,
                train_freq=2, gradient_steps=8, batch_size=256,
                policy_kwargs={"net_arch": {"pi": [128, 128], "qf": [128, 128]},
                               "share_features_extractor": False}, verbose=1)
    return model


def make_worker(index, device):
    torch.set_num_threads(1)
    return Monitor(AsymmetricLiftEnv(8101 + index, get_frozen_act(device), privileged=True, worker=index))


class TrainTrace(BaseCallback):
    def __init__(self, output, interval, end):
        super().__init__()
        self.output = output
        self.interval = interval
        self.end = end
        self.next_export = interval

    def _on_step(self):
        for worker, (done, info) in enumerate(zip(self.locals["dones"], self.locals["infos"], strict=True)):
            if done:
                stats = info["episode"]
                append_csv(self.output / "training_episodes.csv", dict(
                    timestep=self.num_timesteps, worker=worker, wide=info["wide"], reward=stats["r"],
                    length=stats["l"], first_lift_step=info["first_lift_step"], hold_step=info["hold_step"],
                    longest_hold_steps=info["longest_hold_steps"]))
        if self.next_export < self.end and self.num_timesteps >= self.next_export:
            export_actor(self.model.actor, self.output / f"actor_{self.next_export}.pt")
            print(f"Saved visual Actor at {self.num_timesteps} steps", flush=True)
            self.next_export += self.interval
        return True


def train(args):
    args.output.mkdir(parents=True, exist_ok=False)
    env = SubprocVecEnv([partial(make_worker, worker, args.device) for worker in range(args.workers)],
                        start_method="spawn")
    try:
        before = env.env_method("act_state")
        if len(set(before)) != 1:
            raise RuntimeError("Training workers loaded different ACT weights.")
        model = build_model(env, args.device, args.timesteps)
        zero_actor_output(model)
        start = time.monotonic()
        model.learn(total_timesteps=args.timesteps,
                    callback=TrainTrace(args.output, args.save_every, args.timesteps), log_interval=24)
        export_actor(model.actor, args.output / f"actor_{args.timesteps}.pt")
        model.save(args.output / "asymmetric_sac_final")
        after = env.env_method("act_state")
        if before != after:
            raise RuntimeError("A frozen ACT worker changed during training.")
        elapsed = time.monotonic() - start
        (args.output / "training_summary.json").write_text(json.dumps({
            "steps": model.num_timesteps, "elapsed_s": elapsed, "frozen_act_state_sha256": before[0],
            "actor_observation_dim": ACTOR_DIM, "critic_observation_dim": CRITIC_DIM,
            "critic_action_dim": 7, "visual_update_hz": 20, "alpha": ALPHA, "lambda": PENALTY,
            "gamma": model.gamma, "workers": args.workers, "train_freq": model.train_freq.frequency,
            "gradient_steps": model.gradient_steps, "batch_size": model.batch_size,
            "learning_starts": model.learning_starts, "optimizer_seed": 8100,
            "sim_seeds": list(range(8101, 8101 + args.workers)),
        }, indent=2) + "\n", encoding="utf-8")
        print(f"Trained {model.num_timesteps} transitions in {elapsed:.1f} s.", flush=True)
    finally:
        env.close()


def evaluate(args):
    args.output.mkdir(parents=True, exist_ok=False)
    actor = torch.jit.load(str(args.model), map_location=args.device).eval()
    policy = get_frozen_act(args.device)
    for seed in args.seeds:
        env = AsymmetricLiftEnv(seed, policy, wide=args.wide)
        try:
            for episode in range(1, args.episodes + 1):
                obs, _ = env.reset()
                while True:
                    with torch.inference_mode():
                        delta = actor(torch.from_numpy(obs).unsqueeze(0).to(args.device))[0].cpu().numpy()
                    obs, _, terminated, truncated, metrics = env.step(delta)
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
    policy = get_frozen_act(args.device)
    train_env = AsymmetricLiftEnv(8301, policy, wide=True, privileged=True)
    try:
        obs, _ = train_env.reset()
        assert set(obs) == {"actor", "critic"}
        assert obs["actor"].shape == (ACTOR_DIM,) and obs["critic"].shape == (CRITIC_DIM,)
        assert all(np.isfinite(view).all() for view in obs.values())
        raw = train_env.sim._get_observations(force_update=True)
        policy.reset()
        actual = train_env._observe(raw)
        policy.reset()
        falsified = train_env._observe(dict(raw, cube_pos=np.ones(3), cube_quat=np.array([0, 0, 0, 1])))
        np.testing.assert_array_equal(actual["actor"], falsified["actor"])
        assert not np.array_equal(actual["critic"], falsified["critic"])

        # Check routing before zero initialization could hide an input dependency.
        model = build_model(train_env, args.device, 2048)
        batch = {key: torch.as_tensor(value, device=args.device).unsqueeze(0) for key, value in obs.items()}
        with torch.no_grad():
            original = model.actor(batch, deterministic=True)
            changed_physics = dict(batch, critic=batch["critic"] + 10)
            torch.testing.assert_close(original, model.actor(changed_physics, deterministic=True), atol=0, rtol=0)
            q = model.critic(batch, original)
            changed_pixels = dict(batch, actor=batch["actor"] + 10)
            assert not torch.equal(q[0], model.critic(changed_physics, original)[0])
            for old, new in zip(q, model.critic(changed_pixels, original), strict=True):
                torch.testing.assert_close(old, new, atol=0, rtol=0)
            torch.testing.assert_close(export_actor(model.actor)(batch["actor"].cpu()), original.cpu())
        zero_actor_output(model)
        actor = export_actor(model.actor)
        assert torch.equal(actor(batch["actor"].cpu()), torch.zeros(1, 7))
    finally:
        train_env.close()

    baseline = make_scene(8302)
    eval_env = AsymmetricLiftEnv(8302, policy, wide=True)
    try:
        initial = reset_scene(baseline, 8302, 1, True)
        digest = state_hash(baseline)
        expected, actions, _ = run_policy(baseline, policy, initial)
        with patch(f"{__name__}.capture", wraps=capture) as captured:
            obs, _ = eval_env.reset()
            assert eval_env.initial == digest and obs.shape == (ACTOR_DIM,)
            for v in actions:
                np.testing.assert_allclose(eval_env.base_action, v, atol=1e-6, rtol=0)
                with torch.no_grad():
                    delta = actor(torch.from_numpy(obs).unsqueeze(0))[0].numpy()
                obs, _, terminated, truncated, info = eval_env.step(delta)
            assert captured.call_count == len(actions) + 1
        assert terminated or truncated
        for key, value in expected.items():
            if isinstance(value, float):
                np.testing.assert_allclose(info[key], value, atol=1e-6, rtol=0)
            else:
                assert info[key] == value
        assert np.isclose(sum(shaped_reward(0, True, 0.05, 10, np.zeros(7)).values()), 7.1)
        print(f"PASS: Actor-only export, Critic-only privilege, 20 Hz vision, and {len(actions)} zero-residual actions.")
    finally:
        baseline.close()
        eval_env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("smoke", "train", "evaluate"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--timesteps", type=int, default=32000)
    parser.add_argument("--save-every", type=int, default=8000)
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--episodes", type=int, default=25)
    parser.add_argument("--wide", action="store_true")
    args = parser.parse_args()
    if min(args.workers, args.timesteps, args.save_every, args.episodes) < 1:
        parser.error("Worker count and rollout lengths must be positive")
    if args.mode != "smoke" and args.output is None:
        parser.error("--output is required for training and evaluation")
    if args.mode == "evaluate" and (args.model is None or args.seeds is None):
        parser.error("Evaluation requires --model and --seeds")
    if args.mode == "train" and (args.timesteps % (2 * args.workers) or args.save_every % args.workers):
        parser.error("Align total steps and checkpoints to the vector rollout length")
    {"smoke": smoke, "train": train, "evaluate": evaluate}[args.mode](args)


if __name__ == "__main__":
    main()
