"""Anchored asymmetric SAC for Lift with bounded pose residuals."""

import argparse
from collections import Counter
from functools import partial
import json
import multiprocessing as mp
from pathlib import Path
import time
from unittest.mock import patch

import gymnasium as gym
import numpy as np
import torch
from torch.nn import functional as F
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.type_aliases import DictReplayBufferSamples
from stable_baselines3.common.utils import polyak_update
from stable_baselines3.common.vec_env import SubprocVecEnv

from asymmetric_residual_lift import (
    ACTOR_DIM, CRITIC_DIM, GAMMA, AsymmetricLiftEnv, AsymmetricPolicy, export_actor,
)
from align_act_study import RECOMMENDED_HASH, sha256
from correction import EPISODE_LIMIT, HOLD_STEPS, make_scene, reset_scene, run_policy, state_hash
from environment import controller_action
from infer import load_policy
from residual_lift import MODEL_SHA256, PENALTY, append_csv, frozen_digest, get_frozen_act, zero_actor_output
from temporal_ensemble import TemporalEnsemble


CAPS = np.array([0.10] * 3 + [0.05] * 3, dtype=np.float32)
SHIFT_LIMIT = 0.015
SHIFT_PENALTY = 0.25
SLEW_PENALTY = 0.10
ANCHOR_FRACTION = 0.25
WARM_UPDATES = 2000
PRESEED = 9201
TRAINSEED = 9301
TRAIN_STEPS = 32000
CHECKPOINTS = (8000, 16000, 24000, 32000)
BRANCHES = ("actor", "critic")
QUADRANTS = ((1, 1), (-1, 1), (-1, -1), (1, -1))
METRICS = ("first_lift_step", "hold_step", "longest_hold_steps", "max_cube_z",
           "first_contact_step", "first_both_pads_step", "first_stable_grasp_step",
           "prelift_xy_shift_mm", "shift_penalty_triggered", "peak_pose_residual", "peak_residual_slew")


def b2_base(device, weights):
    if weights is None:
        return get_frozen_act(device)
    policy = load_policy(weights, device).eval().requires_grad_(False)
    if policy.config.chunk_size != 100 or policy.config.temporal_ensemble_coeff is not None:
        raise ValueError("Use a 100-step stock ACT with external 20/10 fusion.")
    return policy


def base_metadata(weights):
    return {"base_checkpoint_sha256": RECOMMENDED_HASH if weights else MODEL_SHA256,
            "base_replan_stride": 10 if weights else 20}


def bounded_action(base, delta):
    command = base.copy()
    command[:6] += CAPS * delta
    return command


def reward_parts(distance, both_pads, progress, next_progress, lifted, success, failed,
                 shifted_now, delta, previous):
    difference = delta - previous
    return {
        "reach": 0.25 * (1 - np.tanh(10 * distance)),
        "grasp": 0.35 * both_pads,
        "lift_progress": GAMMA * (0.0 if success or failed else next_progress) - progress,
        "hold": 0.5 * lifted + 5.0 * success,
        "residual": -PENALTY * float(delta @ delta),
        "slew": -SLEW_PENALTY * float(difference @ difference),
        "shift": -SHIFT_PENALTY * shifted_now,
    }


class B2LiftEnv(AsymmetricLiftEnv):
    """Expose simulator extras to Q during training and to the metric logger."""

    def __init__(self, seed, policy, wide=None, privileged=False, worker=0, overlap=False):
        super().__init__(seed, policy, wide=wide, privileged=privileged, worker=worker)
        self.base_controller = TemporalEnsemble(policy) if overlap else policy
        self.action_space = gym.spaces.Box(-1, 1, (len(CAPS),), dtype=np.float32)
        if privileged:
            extra = len(CAPS) + 6  # previous command, initial cube XYZ, shift flag and grasp history
            self.observation_space["critic"] = gym.spaces.Box(
                -np.inf, np.inf, (CRITIC_DIM + extra,), dtype=np.float32)
        self.gripper = self.sim.robots[0].gripper
        if isinstance(self.gripper, dict):
            self.gripper = self.gripper["right"]
        self.table = self.sim.model.mujoco_arena.table_offset

    def _select_base_action(self, batch):
        return self.base_controller.select_action(batch)

    def _physical_state(self, obs, proprio):
        physical = super()._physical_state(obs, proprio)
        history = np.concatenate((self.previous, (self.initial_cube - self.table) * 10,
                                  [self.shift_flag, self.grasped, min(self.pad_streak, 3) / 3]))
        return np.concatenate((physical, history), dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        gym.Env.reset(self, seed=seed)
        self.is_wide = (self.episode + self.worker) % 5 != 0 if self.mixed else self.wide
        self.episode += 1
        obs = reset_scene(self.sim, self.scene_seed, self.episode, self.is_wide)
        quadrant = (options or {}).get("quadrant")
        if quadrant is not None:
            joint = self.sim.cube.joints[0]
            pose = self.sim.sim.data.get_joint_qpos(joint).copy()
            pose[:2] = np.abs(pose[:2]) * quadrant
            self.sim.sim.data.set_joint_qpos(joint, pose)
            self.sim.sim.forward()
            obs = self.sim._get_observations(force_update=True)
        self.initial = state_hash(self.sim)
        self.initial_cube = obs["cube_pos"].copy()
        self.initial_xy = self.initial_cube[:2]
        self.lift_z = float(self.table[2] + 0.04)
        self.max_z = float(self.initial_cube[2])
        self.steps = self.hold = self.longest = self.pad_streak = 0
        self.first = self.first_contact = self.first_both = self.first_stable = None
        self.progress = self.peak_shift = self.peak_residual = self.peak_slew = 0.0
        self.shift_flag = self.grasped = False
        self.previous = np.zeros(self.action_space.shape, dtype=np.float32)
        self.reward_totals = Counter()
        self.base_controller.reset()
        return self._observe(obs), {"initial_sha256": self.initial}

    def _pad_state(self):
        object_geoms = self.sim.cube.contact_geoms
        both = all(self.sim.check_contact(self.gripper.important_geoms[f"{side}_fingerpad"], object_geoms)
                   for side in ("left", "right"))
        if self.first_contact is None and any(
            self.sim.check_contact(self.gripper.important_geoms[f"{side}_finger"], object_geoms)
            for side in ("left", "right")
        ):
            self.first_contact = self.steps
        if both and self.first_both is None:
            self.first_both = self.steps
        self.pad_streak = self.pad_streak + 1 if both else 0
        if self.pad_streak >= 3 and self.first_stable is None:
            self.first_stable = self.steps
        self.grasped |= self.pad_streak >= 3
        return both

    def step(self, action):
        self.steps += 1
        delta = np.clip(np.asarray(action, dtype=np.float32), -1, 1)
        command = bounded_action(self.base_action, delta)
        obs, _, interrupted, _ = self.sim.step(controller_action(self.sim, command))
        cube = obs["cube_pos"]
        self.max_z = max(self.max_z, float(cube[2]))
        lifted = bool(cube[2] > self.lift_z)
        both = self._pad_state()
        shift = float(np.linalg.norm(cube[:2] - self.initial_xy))
        shifted_now = not (self.shift_flag or self.grasped or lifted) and shift >= SHIFT_LIMIT
        self.shift_flag |= shifted_now
        if self.first is None:
            self.peak_shift = max(self.peak_shift, shift)
            if lifted:
                self.first = self.steps
        self.hold = self.hold + 1 if lifted else 0
        self.longest = max(self.hold, self.longest)
        success = self.hold >= HOLD_STEPS
        time_limit = self.steps >= EPISODE_LIMIT and not success
        terminated = success or time_limit
        truncated = bool(interrupted and not terminated)
        next_progress = float(np.clip((cube[2] - self.initial_cube[2]) /
                                      max(self.lift_z - self.initial_cube[2], 1e-6), 0, 1))
        parts = reward_parts(float(np.linalg.norm(obs["robot0_eef_pos"] - cube)), both,
                             self.progress, next_progress, lifted, success, time_limit,
                             shifted_now, delta, self.previous)
        self.peak_residual = max(self.peak_residual, float(np.linalg.norm(CAPS * delta)))
        self.peak_slew = max(self.peak_slew, float(np.linalg.norm(CAPS * (delta - self.previous))))
        self.progress = next_progress
        self.previous = delta
        self.reward_totals.update(parts)
        info = dict(parts, wide=int(self.is_wide), initial_sha256=self.initial,
                    first_lift_step=self.first, hold_step=self.steps if success else None,
                    longest_hold_steps=self.longest, max_cube_z=self.max_z, timeout_failure=time_limit,
                    first_contact_step=self.first_contact, first_both_pads_step=self.first_both,
                    first_stable_grasp_step=self.first_stable, prelift_xy_shift_mm=1000 * self.peak_shift,
                    shift_penalty_triggered=int(self.shift_flag), peak_pose_residual=self.peak_residual,
                    peak_residual_slew=self.peak_slew, reward_totals=dict(self.reward_totals))
        return self._observe(obs), float(sum(parts.values())), terminated, truncated, info


def diagnostic_row(info):
    return {**{name: info[name] for name in METRICS},
            **{f"reward_{name}": value for name, value in info["reward_totals"].items()}}


def discounted_returns(rewards):
    returns = np.empty(len(rewards), dtype=np.float32)
    value = 0.0
    for index in range(len(rewards) - 1, -1, -1):
        value = rewards[index] + GAMMA * value
        returns[index] = value
    return returns


def collect_worker(worker, device, weights):
    torch.set_num_threads(1)
    seed = PRESEED + worker
    rng = np.random.default_rng(seed)
    env = B2LiftEnv(seed, b2_base(device, weights), wide=False, privileged=True, overlap=weights is not None)
    schedule = [(None, False)] * 4 + [(quadrant, False) for quadrant in QUADRANTS for _ in range(3)]
    schedule += [(QUADRANTS[(index + worker) % 4], True) for index in range(3)]
    rng.shuffle(schedule)
    records, rows = [], []
    try:
        for episode, (quadrant, explore) in enumerate(schedule, start=1):
            env.wide = quadrant is not None
            obs, _ = env.reset(options={"quadrant": quadrant})
            transitions = {key: [] for key in (*BRANCHES, *(f"next_{key}" for key in BRANCHES),
                                               "delta", "reward", "done")}
            while True:
                if explore:
                    if env.steps % 5 == 0:
                        noise = np.clip(rng.normal(0, 0.22, len(CAPS)), -0.45, 0.45).astype(np.float32)
                    delta = 0.75 * env.previous + 0.25 * noise
                else:
                    delta = np.zeros(len(CAPS), dtype=np.float32)
                next_obs, reward, terminated, truncated, info = env.step(delta)
                for key in BRANCHES:
                    transitions[key].append(obs[key])
                    transitions[f"next_{key}"].append(next_obs[key])
                transitions["delta"].append(delta)
                transitions["reward"].append(reward)
                transitions["done"].append(terminated)
                obs = next_obs
                if terminated or truncated:
                    break
            if truncated:
                raise RuntimeError("Offline trajectories must end at a defined task outcome.")
            n = len(transitions["reward"])
            records.append({**{key: np.asarray(values, dtype=np.float32) for key, values in transitions.items()},
                            "returns": discounted_returns(transitions["reward"]),
                            "explore": np.full(n, explore), "success": np.full(n, bool(info["hold_step"])),
                            "validation": np.full(n, episode in (4, 12)),
                            "episode": np.full(n, worker * len(schedule) + episode, dtype=np.int16)})
            rows.append(dict(seed=seed, episode=episode, wide=int(env.wide), quadrant=str(quadrant),
                             explored=int(explore), initial_sha256=env.initial, transitions=n,
                             **diagnostic_row(info)))
        print(f"Offline worker {worker} collected {len(rows)} episodes and "
              f"{sum(row['transitions'] for row in rows)} transitions.", flush=True)
        return records, rows
    finally:
        env.close()


def collect(args):
    args.output.mkdir(parents=True, exist_ok=False)
    with mp.get_context("spawn").Pool(processes=8) as pool:
        batches = pool.starmap(collect_worker, [(worker, args.device, args.base_weights) for worker in range(8)])
    records = [record for histories, _ in batches for record in histories]
    rows = [row for _, cases in batches for row in cases]
    if len({row["initial_sha256"] for row in rows}) != len(rows):
        raise RuntimeError("Offline initial states must be distinct.")
    for quadrant in QUADRANTS:
        if sum(not row["explored"] and row["quadrant"] == str(quadrant) for row in rows) != 24:
            raise RuntimeError(f"Missing zero-residual coverage for quadrant {quadrant}.")
    for row in rows:
        append_csv(args.output / "episodes.csv", row)
    archive = {key: np.concatenate([record[key] for record in records]) for key in records[0]}
    np.savez_compressed(args.output / "bank.npz", **archive)
    write_json(args.output / "summary.json", {
        "episodes": len(rows), "transitions": len(archive["reward"]),
        "zero_normal": sum(not row["explored"] and not row["wide"] for row in rows),
        "zero_wide": sum(not row["explored"] and row["wide"] for row in rows),
        "perturbed_wide": sum(row["explored"] for row in rows),
        "zero_residual_successes": sum(bool(row["hold_step"]) and not row["explored"] for row in rows),
        "validation_episodes": len(np.unique(archive["episode"][archive["validation"]])),
        **base_metadata(args.base_weights),
    })


class OfflineBank:
    def __init__(self, archive, device):
        self.rng = np.random.default_rng(9300)
        self.warm = np.flatnonzero(~archive["validation"])
        self.validation = np.flatnonzero(archive["validation"])
        self.baseline = np.flatnonzero(~archive["explore"] & ~archive["validation"])
        self.anchor = np.flatnonzero(~archive["explore"] & archive["success"] & ~archive["validation"])
        self.data = {name: torch.as_tensor(archive[name], device=device) for name in (
            *BRANCHES, *(f"next_{key}" for key in BRANCHES), "delta", "reward", "done", "returns")}

    def indices(self, group, size):
        return self.rng.choice(group, size=size, replace=True)

    def sample(self, indices):
        data = self.data
        return DictReplayBufferSamples(
            {key: data[key][indices] for key in BRANCHES}, data["delta"][indices],
            {key: data[f"next_{key}"][indices] for key in BRANCHES}, data["done"][indices, None],
            data["reward"][indices, None],
        )


def mix_replay(online, baseline):
    return DictReplayBufferSamples(
        {key: torch.cat((online.observations[key], baseline.observations[key])) for key in BRANCHES},
        torch.cat((online.actions, baseline.actions)),
        {key: torch.cat((online.next_observations[key], baseline.next_observations[key])) for key in BRANCHES},
        torch.cat((online.dones, baseline.dones)), torch.cat((online.rewards, baseline.rewards)),
    )


class AnchoredSAC(SAC):
    def update_critic(self, data, targets):
        loss = 0.5 * sum(F.mse_loss(value, targets) for value in self.critic(data.observations, data.actions))
        self.critic.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self.critic.optimizer.step()
        return loss.detach()

    def train(self, gradient_steps, batch_size=256):
        if self.num_timesteps < 256:
            return
        bank = self.offline
        self.policy.set_training_mode(True)
        baseline_count = int(batch_size * ANCHOR_FRACTION)
        critic_losses, actor_losses, anchor_losses, advantages = [], [], [], []
        for _ in range(gradient_steps):
            online = self.replay_buffer.sample(batch_size - baseline_count, env=self._vec_normalize_env)
            baseline = bank.sample(bank.indices(bank.baseline, baseline_count))
            data = mix_replay(online, baseline)
            with torch.no_grad():
                next_action, next_logp = self.actor.action_log_prob(data.next_observations)
                next_q = torch.minimum(*self.critic_target(data.next_observations, next_action))
                target = data.rewards + (1 - data.dones) * self.gamma * (
                    next_q - self.ent_coef_tensor * next_logp[:, None])
            critic_losses.append(self.update_critic(data, target))
            self._n_updates += 1
            if self._n_updates % 2 == 0:
                action, logp = self.actor.action_log_prob(data.observations)
                anchor = {"actor": bank.data["actor"][bank.indices(bank.anchor, baseline_count)]}
                bc = self.actor(anchor, deterministic=True).square().sum(dim=1).mean()
                self.critic.requires_grad_(False)
                try:
                    q_pi = torch.minimum(*self.critic(data.observations, action))
                    objective = (self.ent_coef_tensor * logp[:, None] - q_pi).mean() + bc
                    self.actor.optimizer.zero_grad(set_to_none=True)
                    objective.backward()
                    self.actor.optimizer.step()
                finally:
                    self.critic.requires_grad_(True)
                actor_losses.append(objective.detach())
                anchor_losses.append(bc.detach())
                with torch.no_grad():
                    zero_q = torch.minimum(*self.critic(data.observations, torch.zeros_like(action)))
                    advantages.append((q_pi - zero_q).mean())
            polyak_update(self.critic.parameters(), self.critic_target.parameters(), self.tau)
        self.logger.record("train/n_updates", self._n_updates)
        for name, values in (("critic_loss", critic_losses), ("actor_loss", actor_losses),
                             ("anchor_squared_residual", anchor_losses), ("value_gain_vs_zero", advantages)):
            if values:
                self.logger.record_mean(f"train/{name}", torch.stack(values).mean().item())


def build(env, device):
    model = AnchoredSAC(AsymmetricPolicy, env, device=device, seed=9300, learning_rate=3e-4,
                       gamma=GAMMA, ent_coef=0.02, buffer_size=TRAIN_STEPS, learning_starts=0,
                       train_freq=2, gradient_steps=8, batch_size=256, verbose=1,
                       policy_kwargs={"net_arch": {"pi": [128, 128], "qf": [128, 128]},
                                      "share_features_extractor": False})
    zero_actor_output(model)
    for group in model.actor.optimizer.param_groups:
        group["lr"] = 1e-4
    return model


def val_mae(model, bank):
    with torch.no_grad():
        indices = bank.validation
        data = bank.sample(indices)
        prediction = torch.minimum(*model.critic(data.observations, data.actions))
        return (prediction - bank.data["returns"][indices, None]).abs().mean().item()


def warm_critic(model, bank, updates):
    actor_before = frozen_digest(model.actor)
    critic_before = frozen_digest(model.critic)
    mae_before = val_mae(model, bank)
    model.actor.requires_grad_(False)
    try:
        for _ in range(updates):
            indices = bank.indices(bank.warm, 256)
            model.update_critic(bank.sample(indices), bank.data["returns"][indices, None])
    finally:
        model.actor.requires_grad_(True)
    model.critic_target.load_state_dict(model.critic.state_dict())
    actor_after = frozen_digest(model.actor)
    if actor_before != actor_after or critic_before == frozen_digest(model.critic):
        raise RuntimeError("Critic-only warmup changed the wrong network.")
    return {"updates": updates, "actor_before_sha256": actor_before, "actor_after_sha256": actor_after,
            "holdout_return_mae_before": mae_before, "holdout_return_mae_after": val_mae(model, bank)}


def make_worker(index, device, weights):
    torch.set_num_threads(1)
    env = B2LiftEnv(TRAINSEED + index, b2_base(device, weights), privileged=True, worker=index,
                    overlap=weights is not None)
    return Monitor(env)


class Trace(BaseCallback):
    def __init__(self, output):
        super().__init__()
        self.output = output

    def _on_step(self):
        for worker, (done, info) in enumerate(zip(self.locals["dones"], self.locals["infos"], strict=True)):
            if done:
                episode = info["episode"]
                append_csv(self.output / "episodes.csv", dict(
                    timestep=self.num_timesteps, worker=worker, wide=info["wide"], reward=episode["r"],
                    length=episode["l"], initial_sha256=info["initial_sha256"], **diagnostic_row(info)))
        return True

    def _on_rollout_start(self):
        if self.num_timesteps in CHECKPOINTS[:-1]:
            export_actor(self.model.actor, self.output / f"actor_{self.num_timesteps}.pt")
            print(f"Saved updated visual Actor at {self.num_timesteps} steps.", flush=True)


def write_json(path, data):
    temp = path.with_suffix(".partial")
    temp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def train(args):
    offline_meta = json.loads((args.offline / "summary.json").read_text(encoding="utf-8"))
    for field, value in base_metadata(args.base_weights).items():
        if (args.base_weights is not None or field in offline_meta) and offline_meta.get(field) != value:
            raise ValueError("Offline bank and training base controller must match.")
    args.output.mkdir(parents=True, exist_ok=False)
    with np.load(args.offline / "bank.npz") as archive:
        bank = OfflineBank(archive, args.device)
    env = SubprocVecEnv([partial(make_worker, index, args.device, args.base_weights) for index in range(args.workers)],
                        start_method="spawn")
    try:
        before = env.env_method("act_state")
        assert len(set(before)) == 1
        model = build(env, args.device)
        model.offline = bank
        warmup = warm_critic(model, bank, WARM_UPDATES)
        write_json(args.output / "warmup.json", warmup)
        print(json.dumps(warmup), flush=True)
        export_actor(model.actor, args.output / "actor_0.pt")
        start = time.monotonic()
        model.learn(total_timesteps=TRAIN_STEPS, callback=Trace(args.output), log_interval=24)
        export_actor(model.actor, args.output / f"actor_{TRAIN_STEPS}.pt")
        model.save(args.output / "sac_final", exclude=["offline"])
        assert env.env_method("act_state") == before
        write_json(args.output / "training_summary.json", {
            "online_steps": model.num_timesteps, "critic_updates": model._n_updates,
            "actor_updates": model._n_updates // 2, "elapsed_s": time.monotonic() - start,
            "workers": args.workers, "actor_dim": ACTOR_DIM,
            "critic_dim": env.observation_space["critic"].shape[0], "gamma": model.gamma,
            "control_hz": 20, "residual_caps": CAPS.tolist(), "baseline_fraction": ANCHOR_FRACTION,
            "frozen_act_state_sha256": before[0], "warmup": warmup,
            **base_metadata(args.base_weights),
        })
    finally:
        env.close()


def evaluate(args):
    args.output.mkdir(parents=True, exist_ok=False)
    actor = torch.jit.load(str(args.model), map_location=args.device).eval()
    act = b2_base(args.device, args.base_weights)
    with torch.inference_mode():
        for seed in args.seeds:
            env = B2LiftEnv(seed, act, wide=args.wide, overlap=args.base_weights is not None)
            try:
                for episode in range(1, args.episodes + 1):
                    obs, _ = env.reset()
                    while True:
                        residual = actor(torch.from_numpy(obs).unsqueeze(0).to(args.device))[0].cpu().numpy()
                        obs, _, terminated, truncated, info = env.step(residual)
                        if terminated or truncated:
                            break
                    append_csv(args.output / "episodes.csv", dict(
                        seed=seed, episode=episode, wide=int(args.wide), initial_sha256=env.initial,
                        initial_x=env.initial_xy[0], initial_y=env.initial_xy[1], **diagnostic_row(info)))
                    print(f"{seed}/{episode} first={info['first_lift_step']} hold={info['hold_step']}", flush=True)
            finally:
                env.close()


def smoke(args):
    import asymmetric_residual_lift as shared

    act = b2_base(args.device, args.base_weights)
    overlap = args.base_weights is not None
    env = B2LiftEnv(9151, act, wide=True, privileged=True, overlap=overlap)
    try:
        obs, _ = env.reset()
        assert obs["actor"].shape == (400,) and obs["critic"].shape == (61,)
        assert all(np.isfinite(obs[key]).all() for key in BRANCHES)
        raw = env.sim._get_observations(force_update=True)
        env.base_controller.reset()
        original = env._observe(raw)
        env.base_controller.reset()
        forged = dict(raw, cube_pos=np.array([0.5, 0.1, 0.9]), cube_quat=np.array([0., 0., 0., 1.]))
        altered = env._observe(forged)
        np.testing.assert_array_equal(original["actor"], altered["actor"])
        assert not np.array_equal(original["critic"], altered["critic"])
        model = build(env, args.device)
        with torch.no_grad():
            model.actor.mu.weight.normal_(std=0.04)
            inputs = {key: torch.as_tensor(obs[key], device=args.device)[None] for key in BRANCHES}
            delta = model.actor(inputs, deterministic=True)
            different_physics = dict(inputs, critic=inputs["critic"] + 10)
            torch.testing.assert_close(model.actor(different_physics, deterministic=True), delta, rtol=0, atol=0)
            different_image = dict(inputs, actor=inputs["actor"] + 10)
            q = model.critic(inputs, delta)
            for expected, actual in zip(q, model.critic(different_image, delta), strict=True):
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            assert not torch.equal(q[0], model.critic(different_physics, delta)[0])
            torch.testing.assert_close(export_actor(model.actor)(inputs["actor"].cpu()), delta.cpu())
        zero_actor_output(model)
        actor = export_actor(model.actor)
        zero = np.zeros(len(CAPS), dtype=np.float32)
        assert np.array_equal(actor(inputs["actor"].cpu())[0].numpy(), zero)
        at_limit = bounded_action(np.zeros(7, dtype=np.float32), np.ones_like(zero))
        np.testing.assert_array_equal(at_limit[:6], CAPS)
        assert at_limit[6] == 0

        env.reset()
        env.steps = EPISODE_LIMIT - 1
        next_obs, reward, ended, truncated, info = env.step(zero)
        assert ended and not truncated and info["timeout_failure"] and info["hold_step"] is None
        model.replay_buffer.add({key: obs[key][None] for key in BRANCHES},
                                {key: next_obs[key][None] for key in BRANCHES}, zero[None],
                                np.array([reward]), np.array([True]), [{"TimeLimit.truncated": truncated}])
        sampled = model.replay_buffer.sample(1)
        assert sampled.dones.item() == 1 and (sampled.rewards + (1 - sampled.dones) * 100).item() == sampled.rewards.item()
        hold = reward_parts(0, True, 1, 1, True, True, False, False, zero, zero)
        rest = reward_parts(0, False, 0, 0, False, False, False, False, zero, zero)
        shifted = reward_parts(0, False, 0, 0, False, False, False, True, np.ones_like(zero), zero)
        assert rest["lift_progress"] == 0 and hold["hold"] == 5.5
        assert shifted["shift"] == -0.25 and np.isclose(shifted["slew"], -0.6)
        records = {key: np.repeat(obs[key][None], 3, axis=0) for key in BRANCHES}
        archive = dict(records, **{f"next_{key}": value for key, value in records.items()},
                       delta=np.zeros((3, 6), np.float32), reward=np.ones(3, np.float32),
                       done=np.ones(3, np.float32), returns=np.ones(3, np.float32),
                       explore=np.zeros(3, bool), success=np.ones(3, bool), validation=np.array([False, False, True]))
        warm_critic(model, OfflineBank(archive, args.device), 3)
    finally:
        env.close()

    baseline = make_scene(9152)
    evaluation = B2LiftEnv(9152, act, wide=True, overlap=overlap)
    try:
        initial = reset_scene(baseline, 9152, 1, True)
        digest = state_hash(baseline)
        controller = TemporalEnsemble(act) if overlap else act
        expected, actions, _ = run_policy(baseline, controller, initial)
        with patch.object(shared, "capture", wraps=shared.capture) as render:
            obs, _ = evaluation.reset()
            assert evaluation.initial == digest
            for action in actions:
                np.testing.assert_allclose(evaluation.base_action, action, atol=1e-6, rtol=0)
                residual = actor(torch.from_numpy(obs)[None])[0].numpy()
                obs, _, terminated, truncated, result = evaluation.step(residual)
            assert render.call_count == len(actions) + 1
            if overlap:
                assert controller.replans == (len(actions) + 9) // 10
                assert controller.blends == max(0, len(actions) - 10)
        assert terminated and not truncated
        for key, value in expected.items():
            if isinstance(value, float):
                np.testing.assert_allclose(value, result[key], atol=1e-6, rtol=0)
            else:
                assert value == result[key]
        print(f"PASS: finite-horizon target, pose caps, Critic-only warmup, Actor isolation, and "
              f"{len(actions)} zero-residual actions at 20 Hz.", flush=True)
    finally:
        baseline.close()
        evaluation.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("smoke", "collect", "train", "evaluate"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--workers", type=int, default=8, choices=(2, 4, 8))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--offline", type=Path)
    parser.add_argument("--base-weights", type=Path, help="Use the locked recommended ACT with 20/10 fusion")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--episodes", type=int, default=25)
    parser.add_argument("--wide", action="store_true")
    args = parser.parse_args()
    if args.mode != "smoke" and args.output is None:
        parser.error("--output is required")
    if args.mode == "train" and args.offline is None:
        parser.error("--offline is required for training")
    if args.mode == "evaluate" and (not args.seeds or args.model is None or args.episodes < 1):
        parser.error("evaluation requires a model, seeds and a positive episode count")
    if args.base_weights is not None and sha256(args.base_weights) != RECOMMENDED_HASH:
        parser.error("--base-weights must match the locked recommended checkpoint")
    {"smoke": smoke, "collect": collect, "train": train, "evaluate": evaluate}[args.mode](args)


if __name__ == "__main__":
    main()
