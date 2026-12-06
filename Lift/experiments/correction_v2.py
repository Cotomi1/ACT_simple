"""Collect phase-triggered Lift corrections with a human-speed-calibrated expert."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from correction import (
    ACTION_STEPS, DEFAULT_CHECKPOINT, EPISODE_LIMIT, HOLD_STEPS, capture,
    controller_action, make_scene, reset_scene, run_policy, state_hash,
)
from diagnose_correction import load_trace_observer
from infer import load_policy


CONTACT_WAIT = 10
SHIFT_MM = 15
STABLE_STEPS = 3
STALL_WINDOW = 14
QUADRANTS = {"NE": (1, 1), "NW": (-1, 1), "SW": (-1, -1), "SE": (1, -1)}


class Trigger:
    def __init__(self, env, obs):
        self.env = env
        self.trace, self.observe = load_trace_observer(env, obs)
        self.event = None
        self.first_contact = None
        self.last_stable = None
        self.first_close_near = None
        self.pad_streak = 0

    def __call__(self, step, obs, action, reward, consecutive):
        self.observe(step, obs, action, reward, consecutive)
        row = self.trace[-1]
        if row["left_contact"] or row["right_contact"]:
            self.first_contact = self.first_contact or step
        self.pad_streak = self.pad_streak + 1 if row["both_pads"] else 0
        if self.pad_streak >= STABLE_STEPS:
            self.last_stable = step
        if row["near"] and row["grasp_command"] > 0 and self.first_close_near is None:
            self.first_close_near = (step, row["eef_z_mm"])
        if self.event or reward > 0 or self.pad_streak >= STABLE_STEPS:
            return

        reason = None
        if self.first_contact and row["cube_xy_shift_mm"] >= SHIFT_MM:
            reason = "cube_shift"
        elif self.first_close_near and row["grasp_command"] > 0:
            close, height = self.first_close_near
            if step - close <= 30 and row["eef_z_mm"] - height >= 25:
                reason = "empty_lift"
        if reason is None and self.first_contact:
            if step - (self.last_stable or self.first_contact) >= CONTACT_WAIT:
                reason = "contact_without_grasp"
        if reason is None and step >= 40:
            recent = self.trace[-STALL_WINDOW:]
            eef = np.array([[r["eef_x_mm"], r["eef_y_mm"], r["eef_z_mm"]] for r in recent])
            cube = np.array([[r["cube_x_mm"], r["cube_y_mm"]] for r in recent])
            if np.linalg.norm(np.ptp(eef, axis=0)) < 7 and np.linalg.norm(np.ptp(cube, axis=0)) < 3:
                reason = "stall"
        if reason:
            self.event = dict(reason=reason, step=step, initial_phase_hash=state_hash(self.env),
                              first_contact_step=self.first_contact, eef_xy_gap_mm=row["eef_xy_gap_mm"],
                              cube_xy_shift_mm=row["cube_xy_shift_mm"], pad_streak=self.pad_streak)


def limit_norm(vector, bound):
    return vector * min(1.0, bound / max(np.linalg.norm(vector), 1e-9))


def yaw_from_quat(quat):
    rotation = Rotation.from_quat(quat)
    direction = rotation.apply([1, 0, 0])
    if np.linalg.norm(direction[:2]) < 0.5:
        direction = rotation.apply([0, 1, 0])
        return np.arctan2(direction[1], direction[0]) - np.pi / 2
    return np.arctan2(direction[1], direction[0])


class SoftExpert:
    def __init__(self, initial, calibration):
        self.reference_yaw = yaw_from_quat(initial["robot0_eef_quat"])
        self.limits = calibration["phase_statistics"]
        self.phase = "release"
        self.phase_ticks = 0
        self.release_target = None
        self.grasp_target = None
        self.grasp_yaw = None
        self.previous = np.zeros(3)
        self.retries = 0

    def enter(self, phase):
        self.phase = phase
        self.phase_ticks = 0

    def action(self, obs):
        eef = obs["robot0_eef_pos"]
        cube = obs["cube_pos"]
        yaw = yaw_from_quat(obs["cube_quat"])
        yaw += np.pi / 2 * np.round((self.reference_yaw - yaw) / (np.pi / 2))
        if self.phase == "release":
            if self.release_target is None:
                self.release_target = eef + [0, 0, 0.032]
                self.release_target[2] = max(self.release_target[2], cube[2] + 0.033)
            if self.phase_ticks >= 7 and eef[2] >= self.release_target[2] - 0.010:
                self.enter("align")
            else:
                return self.command(obs, self.release_target, self.reference_yaw, False, "approach")
        if self.phase == "align":
            target = cube + [0, 0, 0.086]
            delta_yaw = (yaw - yaw_from_quat(obs["robot0_eef_quat"]) + np.pi) % (2 * np.pi) - np.pi
            if np.linalg.norm(target - eef) < 0.013 and abs(delta_yaw) < 0.12:
                self.enter("descend")
            else:
                return self.command(obs, target, yaw, False, "approach")
        if self.phase == "descend":
            target = cube + [0, 0, 0.003]
            if np.linalg.norm(target - eef) < 0.009:
                self.grasp_target, self.grasp_yaw = target.copy(), yaw
                self.enter("grip")
            else:
                return self.command(obs, target, yaw, False, "descend")
        if self.phase == "grip":
            if self.phase_ticks < 10:
                return self.command(obs, self.grasp_target, self.grasp_yaw, True, "grip")
            self.enter("lift")

        target = self.grasp_target + [0, 0, 0.090]
        if self.phase == "lift" and np.linalg.norm(target - eef) < 0.013:
            self.enter("hold")
        if self.phase == "hold" and self.phase_ticks >= 8 and cube[2] < self.grasp_target[2] + 0.010:
            if self.retries == 0:
                self.retries += 1
                self.release_target = None
                self.enter("release")
                return self.action(obs)
        return self.command(obs, target, self.grasp_yaw, True, "approach")

    def command(self, obs, target, yaw, close, speed_phase):
        self.phase_ticks += 1
        measured = self.limits[speed_phase]
        # Convert world-delta commands to the recorded OSC action scale.
        desired = limit_norm((target - obs["robot0_eef_pos"]) * 24, measured["translation_action_norm"]["p75"])
        slew = max(0.04, measured["translation_action_slew"]["p75"])
        xyz = self.previous + limit_norm(0.65 * (desired - self.previous), slew)
        xyz = limit_norm(xyz, measured["translation_action_norm"]["p75"])
        self.previous = xyz
        target_rotation = Rotation.from_euler("z", yaw) * Rotation.from_rotvec([np.pi, 0, 0])
        actual = Rotation.from_quat(obs["robot0_eef_quat"])
        rotation = (target_rotation * actual.inv()).as_rotvec() / 0.5
        rotation_cap = measured["rotation_action_norm"]["p75"]
        return np.asarray([*xyz, *limit_norm(rotation, rotation_cap), 1 if close else -1], dtype=np.float32)


def expert_rollout(env, obs, initial, calibration, budget, record=True):
    expert = SoftExpert(initial, calibration)
    telemetry = []
    frames = []
    hold_streak = 0
    for step in range(1, budget + 1):
        action = expert.action(obs)
        eef_before = obs["robot0_eef_pos"].copy()
        if record:
            frames.append({**capture(env, obs), "action": action.copy()})
        obs, reward, _, _ = env.step(controller_action(env, action))
        telemetry.append(dict(step=step, phase=expert.phase,
                              eef_speed_mm_s=float(np.linalg.norm(obs["robot0_eef_pos"] - eef_before) * 20000),
                              translation_action_norm=float(np.linalg.norm(action[:3])),
                              rotation_action_norm=float(np.linalg.norm(action[3:6])),
                              success_sample=int(reward > 0)))
        hold_streak = hold_streak + 1 if expert.phase == "hold" and reward > 0 else 0
        if hold_streak >= HOLD_STEPS:
            return frames, telemetry, True
    return frames, telemetry, False


def quadrant_reset(env, seed, episode, quadrant):
    obs = reset_scene(env, seed, episode, wide=True)
    joint = env.cube.joints[0]
    position = env.sim.data.get_joint_qpos(joint).copy()
    position[:2] = abs(position[:2]) * QUADRANTS[quadrant]
    env.sim.data.set_joint_qpos(joint, position)
    env.sim.forward()
    return env._get_observations(force_update=True)


def append_csv(path, rows):
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        if new:
            writer.writeheader()
        writer.writerows(rows)


def collect(args, calibration):
    output = args.output
    (output / "corrections").mkdir(parents=True, exist_ok=False)
    policy = load_policy(DEFAULT_CHECKPOINT, args.device)
    policy.config.n_action_steps = ACTION_STEPS
    accepted = 0
    for seed in args.seeds:
        env, replay = make_scene(seed), make_scene(seed)
        try:
            for episode in range(1, args.episodes + 1):
                initial = quadrant_reset(env, seed, episode, args.quadrant)
                reference = {"robot0_eef_quat": initial["robot0_eef_quat"].copy()}
                initial_xy = initial["cube_pos"][:2].copy()
                initial_hash = state_hash(env)
                replay_obs = quadrant_reset(replay, seed, episode, args.quadrant)
                if initial_hash != state_hash(replay):
                    raise RuntimeError(f"Initial state mismatch at {seed}/{episode}")
                monitor = Trigger(env, initial)
                result, actions, _ = run_policy(env, policy, initial, observe=monitor)
                event = monitor.event
                correction, expert_steps, last_phase = "", None, None
                if event and result["hold_step"] is None:
                    for action in actions[:event["step"]]:
                        replay_obs, _, _, _ = replay.step(controller_action(replay, action))
                    if state_hash(replay) != event["initial_phase_hash"]:
                        raise RuntimeError(f"Takeover state mismatch at {seed}/{episode}")
                    frames, telemetry, success = expert_rollout(
                        replay, replay_obs, reference, calibration, EPISODE_LIMIT - event["step"]
                    )
                    last_phase = telemetry[-1]["phase"] if telemetry else None
                    if success:
                        correction = f"seed{seed}_episode{episode}.npz"
                        arrays = {key: np.stack([frame[key] for frame in frames]) for key in frames[0]}
                        np.savez_compressed(output / "corrections" / correction, **arrays)
                        expert_steps = len(frames)
                        append_csv(output / "expert_speed.csv", [dict(seed=seed, episode=episode, **r)
                                                                 for r in telemetry])
                        accepted += 1
                row = dict(seed=seed, episode=episode, quadrant=args.quadrant, wide=1,
                           initial_sha256=initial_hash,
                           initial_x=initial_xy[0], initial_y=initial_xy[1],
                           **result, takeover_step=event["step"] if event else None,
                           trigger_reason=event["reason"] if event else None,
                           trigger_first_contact_step=event["first_contact_step"] if event else None,
                           trigger_cube_shift_mm=event["cube_xy_shift_mm"] if event else None,
                           trigger_state_sha256=event["initial_phase_hash"] if event else None,
                           expert_steps=expert_steps, expert_final_phase=last_phase, correction=correction)
                append_csv(output / "episodes.csv", [row])
                print(f"{args.quadrant} {seed}/{episode} hold={result['hold_step']} "
                      f"trigger={event and event['reason']}@{event and event['step']} "
                      f"expert={expert_steps or last_phase}  saved={accepted}", flush=True)
                if accepted >= args.target:
                    return
        finally:
            env.close()
            replay.close()
    raise RuntimeError(f"{args.quadrant}: only collected {accepted}/{args.target} corrections")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--quadrant", choices=QUADRANTS, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--episodes", type=int, default=40)
    parser.add_argument("--target", type=int, default=12)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--probe", action="store_true")
    args = parser.parse_args()
    calibration = json.loads(args.calibration.read_text(encoding="utf-8"))
    if args.probe:
        env = make_scene(args.seeds[0])
        try:
            for episode in range(1, args.episodes + 1):
                obs = quadrant_reset(env, args.seeds[0], episode, args.quadrant)
                _, telemetry, success = expert_rollout(env, obs, obs, calibration, 160, record=False)
                print(f"Probe {args.quadrant}/{episode} success={success} "
                      f"steps={len(telemetry)} phase={telemetry[-1]['phase']}")
                if not success:
                    raise RuntimeError("Calibrated expert failed the isolated probe.")
        finally:
            env.close()
    elif args.output is None:
        parser.error("--output is required for collection")
    else:
        collect(args, calibration)


if __name__ == "__main__":
    main()
