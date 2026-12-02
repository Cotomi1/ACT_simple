"""Replay official ManiSkill PushT-v1 paths in the project's MuJoCo scene."""

import argparse
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from data import ROOT
from environment import use_source


ARCHIVE = ROOT / "data" / "maniskill" / "PushT-v1.zip"
SOURCE_DATASET = "ManiSkill/PushT-v1"
SOURCE_FPS = 20
SOURCE_T = np.array([0.20, 0.05, 0.15, 0.05])
MODES = ("pd_ee_delta_pos", "pd_ee_delta_pose", "pd_joint_delta_pos")


def member_prefix(mode):
    return f"PushT-v1/rl/trajectory.none.{mode}.physx_cuda"


def read_catalog(archive, mode):
    catalog = json.loads(archive.read(member_prefix(mode) + ".json"))
    settings = catalog["env_info"]
    if settings["env_id"] != "PushT-v1" or settings["env_kwargs"]["control_mode"] != mode:
        raise ValueError("Expected the official PushT-v1 demonstration archive")
    return catalog["episodes"]


def rotation(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s], [s, c]])


def tip_positions(states, env, fk_data):
    import mujoco

    root = env.model.body("link0").id
    tips = np.empty((len(states), 3))
    for state, tip in zip(states, tips, strict=True):
        # ManiSkill saves root pose, root velocity, seven joint positions, joint velocity.
        fk_data.qpos[env.ctrl.qadr] = state[13:20]
        mujoco.mj_kinematics(env.model, fk_data)
        local = fk_data.xmat[root].reshape(3, 3).T @ (fk_data.site_xpos[env.tip_id] - fk_data.xpos[root])
        mujoco.mju_rotVecQuat(tip, local, state[3:7])
        tip += state[:3]
    return tips[:, :2]


def block_centroid(state, yaw):
    # Source box centres are y=-0.0375 (bar) and y=0.0625 (stem), about the actor origin.
    bar_area = SOURCE_T[0] * SOURCE_T[1]
    stem_area = SOURCE_T[2] * SOURCE_T[3]
    offset = 0.10 * stem_area / (bar_area + stem_area) - 0.0375
    return state[:2] + offset * rotation(yaw)[:, 1]


def map_episode(group, env, fk_data, scale):
    from pusht.geometry import yaw_from_quat

    states = group["env_states"]
    panda = states["articulations/panda_stick"][:]
    if panda.shape != (len(group["actions"]) + 1, 27) or len(panda) < 2:
        raise ValueError(f"Invalid Panda state shape in {group.name}: {panda.shape}")
    tip = tip_positions(panda, env, fk_data)
    init = states["actors/Tee"][0]
    goal = states["actors/goal_Tee"][0]
    init_yaw = yaw_from_quat(init[3:7])
    goal_yaw = yaw_from_quat(goal[3:7])
    goal_xy = block_centroid(goal, goal_yaw)
    # The source T stem points along +Y, the local MuJoCo T stem along -Y.
    transform = scale * rotation(env.target_pose[2] + np.pi - goal_yaw)
    block_xy = transform @ (block_centroid(init, init_yaw) - goal_xy) + env.target_pose[:2]
    block_pose = np.r_[block_xy, init_yaw - goal_yaw + env.target_pose[2]]
    return (tip - goal_xy) @ transform.T + env.target_pose[:2], block_pose


def command_path(tip, env):
    bounded = np.clip(tip, env.ctrl.ws_lo, env.ctrl.ws_hi)
    distance = np.linalg.norm(np.diff(bounded, axis=0), axis=1)
    # Lengthen fast segments to respect the existing MuJoCo controller's speed limit.
    duration = np.maximum(1 / SOURCE_FPS, distance / (env.ctrl.max_step * env.control_hz))
    source_times = np.r_[0.0, np.cumsum(duration)]
    count = int(np.ceil(source_times[-1] * env.control_hz))
    ticks = np.minimum(np.arange(1, count + 1) / env.control_hz, source_times[-1])
    targets = np.column_stack([np.interp(ticks, source_times, axis) for axis in bounded.T])
    return bounded[0], np.concatenate((targets, np.repeat(targets[-1:], env.hold_steps, axis=0)))


def verify_action_replay(env, state, initial_target, actions):
    from pusht.env import PushTEnv

    check = PushTEnv(
        scene_cfg=env.scene_cfg, collect_cfg=env.collect_cfg, xml=env.xml, model=env.model,
    )
    check.set_state(state, cmd_xy=initial_target)
    peak = check.observe()["coverage"]
    # Match the float32 absolute XY targets written by data.py at the native 50 Hz.
    for action in np.asarray(actions, dtype=np.float32):
        obs = check.step(action)
        peak = max(peak, obs["coverage"])
    return {"success": obs["success"], "peak_coverage": peak, "final_coverage": obs["coverage"]}


def record_replay(env, recorder, tip, block_pose, episode, mode):
    initial_tip, commands = command_path(tip, env)
    obs = env.reset(block_pose=block_pose, tip_xy=initial_tip)
    peak = obs["coverage"]
    if peak >= env.success_cov:
        return {"success": False, "reason": "initially_solved", "peak_coverage": peak, "final_coverage": peak}
    recorder.start(
        episode["episode_seed"], obs["block_pose"], obs["tip_xy"],
        source_dataset=SOURCE_DATASET, source_mode=mode, source_episode_id=episode["episode_id"],
    )
    for command in commands:
        state, before = env.get_state(), obs
        obs = env.step(command)
        recorder.record(state, before, command, mouse_down=False)
        peak = max(peak, obs["coverage"])
        if obs["success"]:
            break
    result = {"success": obs["success"], "peak_coverage": peak, "final_coverage": obs["coverage"]}
    if obs["success"]:
        verified = verify_action_replay(env, recorder.buf["state"][0], recorder.meta["init_cmd_xy"],
                                        recorder.buf["action_xy"])
        result["action_replay"] = verified
        if verified["success"]:
            result["file"] = recorder.save(True, note="Retargeted ManiSkill PushT-v1 replay").name
            return result
        result.update(success=False, reason="float32_action_replay_failed")
    recorder.discard()
    return result


def adapt(args):
    use_source(args.source)
    import h5py
    import mujoco

    from pusht.env import PushTEnv
    from pusht.recorder import EpisodeRecorder

    env = PushTEnv()
    dims = np.array([env.shape.bar_length, env.shape.bar_width, env.shape.stem_length, env.shape.stem_width])
    scale = dims[0] / SOURCE_T[0]
    if not np.allclose(dims, scale * SOURCE_T):
        raise ValueError("The target T must have the same planar proportions as ManiSkill PushT-v1")
    fk_data = mujoco.MjData(env.model)

    with ZipFile(args.archive) as archive:
        catalog = read_catalog(archive, args.mode)
        stop = None if args.limit is None else args.start + args.limit
        selected = catalog[args.start:stop]
        if not selected:
            raise ValueError(f"No source episodes at offset {args.start}")
        args.output.mkdir(parents=True, exist_ok=False)
        recorder = EpisodeRecorder(env, args.output)
        manifest = args.output / "replays.jsonl"
        saved = 0
        with h5py.File(io.BytesIO(archive.read(member_prefix(args.mode) + ".h5"))) as raw, manifest.open(
            "w", encoding="utf-8"
        ) as log:
            for index, episode in enumerate(selected, start=args.start):
                episode_id = episode["episode_id"]
                group = raw[f"traj_{episode_id}"]
                if not episode["success"] or not group["success"][-1]:
                    raise ValueError(f"Unexpected failed source episode {episode_id} in official archive")
                tip, block_pose = map_episode(group, env, fk_data, scale)
                result = record_replay(env, recorder, tip, block_pose, episode, args.mode)
                saved += result["success"]
                log.write(json.dumps({
                    "source_mode": args.mode, "source_offset": index,
                    "source_episode_id": episode_id, "seed": episode["episode_seed"], **result,
                }) + "\n")
                log.flush()
                if result["success"] or (index - args.start + 1) % 25 == 0:
                    print(f"Episode {episode_id}: peak {result['peak_coverage']:.1%}; "
                          f"{saved} saved after {index - args.start + 1} attempts", flush=True)
        print(f"Saved {saved}/{len(selected)} successful {env.control_hz:g} Hz replays to {args.output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--source", type=Path, default=ROOT / "Panda-MuJoCo-PushT")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--inspect", action="store_true", help="List modes in the downloaded archive")
    mode.add_argument("--output", type=Path, help="A new raw replay directory")
    parser.add_argument("--mode", choices=MODES, default=MODES[0], help="ManiSkill control mode to read")
    parser.add_argument("--start", type=int, default=0, help="Offset in the selected mode's episode list")
    parser.add_argument("--limit", type=int, help="Max source episodes to attempt")
    args = parser.parse_args()
    if args.start < 0 or (args.limit is not None and args.limit < 1):
        parser.error("--start must be non-negative and --limit must be positive")
    try:
        if args.inspect:
            with ZipFile(args.archive) as archive:
                for control_mode in MODES:
                    episodes = read_catalog(archive, control_mode)
                    print(f"{control_mode}: {len(episodes)} episodes, "
                          f"{sum(e['elapsed_steps'] for e in episodes)} source steps")
        else:
            adapt(args)
    except (ValueError, OSError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
