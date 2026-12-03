"""Replay the Isaac Lab Franka Panda Push-T demonstrations in our MuJoCo scene."""

import argparse
import hashlib
import io
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np

from environment import DATA_ROOT, PANDA_SOURCE, use_source
from retarget import record_replay, rotation


SOURCE_DATASET = "Hemoritris/PushT-with-Franka-Panda"
SOURCE_REVISION = "99b4ce4e0a55e46f12a2acac5780e7857235f419"
SOURCE_SHA256 = "3e9dc02f654eca71b33cbbabdf3df5a85c3e3924fca5cf897b5fa2caccced29d"
SOURCE_URL = (f"https://raw.githubusercontent.com/{SOURCE_DATASET}/{SOURCE_REVISION}"
              "/demonstrations/push_t_demos.npz")
SOURCE_FILE = DATA_ROOT / "isaac_lab_original" / "push_t_demos.npz"
SOURCE_FPS = 60
SOURCE_GOAL_XY = np.array([0.45, 0.0])
SOURCE_GOAL_YAW = np.pi / 2
SOURCE_CENTROID = np.array([0.002509151, 0.010131775])
SOURCE_BAR_LENGTH = 0.12
SOURCE_STEM_LENGTH = 0.06


def check_source(payload):
    if hashlib.sha256(payload).hexdigest() != SOURCE_SHA256:
        raise ValueError("NPZ checksum does not match the pinned Isaac Lab demonstration file")


def download(path):
    if path.exists():
        check_source(path.read_bytes())
    else:
        with urlopen(SOURCE_URL, timeout=30) as response:
            payload = response.read()
        check_source(payload)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
    print(f"Verified {path}")


def read_episodes(path):
    payload = path.read_bytes()
    check_source(payload)
    with np.load(io.BytesIO(payload), allow_pickle=False) as data:
        states = data["states"]
        lengths = data["traj_lengths"]
    if states.shape != (lengths.sum(), 8) or np.any(lengths < 2) or not np.isfinite(states).all():
        raise ValueError("Malformed Isaac Lab states or trajectory boundaries")
    return np.split(states, np.cumsum(lengths)[:-1])


def replay(args, episodes):
    use_source(args.source)
    from pusht.env import PushTEnv
    from pusht.recorder import EpisodeRecorder

    env = PushTEnv()
    boundary = source_boundary()
    stop = None if args.limit is None else args.start + args.limit
    selected = episodes[args.start:stop]
    if not selected:
        raise ValueError(f"No source episodes at offset {args.start}")
    args.output.mkdir(parents=True, exist_ok=False)
    recorder = EpisodeRecorder(env, args.output)
    saved = 0
    with (args.output / "replays.jsonl").open("w", encoding="utf-8") as log:
        for i, states in enumerate(selected, start=args.start):
            mapped = map_episode(states.astype(float), env, boundary)
            if mapped is None:
                result = {"success": False, "reason": "no_near_goal_pose"}
            else:
                tip, block = mapped
                result = record_replay(
                    env, recorder, tip, block, SOURCE_FPS, note="Retargeted Isaac Lab Panda Push-T replay",
                    source_dataset=SOURCE_DATASET, source_mode="keyboard_teleop",
                    source_episode_id=i, source_revision=SOURCE_REVISION,
                )
            saved += result["success"]
            log.write(json.dumps({"source_episode_id": i, "source_revision": SOURCE_REVISION, **result}) + "\n")
            log.flush()
            if result["success"] or (i - args.start + 1) % 25 == 0:
                print(f"Episode {i}: {saved}/{i - args.start + 1} saved", flush=True)
    print(f"Saved {saved}/{len(selected)} successful {env.control_hz:g} Hz replays to {args.output}")


def source_boundary():
    from shapely.geometry import Polygon

    # Project the source mesh onto the table about its planar centroid.
    return Polygon([(-0.06, 0), (-0.06, 0.03), (0.06, 0.03), (0.06, 0),
                    (0.015, 0), (0.015, -0.06), (-0.015, -0.06), (-0.015, 0)]).boundary


def map_episode(states, env, boundary):
    from pusht.geometry import yaw_from_quat
    from shapely import get_coordinates, line_interpolate_point, line_locate_point, points

    # The collector saves an observation before each step and can include partial episodes.
    yaw = np.array([yaw_from_quat(q) for q in states[:, 2:6]])
    near_goal = (np.linalg.norm(states[:, :2] - SOURCE_GOAL_XY, axis=1) < 0.025) & (
        np.abs(yaw - SOURCE_GOAL_YAW) < 0.09
    )
    finish = np.flatnonzero(near_goal)
    if not len(finish) or finish[-1] < 2:
        return None
    states, yaw = states[:finish[-1] + 1], yaw[:finish[-1] + 1]
    block = states[:, :2] + np.array([rotation(angle) @ SOURCE_CENTROID for angle in yaw])
    turn = env.target_pose[2] - yaw[-1]
    scale = env.shape.bar_length / SOURCE_BAR_LENGTH
    block_xy = env.target_pose[:2] + scale * (block - block[-1]) @ rotation(turn).T
    block_pose = np.r_[block_xy[0], yaw[0] + turn]

    # Move each near-contact point to the corresponding face of the longer local T.
    rel = np.array([rotation(angle).T @ delta for angle, delta in zip(yaw, states[:, 6:8] - block)])
    closest = get_coordinates(line_interpolate_point(boundary, line_locate_point(boundary, points(rel))))
    outward = rel - closest
    gap = np.linalg.norm(outward, axis=1)
    closest[:, 0] *= scale
    seam = env.shape.stem_length - env.shape.centroid_offset
    y = closest[:, 1]
    closest[:, 1] = np.where(y >= 0, y * scale, y * env.shape.stem_length / SOURCE_STEM_LENGTH) + seam

    # The source gripper contacts the T farther from its origin than our round stick tip does.
    offset = 0.022 * np.clip((0.08 - gap) / 0.04, 0, 1)
    adjusted = np.maximum(0.003, gap * scale - offset) / np.maximum(gap, 1e-6)
    blend = np.clip((0.18 - gap) / 0.08, 0, 1)[:, None]
    tip_rel = blend * (closest + outward * adjusted[:, None]) + (1 - blend) * scale * rel
    tip = block_xy + np.array([rotation(angle + turn) @ p for angle, p in zip(yaw, tip_rel)])
    return tip, block_pose


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=SOURCE_FILE)
    parser.add_argument("--source", type=Path, default=PANDA_SOURCE)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--download", action="store_true", help="Fetch the pinned source NPZ and verify its hash")
    mode.add_argument("--inspect", action="store_true", help="List source episode and frame counts")
    mode.add_argument("--output", type=Path, help="Write accepted HDF5 replays in a new directory")
    parser.add_argument("--start", type=int, default=0, help="First source episode index")
    parser.add_argument("--limit", type=int, help="Maximum number of episodes to attempt")
    args = parser.parse_args()
    if args.start < 0 or (args.limit is not None and args.limit < 1):
        parser.error("--start must be non-negative and --limit must be positive")
    try:
        if args.download:
            download(args.input)
        else:
            episodes = read_episodes(args.input)
            if args.inspect:
                print(f"{len(episodes)} trajectories, {sum(map(len, episodes))} frames at {SOURCE_FPS} Hz")
            else:
                replay(args, episodes)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
