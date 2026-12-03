"""Import yueduduo's Isaac Lab Panda Push-T recordings into the local MuJoCo scene."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import partial
import hashlib
import json
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np

from environment import DATA_ROOT, PANDA_SOURCE, use_source
from repair_demos import RepairCase, replan, select_layouts, source_waypoint
from repair_motion import PushPlanner, wrap
from retarget import record_replay, rotation


SOURCE_DATASET = "yueduduo/isaac_pusht"
SOURCE_REVISION = "5c8dd32f9841acc266121b6fb2d726940d0ebdf5"
SOURCE_URL = f"https://modelscope.cn/datasets/{SOURCE_DATASET}/resolve/{SOURCE_REVISION}"
SOURCE_TREE = f"https://modelscope.cn/api/v1/datasets/{SOURCE_DATASET}/repo/tree"
SOURCE_ROOT = DATA_ROOT / "yueduduo_isaac_original"
SOURCE_BAR_LENGTH = 0.20
SOURCE_FPS = 25


def open_source(url):
    return urlopen(Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=60)


def source_files(folder):
    params = urlencode({"Revision": SOURCE_REVISION, "Root": folder})
    with open_source(f"{SOURCE_TREE}?{params}") as response:
        entries = json.load(response)["Data"]["Files"]
    for entry in entries:
        if entry["Type"] == "tree":
            yield from source_files(entry["Path"])
        else:
            yield entry


def verify_file(path, entry):
    if path.stat().st_size != entry["Size"]:
        return False
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest() == entry["Sha256"]


def download_file(path, entry):
    if path.is_file() and verify_file(path, entry):
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".part")
    for attempt in range(3):
        try:
            with open_source(f"{SOURCE_URL}/{entry['Path']}") as response, partial.open("wb") as stream:
                for chunk in iter(lambda: response.read(1024 * 1024), b""):
                    stream.write(chunk)
            if not verify_file(partial, entry):
                raise OSError(f"Size or SHA-256 mismatch for {entry['Path']}")
        except OSError as exc:
            if attempt == 2:
                raise
            print(f"Retrying {entry['Path']}: {exc}", flush=True)
        else:
            partial.replace(path)
            print(f"Verified {entry['Path']}", flush=True)
            return


def download(destination, workers):
    entries = list(source_files("isaac_pusht"))
    if not entries:
        raise ValueError("No dataset files found at the pinned ModelScope revision")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(lambda entry: download_file(destination / entry["Path"], entry), entries))
    print(f"Verified {len(entries)} source files in {destination}", flush=True)


def read_episodes(root):
    import pyarrow.parquet as parquet

    root = root / "isaac_pusht"
    info = json.loads((root / "meta" / "info.json").read_text(encoding="utf-8"))
    columns = ["episode_index", "frame_index", "observation.state", "action"]
    shards = sorted(root.glob("data/chunk-*/file-*.parquet"))
    if not shards or info["fps"] != SOURCE_FPS:
        raise ValueError("Expected the downloaded 25 Hz LeRobot dataset")
    rows = {name: [] for name in columns}
    for path in shards:
        for name, values in zip(columns, parquet.ParquetFile(path).read(columns=columns).columns, strict=True):
            rows[name].extend(values.to_pylist())
    index, frame, state, action = (np.asarray(rows[name]) for name in columns)
    count = info["total_frames"]
    if state.shape != (count, 21) or action.shape != (count, 8):
        raise ValueError("Downloaded frames or feature dimensions do not match the source metadata")
    order = np.lexsort((frame, index))
    index, frame, state, action = (column[order] for column in (index, frame, state, action))
    ids, offsets, lengths = np.unique(index, return_index=True, return_counts=True)
    if not np.array_equal(ids, np.arange(info["total_episodes"])) or min(lengths) < 2:
        raise ValueError("Invalid source episode boundaries")
    episodes = []
    for episode, start, length in zip(ids, offsets, lengths, strict=True):
        end = start + length
        if not np.array_equal(frame[start:end], np.arange(length)):
            raise ValueError(f"Missing or duplicate source frames in episode {episode}")
        episodes.append((int(episode), state[start:end], action[start:end]))
    return episodes


def map_episode(env, state, action):
    from pusht.geometry import yaw_from_quat

    goal_yaw = yaw_from_quat(state[0, 17:21])
    # The Isaac reward geometry has the stem along +y. Our T frame has the stem along -y.
    turn = env.target_pose[2] - goal_yaw - np.pi
    basis = rotation(turn).T * (env.shape.bar_length / SOURCE_BAR_LENGTH)
    goal_xy = state[0, 14:16]
    object_xy = env.target_pose[:2] + (state[:, 7:9] - goal_xy) @ basis
    yaw = np.array([yaw_from_quat(q) for q in state[:, 10:14]])
    motion = np.c_[object_xy, wrap(yaw - goal_yaw + env.target_pose[2])]
    commands = np.vstack((state[0, :2], action[:, :2]))
    return env.target_pose[:2] + (commands - goal_xy) @ basis, motion


def adapt_episode(env, planner, recorder, inner, source_episode):
    from pusht.geometry import coverage
    from shapely.geometry import Point

    episode, state, action = source_episode
    provenance = {"source_dataset": SOURCE_DATASET, "source_episode_id": episode,
                  "source_revision": SOURCE_REVISION, "source_mode": "teleop"}
    if not np.isfinite(state).all() or not np.isfinite(action).all():
        return {**provenance, "success": False, "reason": "nonfinite_source"}
    tips, motion = map_episode(env, state, action)
    initial = motion[0]
    initial_coverage = coverage(env.shape, initial, env.target_pose)
    cases, counts = select_layouts(env, [(None, (provenance, None, tips[0], motion))])
    attempts = []
    if cases:
        case, = cases
        if case.layout_shift_m < 1e-8 and np.allclose(case.tip, tips[0]):
            direct = record_replay(env, recorder, tips, initial, SOURCE_FPS, **provenance,
                                   note="Retargeted yueduduo Isaac Lab Panda Push-T replay",
                                   generation_method="mujoco_retarget_replay", layout_method="source_aligned")
            attempts.append({"method": "replay", **direct})
            if direct["success"]:
                return {**provenance, **direct, "method": "replay", "attempts": attempts}

    rng = np.random.default_rng([6027, episode])
    for attempt in range(4):
        if attempt == 0 and cases:
            case = cases[0]
            method = "source_aligned"
        else:
            # Retain the recorded goal-relative angle and sample a new translation and tip start.
            while True:
                block, tip = env.sample_initial(rng)
                block[2] = initial[2]
                outline = env.shape.polygon(*block)
                if (inner.covers(outline) and outline.distance(Point(tip)) > env.scene_cfg["init"]["tip_clearance"]
                        and coverage(env.shape, block, env.target_pose) <= env.scene_cfg["init"]["max_initial_coverage"]):
                    break
            shift = float(np.linalg.norm(block[:2] - initial[:2]))
            case = RepairCase(provenance, None, block, tip, source_waypoint(env, block, motion, inner), shift)
            method = "source_yaw_resampled_xy"
        details = {**provenance, "layout_method": method, "source_mapped_block_pose": initial,
                   "layout_shift_m": case.layout_shift_m}
        case = RepairCase(details, case.seed, case.block, case.tip, case.waypoint, case.layout_shift_m)
        result = replan(env, planner, recorder, case)
        attempts.append({"method": method, "start_block": case.block.tolist(), "start_tip": case.tip.tolist(),
                         "layout_shift_m": case.layout_shift_m, **result})
        if result["success"]:
            break
    return {**provenance, **result, "method": method, "mapped_initial_coverage": initial_coverage,
            "source_layout_filter": dict(counts), "attempts": attempts}


def write_part(source, output, episodes):
    use_source(source)
    from pusht.env import PushTEnv
    from pusht.recorder import EpisodeRecorder
    from shapely.geometry import box

    env = PushTEnv()
    planner = PushPlanner(env)
    margin = env.scene_cfg["init"]["margin"]
    inner = box(*(env.ctrl.ws_lo + margin), *(env.ctrl.ws_hi - margin))
    folder = output / f"part_{episodes[0][0]:04d}"
    folder.mkdir(exist_ok=False)
    recorder = EpisodeRecorder(env, folder)
    counts = Counter()
    with (folder / "replays.jsonl").open("w", encoding="utf-8") as log:
        for episode in episodes:
            result = adapt_episode(env, planner, recorder, inner, episode)
            counts[result["method"] if result["success"] else "failed"] += 1
            log.write(json.dumps(result) + "\n")
            log.flush()
            print(f"Source {episode[0]:03d}: {result.get('method', result.get('reason'))}, "
                  f"{'passed' if result['success'] else 'failed'}", flush=True)
    return counts


def adapt(source, output, episodes, workers):
    output.mkdir(parents=True, exist_ok=False)
    part = partial(write_part, source, output)
    groups = [episodes[i:i + 4] for i in range(0, len(episodes), 4)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        counts = sum(pool.map(part, groups), Counter())
    summary = {"source_dataset": SOURCE_DATASET, "source_revision": SOURCE_REVISION,
               "source_episodes": len(episodes), "results": dict(counts)}
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=SOURCE_ROOT)
    parser.add_argument("--source", type=Path, default=PANDA_SOURCE)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--download", action="store_true")
    modes.add_argument("--inspect", action="store_true")
    modes.add_argument("--output", type=Path, help="A new directory for verified HDF5 and reports")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.workers < 1 or args.start < 0 or (args.limit is not None and args.limit < 1):
        parser.error("--workers and --limit must be positive and --start must be non-negative")
    if args.download:
        download(args.input, args.workers)
        return
    episodes = read_episodes(args.input)
    if args.inspect:
        print(f"{len(episodes)} episodes, {sum(len(state) for _, state, _ in episodes)} frames at {SOURCE_FPS} Hz")
        return
    stop = None if args.limit is None else args.start + args.limit
    selected = episodes[args.start:stop]
    if not selected:
        parser.error("No source episodes in the requested range")
    adapt(args.source, args.output, selected, args.workers)


if __name__ == "__main__":
    main()
