"""Generate native 50 Hz demonstrations from compatible external Push-T layouts."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

import adapt_isaac_lab as isaac
import adapt_maniskill as mani
from environment import DATA_ROOT, PANDA_SOURCE, use_source
from repair_motion import PushPlanner, pose_distance
from retarget import rotation, verify_action_replay


@dataclass(frozen=True)
class RepairCase:
    provenance: dict
    seed: int | None
    block: np.ndarray
    tip: np.ndarray
    waypoint: np.ndarray | None
    layout_shift_m: float


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=PANDA_SOURCE)
    parser.add_argument("--maniskill", type=Path, default=mani.ARCHIVE)
    parser.add_argument("--isaac-lab", type=Path, default=isaac.SOURCE_FILE)
    parser.add_argument("--baseline", type=Path, default=DATA_ROOT / "training" / "maniskill_replay")
    parser.add_argument("--dataset", choices=("both", "maniskill", "isaac_lab"), default="both")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--inspect", action="store_true", help="Count layouts that satisfy our reset criteria")
    mode.add_argument("--output", type=Path, help="A new directory to store native HDF5 and reports")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--limit-per-source", type=int, help="Limit eligible layouts per dataset after filtering")
    args = parser.parse_args()
    if args.workers < 1 or (args.limit_per_source is not None and args.limit_per_source < 1):
        parser.error("--workers and --limit-per-source must be positive")

    use_source(args.source)
    from pusht.env import PushTEnv
    from pusht.recorder import episode_attrs, list_episodes

    env = PushTEnv()
    baseline = json.loads((args.baseline / "meta" / "source_episodes.json").read_text(encoding="utf-8"))
    excluded_ids = {(r.get("source_dataset"), r.get("source_episode_id")) for r in baseline}
    if args.dataset != "maniskill":
        for path in list_episodes(DATA_ROOT / "isaac_lab_processed" / "replay"):
            attrs = episode_attrs(path)
            if attrs["success"] and not attrs["discard"] and attrs.get("source_dataset") == isaac.SOURCE_DATASET:
                excluded_ids.add((isaac.SOURCE_DATASET, int(attrs["source_episode_id"])))
    excluded_seeds = {r.get("source_seed") for r in baseline if r.get("source_dataset") == mani.SOURCE_DATASET}
    selected = []
    selection = {}
    rng = np.random.default_rng(0)
    inputs = []
    if args.dataset != "maniskill":
        inputs.append((isaac.SOURCE_DATASET, isaac_references(args.isaac_lab, env, excluded_ids)))
    if args.dataset != "isaac_lab":
        inputs.append((mani.SOURCE_DATASET, mani_references(args.maniskill, env, excluded_seeds)))
    for name, references in inputs:
        cases, counts = select_layouts(env, references)
        cases = [cases[i] for i in rng.permutation(len(cases))[:args.limit_per_source]]
        selected.extend(cases)
        selection[name] = {**counts, "selected": len(cases)}
    print(json.dumps(selection, indent=2), flush=True)
    if args.output is not None:
        if not selected:
            parser.error("No source layouts met the target scene's initial-state criteria")
        generate(args, selected, selection)


def isaac_references(path, env, excluded_ids):
    boundary = isaac.source_boundary()
    scale = env.shape.bar_length / isaac.SOURCE_BAR_LENGTH
    for i, states in enumerate(isaac.read_episodes(path)):
        if (isaac.SOURCE_DATASET, i) in excluded_ids:
            yield "already_in_baseline", None
            continue
        mapped = isaac.map_episode(states.astype(float), env, boundary)
        if mapped is None:
            yield "no_source_goal_pose", None
            continue
        tip, pose = mapped
        motion = align_block_motion(states[:len(tip)], pose, scale, isaac.SOURCE_CENTROID, 2)
        provenance = {"source_dataset": isaac.SOURCE_DATASET, "source_mode": "keyboard_teleop",
                      "source_episode_id": i, "source_revision": isaac.SOURCE_REVISION}
        yield None, (provenance, None, tip[0], motion)


def mani_references(path, env, excluded_seeds):
    import h5py
    import mujoco

    scale = env.shape.bar_length / mani.SOURCE_T[0]
    fk = mujoco.MjData(env.model)
    centroid = mani.block_centroid(np.zeros(2), 0.0)
    seen = set()
    with ZipFile(path) as archive:
        for mode in mani.MODES:
            with h5py.File(io.BytesIO(archive.read(mani.member_prefix(mode) + ".h5"))) as data:
                for ep in mani.read_catalog(archive, mode):
                    seed, index = ep["episode_seed"], ep["episode_id"]
                    if seed in seen:
                        yield "duplicate_seed", None
                        continue
                    seen.add(seed)
                    if seed in excluded_seeds:
                        yield "already_in_baseline", None
                        continue
                    if not ep["success"]:
                        yield "unsuccessful_source", None
                        continue
                    group = data[f"traj_{index}"]
                    tip, pose = mani.map_episode(group, env, fk, scale)
                    motion = align_block_motion(group["env_states/actors/Tee"][:], pose, scale, centroid, 3)
                    provenance = {"source_dataset": mani.SOURCE_DATASET, "source_mode": mode,
                                  "source_episode_id": index}
                    yield None, (provenance, seed, tip[0], motion)


def align_block_motion(states, initial, scale, centroid, quat_start):
    from pusht.geometry import yaw_from_quat

    yaw = np.array([yaw_from_quat(q) for q in states[:, quat_start:quat_start + 4]])
    centres = states[:, :2] + np.array([rotation(a) @ centroid for a in yaw])
    turn = initial[2] - yaw[0]
    return np.c_[initial[:2] + scale * (centres - centres[0]) @ rotation(turn).T, yaw + turn]


def select_layouts(env, references):
    from pusht.geometry import coverage
    from shapely.geometry import Point, box

    ini = env.scene_cfg["init"]
    low = env.ctrl.ws_lo + ini["margin"]
    high = env.ctrl.ws_hi - ini["margin"]
    inner = box(*low, *high)
    grid = np.array([(x, y) for x in np.linspace(low[0], high[0], 10)
                     for y in np.linspace(low[1], high[1], 10)])
    cases = []
    counts = Counter()
    for rejection, reference in references:
        counts["source_trajectories"] += 1
        if rejection is not None:
            counts[rejection] += 1
            continue
        provenance, seed, source_tip, motion = reference
        block = motion[0].copy()
        bounds = np.array(env.shape.polygon(*block).bounds)
        shift = np.maximum(low - bounds[:2], 0) + np.minimum(high - bounds[2:], 0)
        shift_m = float(np.linalg.norm(shift))
        block[:2] += shift
        outline = env.shape.polygon(*block)
        if shift_m > 0.035 or not inner.buffer(1e-8).covers(outline):
            counts["outside_workspace"] += 1
            continue
        if coverage(env.shape, block, env.target_pose) > ini["max_initial_coverage"]:
            counts["above_initial_coverage_limit"] += 1
            continue
        tip = np.clip(source_tip + shift, low, high)
        if outline.distance(Point(tip)) <= ini["tip_clearance"]:
            tip = min((p for p in grid if outline.distance(Point(p)) > ini["tip_clearance"]),
                      key=lambda p: np.linalg.norm(p - tip))
        waypoint = source_waypoint(env, block, motion, inner)
        cases.append(RepairCase(provenance, seed, block, tip, waypoint, shift_m))
        counts["eligible"] += 1
    return cases, counts


def source_waypoint(env, block, motion, inner):
    # Guide the early pushes with one intermediate object pose, without replaying source contacts.
    distance = pose_distance(block, env.target_pose)
    for pose in motion[1::4]:
        remaining = pose_distance(pose, env.target_pose)
        if 0.40 * distance < remaining < 0.68 * distance and inner.covers(env.shape.polygon(*pose)):
            return pose
    return None


def generate(args, cases, selection):
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = args.output / "selection.json"
    manifest.write_text(json.dumps({"baseline": args.baseline.name, "sources": selection}, indent=2) + "\n",
                        encoding="utf-8")
    chunks = [(args.source, args.output / f"part_{i:04d}", cases[i:i + 8]) for i in range(0, len(cases), 8)]
    if args.workers == 1:
        counts = list(map(write_part, chunks))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as workers:
            counts = list(workers.map(write_part, chunks))
    print(f"Saved {sum(counts)}/{len(cases)} native demonstrations to {args.output}", flush=True)


def write_part(job):
    source, folder, cases = job
    use_source(source)
    from pusht.env import PushTEnv
    from pusht.recorder import EpisodeRecorder

    env = PushTEnv()
    planner = PushPlanner(env)
    recorder = EpisodeRecorder(env, folder)
    saved = 0
    with (folder / "replays.jsonl").open("w", encoding="utf-8") as log:
        for case in cases:
            result = replan(env, planner, recorder, case)
            row = {**case.provenance, "source_seed": case.seed, "layout_shift_m": case.layout_shift_m, **result}
            log.write(json.dumps(row) + "\n")
            log.flush()
            saved += result["success"]
    print(f"{folder.name}: {saved}/{len(cases)} passed", flush=True)
    return saved


def replan(env, planner, recorder, case):
    obs = env.reset(block_pose=case.block, tip_xy=case.tip)
    initial_coverage = peak = obs["coverage"]
    recorder.start(case.seed, obs["block_pose"], obs["tip_xy"], **case.provenance,
                   generation_method="mujoco_push_replan")
    used_waypoint = False
    budget = int(40 * env.control_hz)
    for move in range(30):
        if obs["success"] or len(recorder) == budget:
            break
        if obs["coverage"] >= env.success_cov:
            commands = np.repeat(obs["cmd_xy"][None, :], env.hold_steps, axis=0).astype(np.float32)
        else:
            use_waypoint = (case.waypoint is not None and move < 4
                            and pose_distance(obs["block_pose"], case.waypoint) > 0.018)
            commands = planner.choose(obs, case.waypoint, tried=5) if use_waypoint else None
            used_waypoint |= commands is not None
            if commands is None:
                commands = planner.choose(obs, env.target_pose)
            if commands is None:
                break
        for cmd in commands[:budget - len(recorder)]:
            before, state = obs, env.get_state()
            obs = env.step(cmd)
            recorder.record(state, before, cmd, mouse_down=False)
            peak = max(peak, obs["coverage"])
            if obs["success"]:
                break
    result = {"success": False, "initial_coverage": initial_coverage, "peak_coverage": peak,
              "final_coverage": obs["coverage"], "used_source_waypoint": used_waypoint, "frames": len(recorder)}
    if obs["success"]:
        verified = verify_action_replay(env, recorder.buf["state"][0], recorder.meta["init_cmd_xy"],
                                        recorder.buf["action_xy"])
        result["action_replay"] = verified
        if verified["success"]:
            result.update(success=True, file=recorder.save(True, note="Contact re-planned in local MuJoCo").name)
            return result
    recorder.discard()
    return result


if __name__ == "__main__":
    main()
