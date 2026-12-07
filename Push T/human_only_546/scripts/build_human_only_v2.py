"""Incrementally replay-verify human demos 401..700, update human_only_verified_hdf5,
build full pure-human LeRobot v2.1 dataset human_only_verified_v2 without re-rendering
the first 291 verified episodes, verify FastPushTDataset bit-for-bit, and audit pauses."""

from __future__ import annotations

import csv
import json
import os
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from shutil import copy2

# Force D-drive caches and disable bytecode writes to keep read-only repos pristine
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HOME", r"D:\MachineL_PJ_Env\cache\huggingface")
os.environ.setdefault("TORCH_HOME", r"D:\MachineL_PJ_Env\cache\torch")
os.environ.setdefault("PIP_CACHE_DIR", r"D:\MachineL_PJ_Env\cache\pip")

import numpy as np
import pyarrow.parquet as pq
from tqdm import tqdm

sys.dont_write_bytecode = True
sys.path.insert(0, r"D:\MachineL_PJ_Env\pusht_auto_opt\scripts")
sys.path.insert(0, r"D:\MachineL_PJ_Env\ACT_simple\Push T\scripts")

from clean_and_merge import (  # noqa: E402
    CAMERA,
    DATASET_ID,
    FPS,
    PANDA_SOURCE,
    PUSHT_METADATA,
    PUSHT_ROOT,
    TASK,
    replay_verify_episode,
)
from environment import (  # noqa: E402
    controls_per_action,
    interval_targets,
    make_environment,
    policy_observation,
    use_source,
)
from train_auto import verify_fast_dataset  # noqa: E402

RAW_DIR = PUSHT_ROOT / "data" / "new_recordings"
HUMAN_ROOT = Path(r"D:\MachineL_PJ_Env\pusht_human_only")

PREV_REPORT_401 = HUMAN_ROOT / "reports" / "cleaning_report_all401.csv"
BASE_DATASET_291 = HUMAN_ROOT / "data" / "human_only_verified"

OUT_REPORT_BATCH4 = HUMAN_ROOT / "reports" / "cleaning_report_batch4.csv"
OUT_REPORT_ALL701 = HUMAN_ROOT / "reports" / "cleaning_report_all701.csv"
OUT_AUDIT_JSON = HUMAN_ROOT / "reports" / "dataset_v2_audit.json"
OUT_HDF5_DIR = HUMAN_ROOT / "data" / "human_only_verified_hdf5"
OUT_DATASET_V2 = HUMAN_ROOT / "data" / "human_only_verified_v2"


def _verify_one(path_str: str) -> dict:
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    sys.dont_write_bytecode = True
    return replay_verify_episode(Path(path_str), PANDA_SOURCE, fps=FPS)


def stage_existing_291(base_dir: Path, dst_dir: Path, expected_files: list[str]) -> list[dict]:
    """Stage existing 291 pure-human episodes via hardlink/copy directly into dst_dir."""
    meta_src = base_dir / "meta"
    info = json.loads((meta_src / "info.json").read_text(encoding="utf-8"))
    sources = json.loads((meta_src / "source_episodes.json").read_text(encoding="utf-8"))
    found_files = [s["file"] for s in sources]
    assert found_files == expected_files, (
        f"Base dataset source files ({len(found_files)}) != expected passed files ({len(expected_files)})"
    )
    assert int(info["total_episodes"]) == len(sources), "info.json total_episodes mismatch"

    meta_dst = dst_dir / "meta"
    meta_dst.mkdir(parents=True, exist_ok=True)
    for fname in ("info.json", "episodes.jsonl", "episodes_stats.jsonl", "tasks.jsonl", PUSHT_METADATA, "source_episodes.json"):
        src_f = meta_src / fname
        if src_f.is_file():
            copy2(src_f, meta_dst / fname)

    chunk_sz = int(info["chunks_size"])
    for ep_idx in tqdm(range(len(sources)), desc="Hardlinking 291 existing Parquet episodes"):
        rel = info["data_path"].format(episode_chunk=ep_idx // chunk_sz, episode_index=ep_idx)
        src_pq = base_dir / rel
        dst_pq = dst_dir / rel
        dst_pq.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(src_pq, dst_pq)
        except OSError:
            copy2(src_pq, dst_pq)

    print(
        f"Staged base dataset {base_dir.name}: {info['total_episodes']} episodes, "
        f"{info['total_frames']} frames.",
        flush=True,
    )
    return sources


def audit_dataset_pauses(dataset_root: Path, n_prev_eps: int) -> dict:
    """Audit leading pauses, mid-episode stalls, trailing holds, and episode lengths."""
    info = json.loads((dataset_root / "meta" / "info.json").read_text(encoding="utf-8"))
    chunk_sz = int(info["chunks_size"])
    n_eps = int(info["total_episodes"])

    def _empty_bucket():
        return {
            "episodes": 0,
            "frames": 0,
            "lengths": [],
            "lead_pause_frames": 0,
            "lead_ge_1s_eps": 0,
            "max_lead_s": 0.0,
            "trail_hold_frames": 0,
            "mid_runs_ge_5f": [0, 0],   # [count_runs, sum_frames]
            "mid_runs_ge_10f": [0, 0],
            "mid_runs_ge_15f": [0, 0],
            "mid_runs_ge_25f": [0, 0],
            "mid_runs_ge_50f": [0, 0],
            "step_action_delta_mm": [],
        }

    buckets = {"all": _empty_bucket(), "prev_291": _empty_bucket(), "new_batch4": _empty_bucket()}

    for ep_idx in range(n_eps):
        pq_path = dataset_root / info["data_path"].format(
            episode_chunk=ep_idx // chunk_sz, episode_index=ep_idx
        )
        t = pq.read_table(pq_path, columns=["observation.state", "action"])
        s = np.asarray(t["observation.state"].to_pylist(), dtype=np.float32)
        a = np.asarray(t["action"].to_pylist(), dtype=np.float32)
        n = len(s)

        ds = np.linalg.norm(np.diff(s, axis=0, prepend=s[:1]), axis=1)
        da_step = np.linalg.norm(np.diff(a, axis=0, prepend=a[:1]), axis=1)
        da_gap = np.linalg.norm(a - s, axis=1)

        disp0 = np.linalg.norm(s - s[0], axis=1)
        moved0 = np.flatnonzero(disp0 >= 0.002)
        lead = int(moved0[0]) if len(moved0) else n

        disp_end = np.linalg.norm(s - s[-1], axis=1)
        moved_end = np.flatnonzero(disp_end >= 0.002)
        trail = int(n - 1 - moved_end[-1]) if len(moved_end) else 0

        still = (ds < 0.0005) & (da_step < 0.0005) & (da_gap < 0.003)
        mid_still = still.copy()
        mid_still[:lead] = False
        mid_still[max(0, n - 26):] = False
        idx = np.flatnonzero(np.diff(np.r_[False, mid_still, False]))
        run_lens = idx[1::2] - idx[::2]

        targets = ["all", "prev_291" if ep_idx < n_prev_eps else "new_batch4"]
        for key in targets:
            b = buckets[key]
            b["episodes"] += 1
            b["frames"] += n
            b["lengths"].append(n)
            b["lead_pause_frames"] += lead
            if lead >= 50:
                b["lead_ge_1s_eps"] += 1
            b["max_lead_s"] = max(b["max_lead_s"], lead / 50.0)
            b["trail_hold_frames"] += trail
            for th, field in [
                (5, "mid_runs_ge_5f"),
                (10, "mid_runs_ge_10f"),
                (15, "mid_runs_ge_15f"),
                (25, "mid_runs_ge_25f"),
                (50, "mid_runs_ge_50f"),
            ]:
                sel = run_lens[run_lens >= th]
                b[field][0] += int(len(sel))
                b[field][1] += int(sel.sum())
            b["step_action_delta_mm"].append(float(np.median(da_step[1:]) * 1000.0) if n > 1 else 0.0)

    summary = {}
    for key, b in buckets.items():
        tot_f = max(1, b["frames"])
        lens = np.array(b["lengths"], dtype=np.float64) if b["lengths"] else np.zeros(1)
        summary[key] = {
            "episodes": b["episodes"],
            "frames": b["frames"],
            "mean_ep_frames": round(float(lens.mean()), 1),
            "median_ep_frames": round(float(np.median(lens)), 1),
            "p10_ep_frames": round(float(np.percentile(lens, 10)), 1),
            "p90_ep_frames": round(float(np.percentile(lens, 90)), 1),
            "mean_ep_seconds": round(float(lens.mean() / 50.0), 2),
            "lead_pause_frames": b["lead_pause_frames"],
            "lead_pause_pct": round(100.0 * b["lead_pause_frames"] / tot_f, 2),
            "lead_ge_1s_eps": b["lead_ge_1s_eps"],
            "max_lead_s": round(b["max_lead_s"], 2),
            "trail_hold_frames": b["trail_hold_frames"],
            "trail_hold_pct": round(100.0 * b["trail_hold_frames"] / tot_f, 2),
            "mid_pause_ge_0.10s_runs_frames_pct": [
                b["mid_runs_ge_5f"][0],
                b["mid_runs_ge_5f"][1],
                round(100.0 * b["mid_runs_ge_5f"][1] / tot_f, 2),
            ],
            "mid_pause_ge_0.20s_runs_frames_pct": [
                b["mid_runs_ge_10f"][0],
                b["mid_runs_ge_10f"][1],
                round(100.0 * b["mid_runs_ge_10f"][1] / tot_f, 2),
            ],
            "mid_pause_ge_0.30s_runs_frames_pct": [
                b["mid_runs_ge_15f"][0],
                b["mid_runs_ge_15f"][1],
                round(100.0 * b["mid_runs_ge_15f"][1] / tot_f, 2),
            ],
            "mid_pause_ge_0.50s_runs_frames_pct": [
                b["mid_runs_ge_25f"][0],
                b["mid_runs_ge_25f"][1],
                round(100.0 * b["mid_runs_ge_25f"][1] / tot_f, 2),
            ],
            "mid_pause_ge_1.00s_runs_frames_pct": [
                b["mid_runs_ge_50f"][0],
                b["mid_runs_ge_50f"][1],
                round(100.0 * b["mid_runs_ge_50f"][1] / tot_f, 2),
            ],
            "median_step_action_delta_mm": round(float(np.median(b["step_action_delta_mm"])), 3)
            if b["step_action_delta_mm"]
            else 0.0,
        }
    return summary


def main():
    (HUMAN_ROOT / "reports").mkdir(parents=True, exist_ok=True)
    (HUMAN_ROOT / "data").mkdir(parents=True, exist_ok=True)
    (HUMAN_ROOT / "scripts").mkdir(parents=True, exist_ok=True)

    # 1. Load previously verified 401 rows
    with PREV_REPORT_401.open("r", encoding="utf-8", newline="") as f:
        prev_rows = list(csv.DictReader(f))
    seen = {r["file"] for r in prev_rows}

    all_hdf5 = sorted(RAW_DIR.glob("episode_*.hdf5"))
    new_hdf5 = [p for p in all_hdf5 if p.name not in seen]
    print(
        f"Total raw HDF5 in new_recordings: {len(all_hdf5)} "
        f"(previously verified: {len(seen)}, new batch 4: {len(new_hdf5)}).",
        flush=True,
    )

    # 2. Replay-verify new 300 files (000401..000700)
    if OUT_REPORT_BATCH4.is_file():
        with OUT_REPORT_BATCH4.open("r", encoding="utf-8", newline="") as f:
            batch4_rows = list(csv.DictReader(f))
        if len(batch4_rows) == len(new_hdf5):
            print(f"[REUSE] Loaded existing {OUT_REPORT_BATCH4} ({len(batch4_rows)} rows).", flush=True)
        else:
            batch4_rows = []
    else:
        batch4_rows = []

    if not batch4_rows and new_hdf5:
        print(f"Running 50 Hz float32 action-replay verification on {len(new_hdf5)} new episodes (4 workers)...", flush=True)
        with ProcessPoolExecutor(max_workers=4) as pool:
            batch4_rows = list(
                tqdm(
                    pool.map(_verify_one, [str(p) for p in new_hdf5], chunksize=4),
                    total=len(new_hdf5),
                    desc="Replay-verify batch 4 (401..700)",
                )
            )
        batch4_rows.sort(key=lambda r: r["file"])
        fieldnames = list(batch4_rows[0].keys())
        with OUT_REPORT_BATCH4.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(batch4_rows)

    fieldnames = list(prev_rows[0].keys())
    all_rows = sorted(prev_rows + batch4_rows, key=lambda r: r["file"])
    with OUT_REPORT_ALL701.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(all_rows)

    prev_passed_files = [r["file"] for r in prev_rows if str(r["keep"]).lower() == "true"]
    batch4_passed = [Path(r["path"]) for r in batch4_rows if str(r["keep"]).lower() == "true"]
    all_passed = [Path(r["path"]) for r in all_rows if str(r["keep"]).lower() == "true"]

    print(
        f"\n=== CLEANING SUMMARY ===\n"
        f"Previous (000..400): {len(prev_passed_files)}/{len(prev_rows)} ({100*len(prev_passed_files)/len(prev_rows):.1f}%)\n"
        f"Batch 4  (401..700): {len(batch4_passed)}/{len(batch4_rows)} ({100*len(batch4_passed)/max(1,len(batch4_rows)):.1f}%)\n"
        f"Total    (000..700): {len(all_passed)}/{len(all_rows)} ({100*len(all_passed)/len(all_rows):.1f}%)\n",
        flush=True,
    )

    # 3. Link/copy newly passed HDF5 files into human_only_verified_hdf5
    OUT_HDF5_DIR.mkdir(parents=True, exist_ok=True)
    added_hdf5 = 0
    for src in all_passed:
        dst = OUT_HDF5_DIR / src.name
        if not dst.exists():
            try:
                os.link(src, dst)
            except OSError:
                copy2(src, dst)
            added_hdf5 += 1
    total_hdf5_in_dir = len(list(OUT_HDF5_DIR.glob("episode_*.hdf5")))
    print(f"Updated {OUT_HDF5_DIR}: +{added_hdf5} new files, {total_hdf5_in_dir} total HDF5 files.", flush=True)

    # 4. Build human_only_verified_v2 directly in target path (avoids Windows Arrow mmap rename lock)
    if OUT_DATASET_V2.exists():
        info_check = OUT_DATASET_V2 / "meta" / "info.json"
        if info_check.is_file():
            existing_info = json.loads(info_check.read_text(encoding="utf-8"))
            if int(existing_info.get("total_episodes", -1)) == len(all_passed):
                print(f"[REUSE] {OUT_DATASET_V2} already complete ({len(all_passed)} episodes).", flush=True)
            else:
                raise RuntimeError(
                    f"{OUT_DATASET_V2} exists with {existing_info.get('total_episodes')} episodes "
                    f"(expected {len(all_passed)}). Refuse to overwrite silently."
                )
        else:
            raise RuntimeError(f"{OUT_DATASET_V2} exists without meta/info.json.")
    else:
        use_source(PANDA_SOURCE)
        from pusht.recorder import load_episode
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        with ExitStack() as cleanup:
            OUT_DATASET_V2.mkdir(parents=True, exist_ok=True)
            sources = stage_existing_291(BASE_DATASET_291, OUT_DATASET_V2, prev_passed_files)
            dataset = LeRobotDataset(DATASET_ID, root=OUT_DATASET_V2, video_backend="pyav", download_videos=False)
            dataset.start_image_writer(num_threads=4)
            cleanup.callback(dataset.stop_image_writer)

            for path in tqdm(batch4_passed, desc="Rendering & appending batch 4 verified human demos"):
                episode = load_episode(path)
                stride = controls_per_action(episode["attrs"]["control_hz"], FPS)
                frames = range(0, len(episode["state"]), stride)
                targets = interval_targets(episode["action_xy"], stride)
                env, renderer = make_environment(episode, camera=CAMERA)
                try:
                    for t, target in zip(frames, targets, strict=True):
                        env.set_state(episode["state"][t])
                        frame = policy_observation(env, renderer, episode["tip_xy"][t], camera=CAMERA)
                        frame["action"] = target
                        dataset.add_frame(frame, task=TASK)
                    dataset.save_episode()
                finally:
                    renderer.close()

                source_info = {
                    "raw_dir": path.parent.name,
                    "file": path.name,
                    "raw_steps": len(episode["state"]),
                    "frames": len(frames),
                    "generation_method": "human_teleop_verified",
                }
                if path.is_relative_to(PUSHT_ROOT):
                    source_info["raw_path"] = path.relative_to(PUSHT_ROOT).as_posix()
                sources.append(source_info)

            (OUT_DATASET_V2 / "meta" / "source_episodes.json").write_text(
                json.dumps(sources, indent=2) + "\n", encoding="utf-8"
            )
            (OUT_DATASET_V2 / "meta" / PUSHT_METADATA).write_text(
                json.dumps({"fps": FPS, "camera": CAMERA}, indent=2) + "\n", encoding="utf-8"
            )
            total_eps = len(sources)
            total_frames = int(dataset.num_frames)
            dataset.stop_image_writer()

        print(
            f"SUCCESS: Built {OUT_DATASET_V2}: {total_eps} episodes, {total_frames} frames at {FPS} Hz.",
            flush=True,
        )

    # 5. Bit-for-bit verification with FastPushTDataset vs official LeRobotDataset
    print("\nVerifying FastPushTDataset against official LeRobotDataset (chunk_size=60 and 100)...", flush=True)
    verify_fast_dataset(OUT_DATASET_V2, chunk_size=60, fps=FPS, n_samples=20)
    verify_fast_dataset(OUT_DATASET_V2, chunk_size=100, fps=FPS, n_samples=12)

    # 6. Full Pause & Trajectory Kinematics Audit
    print("\nRunning pause & kinematics audit across human_only_verified_v2...", flush=True)
    audit = audit_dataset_pauses(OUT_DATASET_V2, n_prev_eps=len(prev_passed_files))
    OUT_AUDIT_JSON.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(audit, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
