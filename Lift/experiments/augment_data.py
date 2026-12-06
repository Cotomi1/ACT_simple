"""Append successful corrections to a copy of the shared Lift dataset."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np

LIFT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LIFT))

from data import DATASET_ID, DATASET_PATH, TASK
from environment import CAMERAS, IMAGE_SIZE


def valid_frames(path, expected_length):
    shapes = {"action": (7,), "observation.state": (9,)}
    shapes.update({f"observation.images.{camera}": (IMAGE_SIZE, IMAGE_SIZE, 3) for camera in CAMERAS})
    with np.load(path, allow_pickle=False) as stored:
        if set(stored.files) != set(shapes):
            raise ValueError(f"{path}: unexpected input fields")
        arrays = {key: stored[key] for key in shapes}
    for key, shape in shapes.items():
        array = arrays[key]
        expected_type = np.uint8 if key.startswith("observation.images.") else np.float32
        if array.shape != (expected_length, *shape) or array.dtype != expected_type:
            raise ValueError(f"{path}: incorrect shape or dtype for {key}")
        if not np.isfinite(array).all():
            raise ValueError(f"{path}: nonfinite values in {key}")
    if np.max(np.abs(arrays["action"])) > 1:
        raise ValueError(f"{path}: actions are outside the controller range")
    return arrays


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def append_corrections(source, collections, output, limit):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    records = []
    for collection in collections:
        with (collection / "episodes.csv").open(newline="", encoding="utf-8") as file:
            records.extend((collection, row) for row in csv.DictReader(file) if row["correction"])
    records = sorted(records, key=lambda item: (int(item[1]["seed"]), int(item[1]["episode"])))[:limit]
    if not records or len({row["initial_sha256"] for _, row in records}) != len(records):
        raise ValueError("Expected at least one correction and no duplicated initial states.")
    if any(row["hold_step"] or not row["expert_steps"] for _, row in records):
        raise ValueError("Only successful expert interventions in failed rollout states are valid.")
    staging = output.with_name(f"{output.name}.partial")
    if output.exists() or staging.exists():
        raise FileExistsError("Choose an unused output dataset path.")
    shutil.copytree(source, staging)
    dataset = LeRobotDataset(DATASET_ID, root=staging, video_backend="pyav")
    original_episodes = dataset.num_episodes
    original_frames = dataset.num_frames
    manifest = []
    for collection, row in records:
        clip = collection / "corrections" / row["correction"]
        length = int(row["expert_steps"])
        frames = valid_frames(clip, length)
        episode_index = dataset.meta.total_episodes
        for i in range(length):
            dataset.add_frame({key: value[i] for key, value in frames.items()}, task=TASK)
        dataset.save_episode()
        manifest.append({**row, "collection": collection.name, "dataset_episode_index": episode_index,
                         "clip_sha256": sha256(clip)})

    for before in (source / "data").rglob("*.parquet"):
        if sha256(before) != sha256(staging / before.relative_to(source)):
            raise RuntimeError(f"An original episode changed: {before}")
    verified = LeRobotDataset(DATASET_ID, root=staging, video_backend="pyav")
    expected_frames = original_frames + sum(int(row["expert_steps"]) for _, row in records)
    if verified.num_frames != expected_frames or verified.num_episodes != original_episodes + len(records):
        raise RuntimeError("The appended dataset has inconsistent counts.")
    frame = verified[expected_frames - 1]
    if int(frame["episode_index"]) != verified.num_episodes - 1:
        raise RuntimeError("The last saved episode failed the readback check.")
    (staging / "correction_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    staging.rename(output)
    print(f"{original_episodes} -> {verified.num_episodes} episodes, "
          f"{original_frames} -> {verified.num_frames} frames", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DATASET_PATH)
    parser.add_argument("--collection", type=Path, nargs="+", required=True)
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be positive")
    append_corrections(args.source.resolve(), [path.resolve() for path in args.collection],
                       args.output.resolve(), args.limit)


if __name__ == "__main__":
    main()
