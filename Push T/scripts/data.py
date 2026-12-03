"""Render upstream Panda Push-T HDF5 demonstrations as a LeRobot v2.1 dataset."""

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
from shutil import copy2, copytree
from tempfile import TemporaryDirectory

from environment import (
    DATA_ROOT, FPS, IMAGE_KEY, IMAGE_SIZE, PANDA_RECORDINGS, PANDA_SOURCE, ROOT, STATE_KEY,
    controls_per_action, interval_targets,
    make_environment, policy_observation, use_source,
)


DATASET_ID = "local/panda_pusht"
DATASET_PATH = DATA_ROOT / "training" / "maniskill_expanded"
TASK = "Push the T-shaped block onto the target."
FEATURES = {
    IMAGE_KEY: {
        "dtype": "image",
        "shape": (IMAGE_SIZE, IMAGE_SIZE, 3),
        "names": ["height", "width", "channels"],
    },
    STATE_KEY: {"dtype": "float32", "shape": (2,), "names": ["tip_x_m", "tip_y_m"]},
    "action": {"dtype": "float32", "shape": (2,), "names": ["target_x_m", "target_y_m"]},
}


def convert(source, raw_dir, output, limit=None, *, fps=FPS, extra_raw_dirs=(), base_dataset=None):
    controls_per_action(FPS, fps)
    use_source(source)
    from pusht.recorder import episode_attrs, list_episodes, load_episode

    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from tqdm import tqdm

    if output.exists():
        raise ValueError(f"Choose a new dataset directory: {output}")
    directories = list(dict.fromkeys(path.resolve() for path in (raw_dir, *extra_raw_dirs)))
    paths = []
    for directory in directories:
        if not directory.is_dir():
            raise ValueError(f"HDF5 directory does not exist: {directory}")
        for path in list_episodes(directory):
            attrs = episode_attrs(path)
            if attrs["success"] and not attrs["discard"]:
                paths.append(path)
    paths = paths[:limit]
    if not paths:
        raise ValueError("No successful episode_*.hdf5 recordings found in the supplied directories")

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp, ExitStack() as cleanup:
        staging = Path(temp) / "dataset"
        if base_dataset is None:
            dataset = LeRobotDataset.create(
                repo_id=DATASET_ID, root=staging, fps=fps, robot_type="panda_stick",
                features=FEATURES, use_videos=False, video_backend="pyav",
                image_writer_threads=4,
            )
            sources = []
        else:
            sources = stage_base_dataset(base_dataset, staging, fps)
            dataset = LeRobotDataset(DATASET_ID, root=staging, video_backend="pyav", download_videos=False)
            dataset.start_image_writer(num_threads=4)
        cleanup.callback(dataset.stop_image_writer)
        for path in tqdm(paths, desc="Panda Push-T episodes"):
            episode = load_episode(path)
            stride = controls_per_action(episode["attrs"]["control_hz"], fps)
            length = len(episode["state"])
            env, renderer = make_environment(episode)
            try:
                frames = range(0, length, stride)
                # At lower rates, the label is the command at the end of the interval.
                targets = interval_targets(episode["action_xy"], stride)
                for t, target in zip(frames, targets, strict=True):
                    env.set_state(episode["state"][t])
                    frame = policy_observation(env, renderer, episode["tip_xy"][t])
                    frame["action"] = target
                    dataset.add_frame(frame, task=TASK)
                dataset.save_episode()
            finally:
                renderer.close()
            source_info = {
                "raw_dir": path.parent.name, "file": path.name,
                "raw_steps": length, "frames": len(frames),
            }
            if path.is_relative_to(ROOT):
                source_info["raw_path"] = path.relative_to(ROOT).as_posix()
            attrs = episode["attrs"]
            if "source_episode_id" in attrs:
                source_info.update(
                    source_dataset=attrs["source_dataset"],
                    source_mode=attrs["source_mode"],
                    source_episode_id=int(attrs["source_episode_id"]),
                )
                if attrs["seed"] >= 0:
                    source_info["source_seed"] = int(attrs["seed"])
                if "source_revision" in attrs:
                    source_info["source_revision"] = attrs["source_revision"]
                if "generation_method" in attrs:
                    source_info["generation_method"] = attrs["generation_method"]
                if "layout_method" in attrs:
                    source_info["layout_method"] = attrs["layout_method"]
                if "layout_shift_m" in attrs:
                    source_info["layout_shift_m"] = float(attrs["layout_shift_m"])
            sources.append(source_info)
        (staging / "meta" / "source_episodes.json").write_text(
            json.dumps(sources, indent=2) + "\n", encoding="utf-8",
        )
        staging.rename(output)
    print(f"Wrote {len(sources)} episodes and {dataset.num_frames} frames at {fps} Hz to {output}")


def stage_base_dataset(base, staging, fps):
    meta = base / "meta"
    info = json.loads((meta / "info.json").read_text(encoding="utf-8"))
    if info["codebase_version"] != "v2.1" or info["fps"] != fps or info["total_videos"]:
        raise ValueError("The base must use the same LeRobot v2.1 frequency and embedded RGB format")
    for name, expected in FEATURES.items():
        feature = info["features"].get(name)
        if not feature or feature["dtype"] != expected["dtype"] or tuple(feature["shape"]) != expected["shape"]:
            raise ValueError(f"Incompatible base feature: {name}")
    sources = json.loads((meta / "source_episodes.json").read_text(encoding="utf-8"))
    paths = sorted((base / "data").glob("chunk-*/episode_*.parquet"))
    if len(paths) != info["total_episodes"] or len(sources) != len(paths):
        raise ValueError("The base dataset is missing Parquet episodes or source records")
    copytree(meta, staging / "meta")
    # Episodes are immutable. Only the copied metadata is modified when appending.
    for path in paths:
        dest = staging / path.relative_to(base)
        dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(path, dest)
        except OSError:
            copy2(path, dest)
    return sources


def preset_directories(preset):
    directories = [PANDA_RECORDINGS, DATA_ROOT / "self_collected" / "published"]
    if preset == "baseline":
        return directories
    mani = DATA_ROOT / "maniskill_processed"
    isaac = DATA_ROOT / "isaac_lab_processed"
    directories += replay_parts(mani / "replay", "replays_*/part_*")
    directories += replay_parts(mani / "replan", "part_*")
    if preset == "all":
        directories += [isaac / "replay", *replay_parts(isaac / "replan", "part_*")]
    return directories


def replay_parts(root, pattern):
    parts = sorted(path for path in root.glob(pattern) if path.is_dir())
    if not parts:
        raise ValueError(f"No replay partitions in {root}. See the Push T README.")
    return parts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=PANDA_SOURCE, help="Panda Push-T scene directory")
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--raw-dir", type=Path, action="append",
                        help="HDF5 directory, repeat to combine directories (default: data/panda_mujoco)")
    inputs.add_argument("--preset", choices=("baseline", "shared", "all"), help="Export a documented data recipe")
    parser.add_argument("--output", type=Path, default=DATA_ROOT / "training" / "export")
    parser.add_argument("--base-dataset", type=Path, help="Append to a copy of an existing local Push-T dataset")
    parser.add_argument("--fps", type=int, default=FPS, help=f"Dataset frequency (default: {FPS} Hz)")
    parser.add_argument("--episodes", type=int, help="Convert at most N successful episodes")
    args = parser.parse_args()
    if args.episodes is not None and args.episodes < 1:
        parser.error("--episodes must be positive")
    try:
        directories = preset_directories(args.preset) if args.preset else args.raw_dir or [PANDA_RECORDINGS]
        convert(
            args.source, directories[0], args.output.resolve(), args.episodes,
            fps=args.fps, extra_raw_dirs=directories[1:], base_dataset=args.base_dataset,
        )
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
