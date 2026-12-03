"""Convert Diffusion Policy Push-T Zarr episodes into planar references for Panda replay.

The input is the extracted .zarr directory, not the outer download archive.
Run with --inspect first. Install the reader with: python -m pip install "zarr>=2.18,<3"
Exported waypoints are absolute positions in meters in the Panda scene frame.
Replay them in a compatible Panda simulator to record training observations and actions.
"""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


def read_source(path, kind):
    try:
        import zarr
    except ImportError as exc:
        raise ValueError('Install the Zarr reader: python -m pip install "zarr>=2.18,<3"') from exc

    if not path.is_dir():
        raise ValueError(f"Pass an extracted .zarr directory: {path}")
    root = zarr.open_group(str(path), mode="r")
    data = root["data"]
    ends = np.asarray(root["meta/episode_ends"][:])
    if (ends.ndim != 1 or ends.size == 0 or not np.issubdtype(ends.dtype, np.integer)
            or ends[0] <= 0 or np.any(ends[1:] <= ends[:-1])):
        raise ValueError("meta/episode_ends must contain strictly increasing positive integers")

    n_steps = int(ends[-1])
    position_key = "state" if kind == "sim" else "robot_eef_pose"
    widths = {"action": (2,) if kind == "sim" else (2, 6), position_key: (5,) if kind == "sim" else (6,)}
    for key, allowed_widths in widths.items():
        if key not in data:
            raise ValueError(f"Missing data/{key}; check --source and the .zarr path")
        array = data[key]
        if array.ndim != 2 or array.shape[0] != n_steps or array.shape[1] not in allowed_widths:
            raise ValueError(f"data/{key} has shape {array.shape}; expected {n_steps} rows and width {allowed_widths}")
        if not np.issubdtype(array.dtype, np.number) or np.issubdtype(array.dtype, np.complexfloating):
            raise ValueError(f"data/{key} must contain real numbers")
    if kind == "real" and "timestamp" in data and data["timestamp"].shape != (n_steps,):
        raise ValueError(f"data/timestamp must have shape ({n_steps},)")
    return data, ends, position_key


def calibrate(source_points, target_points, reflect_y):
    """Fit uniform scale, rotation and translation from two pairs of XY anchors."""
    source = np.asarray(source_points, dtype=float).reshape(2, 2)
    target = np.asarray(target_points, dtype=float).reshape(2, 2)
    reflection = np.array([1., -1. if reflect_y else 1.])
    source_axis = (source[1] - source[0]) * reflection
    target_axis = target[1] - target[0]
    source_length, target_length = np.linalg.norm(source_axis), np.linalg.norm(target_axis)
    if not np.isfinite([source_length, target_length]).all() or min(source_length, target_length) <= 0:
        raise ValueError("Each pair of calibration points must be finite and distinct")
    scale = target_length / source_length
    rotation_angle = np.arctan2(target_axis[1], target_axis[0]) - np.arctan2(source_axis[1], source_axis[0])
    c, s = np.cos(rotation_angle), np.sin(rotation_angle)
    matrix = scale * (np.array([[c, -s], [s, c]]) * reflection)
    shift = target[0] - matrix @ source[0]
    if not np.isfinite(matrix).all() or not np.isfinite(shift).all():
        raise ValueError("Calibration produced non-finite coefficients")
    return matrix, shift, float(rotation_angle)


def load_episode(data, kind, position_key, start, end, source_hz):
    command_xy = np.asarray(data["action"][start:end, :2], dtype=float)
    position = np.asarray(data[position_key][start:end], dtype=float)
    if kind == "real" and "timestamp" in data:
        timestamps = np.asarray(data["timestamp"][start:end], dtype=float)
        time_s = timestamps - timestamps[0]
    else:
        if source_hz is None:
            raise ValueError("Missing real timestamps; pass --source-hz after verifying the recording rate")
        time_s = np.arange(end - start, dtype=float) / source_hz
    if not all(np.isfinite(a).all() for a in (command_xy, position, time_s)):
        raise ValueError("non-finite source value")
    if np.any(np.diff(time_s) <= 0):
        raise ValueError("timestamps are not strictly increasing")
    episode = {"time_s": time_s, "source_command_xy": command_xy, "source_agent_xy": position[:, :2]}
    if kind == "sim":
        episode["source_block_xytheta"] = position[:, 2:5]
    return episode


def export_episodes(args, data, ends, position_key, source_hz):
    matrix, shift, rotation = calibrate(args.source_points, args.target_points, args.reflect_y)
    output = args.output.resolve()
    if output.exists():
        raise ValueError(f"Choose a new output directory: {output}")
    if args.input.resolve() in output.parents:
        raise ValueError("Keep the export outside the original .zarr directory")
    if source_hz is None and "timestamp" not in data:
        raise ValueError("Missing real timestamps; pass --source-hz after verifying the recording rate")
    if args.workspace_xy:
        xmin, xmax, ymin, ymax = args.workspace_xy
        if not np.isfinite(args.workspace_xy).all() or not (xmin < xmax and ymin < ymax):
            raise ValueError("Workspace bounds must satisfy xmin < xmax and ymin < ymax")
        low, high = np.array([xmin, ymin]), np.array([xmax, ymax])

    manifest = {
        "schema": "pusht_planar_reference_v1",
        "source": args.source,
        "source_zarr": args.input.name,
        "source_units": "Push-T simulator coordinates" if args.source == "sim" else "meters in UR5 frame",
        "target_units": "meters in Panda scene frame",
        "time_source": "data/timestamp" if args.source == "real" and "timestamp" in data else "fixed rate",
        "fixed_rate_hz": source_hz,
        "calibration": {"source_points": args.source_points, "target_points": args.target_points,
                        "reflect_y": args.reflect_y, "matrix": matrix.tolist(), "shift": shift.tolist(),
                        "block_yaw_offset_deg": args.block_yaw_offset_deg},
        "workspace_xy_m": args.workspace_xy,
        "episodes": [],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    saved = 0
    with TemporaryDirectory(dir=output.parent) as temporary:
        staging = Path(temporary) / "result"
        staging.mkdir()
        for index, end in enumerate(ends[:args.limit]):
            start = int(ends[index - 1]) if index else 0
            entry = {"source_episode": index, "steps": int(end) - start}
            manifest["episodes"].append(entry)
            try:
                episode = load_episode(data, args.source, position_key, start, int(end), source_hz)
                waypoints = episode["source_command_xy"] @ matrix.T + shift
                agent_xy = episode["source_agent_xy"] @ matrix.T + shift
                if args.workspace_xy and np.any((waypoints < low) | (waypoints > high)):
                    raise ValueError("waypoint outside Panda workspace limits")
                episode.update(waypoint_xy_m=waypoints, reference_agent_xy_m=agent_xy)
                if "source_block_xytheta" in episode:
                    block = episode["source_block_xytheta"]
                    episode["reference_block_xy_m"] = block[:, :2] @ matrix.T + shift
                    if args.block_yaw_offset_deg is not None:
                        sign = -1 if args.reflect_y else 1
                        yaw = sign * block[:, 2] + rotation + np.deg2rad(args.block_yaw_offset_deg)
                        episode["reference_block_yaw_rad"] = (yaw + np.pi) % (2 * np.pi) - np.pi
                if not all(np.isfinite(a).all() for a in episode.values()):
                    raise ValueError("mapping produced non-finite values")
            except ValueError as exc:
                entry["rejected"] = str(exc)
                continue
            name = f"reference_{index:04d}.npz"
            np.savez_compressed(staging / name, **episode)
            entry["file"] = name
            saved += 1

        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        staging.rename(output)
    rejected = len(manifest["episodes"]) - saved
    print(f"Exported {saved} planar references; rejected {rejected}. See {output / 'manifest.json'}")
    return 0 if saved else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input", type=Path, help="extracted Diffusion Policy .zarr directory")
    parser.add_argument("--source", choices=("sim", "real"), required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--inspect", action="store_true", help="print array shapes and episode counts")
    mode.add_argument("--output", type=Path, help="new directory for reference files")
    parser.add_argument("--source-points", type=float, nargs=4, metavar=("X1", "Y1", "X2", "Y2"))
    parser.add_argument("--target-points", type=float, nargs=4, metavar=("X1", "Y1", "X2", "Y2"),
                        help="same points in the Panda scene frame, in meters")
    parser.add_argument("--reflect-y", action="store_true", help="use if the frames have opposite handedness")
    parser.add_argument("--block-yaw-offset-deg", type=float,
                        help="sim only: rotation offset between the two T assets' zero-angle orientations")
    parser.add_argument("--workspace-xy", type=float, nargs=4, metavar=("XMIN", "XMAX", "YMIN", "YMAX"),
                        help="reject entire trajectories with waypoints outside these bounds in meters")
    parser.add_argument("--source-hz", type=float, help="fallback if no timestamps: defaults to 10 for sim")
    parser.add_argument("--limit", type=int, help="process the first N source episodes")
    args = parser.parse_args()
    if args.output is not None and (args.source_points is None or args.target_points is None):
        parser.error("--output requires --source-points and --target-points")
    if args.source_hz is not None and (not np.isfinite(args.source_hz) or args.source_hz <= 0):
        parser.error("--source-hz must be a positive finite number")
    if args.block_yaw_offset_deg is not None and (args.source != "sim" or not np.isfinite(args.block_yaw_offset_deg)):
        parser.error("--block-yaw-offset-deg requires sim and a finite angle")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")

    try:
        data, ends, position_key = read_source(args.input, args.source)
        if args.inspect:
            lengths = np.diff(np.r_[0, ends])
            print(f"{args.source}: {len(ends)} episodes, {ends[-1]} steps; lengths {lengths.min()}–{lengths.max()}")
            for name, array in sorted(data.arrays()):
                print(f"  data/{name}: {array.shape}, {array.dtype}")
            return 0
        source_hz = args.source_hz if args.source_hz is not None else (10. if args.source == "sim" else None)
        return export_episodes(args, data, ends, position_key, source_hz)
    except (ValueError, KeyError, OSError) as exc:
        parser.exit(2, f"error: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
