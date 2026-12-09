"""Replay a recorded Panda Push-T episode or evaluate an ACT checkpoint."""

import argparse
import csv
import json
import math
from collections import deque
from pathlib import Path

from environment import (
    CAMERA, FPS, IMAGE_KEY, IMAGE_SIZE, PANDA_EXAMPLE, PANDA_SOURCE, PUSHT_METADATA, STATE_KEY, controls_per_action,
    interval_targets, make_environment, policy_observation, use_source,
)


TRACE_COLUMNS = (
    "control_step", "time_s", "chunk_start", "blend_weight",
    "policy_x_m", "policy_y_m", "setpoint_x_m", "setpoint_y_m", "command_x_m", "command_y_m",
    "tip_x_m", "tip_y_m", "block_x_m", "block_y_m", "block_yaw_rad", "coverage", "stick_t_contact",
)


def load_policy(checkpoint, device, action_steps=None, *, temporal_ensemble_coeff=None):
    import draccus
    import torch
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.policies.act.modeling_act import ACTPolicy

    from action_history import HistoryACTConfig, HistoryACTPolicy

    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable. Pass --device cpu or check the training machine's GPU.")
    if not (checkpoint / "model.safetensors").is_file():
        raise ValueError(f"Pass the checkpoint's pretrained_model directory: {checkpoint}")
    # Load locally as in Lift, avoiding LeRobot 0.3.3's locked config temp file on Windows.
    with (checkpoint / "config.json").open(encoding="utf-8") as file, draccus.config_type("json"):
        config = draccus.load(PreTrainedConfig, file)
    expected_inputs = {STATE_KEY: (2,), IMAGE_KEY: (3, IMAGE_SIZE, IMAGE_SIZE)}
    if not isinstance(config, ACTConfig) or (
        {key: tuple(feature.shape) for key, feature in config.input_features.items()} != expected_inputs
        or {key: tuple(feature.shape) for key, feature in config.output_features.items()} != {"action": (2,)}
    ):
        raise ValueError(f"Expected a Push-T ACT checkpoint: {checkpoint}")
    if temporal_ensemble_coeff is not None:
        if not math.isfinite(temporal_ensemble_coeff):
            raise ValueError("--temporal-ensemble-coeff must be finite")
        config.temporal_ensemble_coeff = temporal_ensemble_coeff
        if action_steps is None:
            action_steps = 1
    if action_steps is not None:
        if not 1 <= action_steps <= config.chunk_size:
            raise ValueError(f"--action-steps must be between 1 and {config.chunk_size}")
        if config.temporal_ensemble_coeff is not None and action_steps != 1:
            raise ValueError("ACT temporal ensembling requires --action-steps 1")
        config.n_action_steps = action_steps
    config.device = device
    config.pretrained_backbone_weights = None
    policy_class = HistoryACTPolicy if isinstance(config, HistoryACTConfig) else ACTPolicy
    return policy_class.from_pretrained(checkpoint, config=config, strict=True)


def checkpoint_metadata(checkpoint, override):
    metadata = checkpoint / PUSHT_METADATA
    if not metadata.is_file():
        if override is None:
            raise ValueError("Checkpoint has no action frequency. Pass --fps used for training "
                             "(10 for older Push-T checkpoints).")
        return {"fps": override}
    saved = json.loads(metadata.read_text(encoding="utf-8"))
    if override is not None and saved["fps"] != override:
        raise ValueError(f"Checkpoint was trained at {saved['fps']} Hz, but --fps is {override}")
    return saved


def replay(env, episode, capture, *, fps=FPS, replay_actions=False):
    import numpy as np

    stride = controls_per_action(env.control_hz, fps)
    env.set_state(episode["state"][0], cmd_xy=episode["attrs"]["init_cmd_xy"])
    commands = episode["setpoint_xy"]
    if replay_actions:
        targets = interval_targets(episode["action_xy"], stride)
        commands = np.repeat(targets, stride, axis=0)[:len(commands)]
    errors = []
    peak = env.observe()["coverage"]
    for t, setpoint in enumerate(commands):
        tip_xy = env.tip_xyz()[:2]
        errors.append(np.linalg.norm(tip_xy - episode["tip_xy"][t]))
        if t % stride == 0:
            capture(tip_xy)
        obs = env.step(setpoint)
        peak = max(peak, obs["coverage"])
    capture(obs["tip_xy"])
    print(f"Tip RMSE against recording: {np.sqrt(np.mean(np.square(errors))) * 1000:.2f} mm")
    return obs, peak


def chunk_blend_weights(config, steps, curve):
    if steps and config.temporal_ensemble_coeff is not None:
        raise ValueError("Use --chunk-blend-steps 0 with ACT temporal ensembling.")
    limit = min(config.n_action_steps, config.chunk_size - config.n_action_steps)
    if not 0 <= steps <= limit:
        raise ValueError(f"--chunk-blend-steps must be between 0 and {limit} for "
                         f"{config.chunk_size} predicted / {config.n_action_steps} executed steps")
    weights = [(index + 1) / (steps + 1) for index in range(steps)]
    if curve == "cosine":
        return [(1 - math.cos(math.pi * weight)) / 2 for weight in weights]
    return weights


def run_policy(env, policy, seed, steps, capture, *, fps=FPS, blend_steps=0, blend_curve="linear",
               chunk_ensemble_coeff=None, anchor_steps=0, trace_rows=None, record_video=False):
    import numpy as np
    import torch

    stride = controls_per_action(env.control_hz, fps)
    execute = policy.config.n_action_steps
    temporal_ensemble = policy.config.temporal_ensemble_coeff is not None
    if not 0 <= anchor_steps < execute:
        raise ValueError("--chunk-anchor-steps must be nonnegative and shorter than the execution window.")
    if anchor_steps and (blend_steps or temporal_ensemble or chunk_ensemble_coeff is not None):
        raise ValueError("Use command anchoring with ordinary ACT execution and no chunk blending.")
    if chunk_ensemble_coeff is not None:
        if not math.isfinite(chunk_ensemble_coeff):
            raise ValueError("--chunk-ensemble-coeff must be finite")
        if temporal_ensemble or blend_steps:
            raise ValueError("Use fixed-window ensembling with --chunk-blend-steps 0 and ordinary ACT execution.")
        if not 1 < execute < policy.config.chunk_size:
            raise ValueError("Fixed-window ensembling needs 1 < execution steps < prediction steps.")
    blend_weights = chunk_blend_weights(policy.config, blend_steps, blend_curve)
    policy.reset()
    obs = env.reset(seed=seed)
    tip_history = None
    if policy.config.type == "act_history":
        from action_history import HISTORY_KEY, HISTORY_STEPS, history_features

        tip_history = deque([obs["tip_xy"].copy()], maxlen=HISTORY_STEPS + 1)
    peak = obs["coverage"]
    previous_chunk = chunk = None
    previous_command = None
    active_chunks = deque()
    if trace_rows is not None:
        stick_geoms = {env.model.geom(name).id for name in ("stick", "stick_tip")}
        block_geoms = {env.model.geom(name).id for name in ("t_block_bar", "t_block_stem")}
    with torch.inference_mode():
        for step in range(steps):
            index = step % execute
            if index == 0:
                batch = {}
                for key, value in capture(obs["tip_xy"]).items():
                    tensor = torch.from_numpy(value)
                    if key == IMAGE_KEY:
                        tensor = tensor.permute(2, 0, 1).float().div(255)
                    batch[key] = tensor.unsqueeze(0).to(policy.config.device)
                if tip_history is not None:
                    history = history_features(
                        torch.as_tensor(obs["tip_xy"], dtype=torch.float32),
                        torch.as_tensor(tip_history[0], dtype=torch.float32),
                        torch.as_tensor(obs["cmd_xy"], dtype=torch.float32),
                        torch.tensor(len(tip_history) == tip_history.maxlen),
                    )
                    batch[HISTORY_KEY] = history.unsqueeze(0).to(policy.config.device)
            elif record_video:
                capture(obs["tip_xy"])
            weight = 1.0
            if temporal_ensemble:
                prediction = policy.predict_action_chunk(batch)
                raw = prediction[0, 0].cpu().numpy()
                target = policy.temporal_ensembler.update(prediction)[0].cpu().numpy()
            elif chunk_ensemble_coeff is not None:
                if index == 0:
                    chunk = policy.predict_action_chunk(batch)[0].cpu().numpy()
                    active_chunks.append((step, chunk))
                while step - active_chunks[0][0] >= policy.config.chunk_size:
                    active_chunks.popleft()
                # A prediction made at start covers the current step at index step - start.
                aligned = [prediction[step - start] for start, prediction in active_chunks]
                ranks = np.arange(len(aligned))
                if chunk_ensemble_coeff < 0:
                    ranks -= ranks[-1]
                weights = np.exp(-chunk_ensemble_coeff * ranks)
                raw = aligned[-1]
                target = np.average(aligned, axis=0, weights=weights).astype(raw.dtype, copy=False)
                weight = weights[-1] / weights.sum()
            elif blend_steps:
                if index == 0:
                    previous_chunk = chunk
                    chunk = policy.predict_action_chunk(batch)[0].cpu().numpy()
                raw = target = chunk[index]
                if previous_chunk is not None and index < blend_steps:
                    # The old block's unexecuted suffix predicts the same absolute timesteps.
                    weight = blend_weights[index]
                    target = (1 - weight) * previous_chunk[execute + index] + weight * raw
            elif anchor_steps:
                if index == 0:
                    chunk = policy.predict_action_chunk(batch)[0].cpu().numpy()
                    if step:
                        anchor_position = obs["cmd_xy"]
                        anchor_delta = stride * (anchor_position - previous_command)
                raw = target = chunk[index]
                if step >= execute and index < anchor_steps:
                    # The first setpoint continues the last dispatched velocity; the correction
                    # vanishes at index anchor_steps with a zero slope in the blend weight.
                    fraction = index / anchor_steps
                    weight = fraction**2 * (3 - 2 * fraction)
                    continuation = anchor_position + (index + 1) * anchor_delta
                    target = (1 - weight) * continuation + weight * raw
            else:
                raw = target = policy.select_action(batch)[0].cpu().numpy()
            for substep in range(stride):
                if anchor_steps:
                    previous_command = obs["cmd_xy"]
                obs = env.step(target)
                if tip_history is not None and substep == stride - 1:
                    tip_history.append(obs["tip_xy"].copy())
                peak = max(peak, obs["coverage"])
                if trace_rows is not None:
                    contact = any(
                        c.efc_address >= 0 and (
                            (c.geom1 in stick_geoms and c.geom2 in block_geoms) or
                            (c.geom2 in stick_geoms and c.geom1 in block_geoms)
                        )
                        for c in env.data.contact
                    )
                    tick = step * stride + substep
                    trace_rows.append((tick, (tick + 1) / env.control_hz, int(index == 0 and substep == 0), weight,
                                       *raw, *target, *obs["cmd_xy"], *obs["tip_xy"], *obs["block_pose"],
                                       obs["coverage"], int(contact)))
                if obs["success"]:
                    if record_video:
                        capture(obs["tip_xy"])
                    return obs, peak
        if record_video:
            capture(obs["tip_xy"])
    return obs, peak


def write_trace(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(TRACE_COLUMNS)
        writer.writerows(rows)


def add_chunk_arguments(parser):
    parser.add_argument("--action-steps", type=int, help="Execute this many actions before predicting a new chunk")
    parser.add_argument("--chunk-blend-steps", type=int, default=0,
                        help="Blend this many matching timesteps at each chunk boundary (default: 0)")
    parser.add_argument("--chunk-blend-curve", choices=("linear", "cosine"), default="linear",
                        help="Ramp the new chunk's weight across the overlap (default: linear)")
    parser.add_argument("--chunk-anchor-steps", type=int, default=0,
                        help="Blend the first steps from the last dispatched command and velocity (default: 0)")
    parser.add_argument("--temporal-ensemble-coeff", type=float,
                        help="Enable original ACT temporal ensembling, predicting at every policy step (e.g. 0.01)")
    parser.add_argument("--chunk-ensemble-coeff", type=float,
                        help="Exponentially ensemble overlapping ACT predictions at a fixed window (e.g. 0.01)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=PANDA_SOURCE, help="Panda Push-T scene directory")
    parser.add_argument("--episode", type=Path, default=PANDA_EXAMPLE,
                        help="HDF5 with scene and camera settings")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--replay", action="store_true", help="Run the recorded commands from the initial state")
    mode.add_argument("--replay-actions", action="store_true", help="Replay the exported action targets")
    mode.add_argument("--checkpoint", type=Path, help="ACT checkpoint's pretrained_model directory")
    parser.add_argument("--fps", type=int, help=f"Replay frequency (default: {FPS} Hz) or legacy checkpoint frequency")
    parser.add_argument("--seed", type=int, default=42, help="New layout for policy evaluation")
    parser.add_argument("--steps", type=int, help="Maximum policy steps (default: 40 s at the checkpoint frequency)")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--video", type=Path, help="Optional new MP4 path")
    add_chunk_arguments(parser)
    parser.add_argument("--trace", type=Path, help="Optional new per-control-step policy CSV path")
    args = parser.parse_args()
    if (args.steps is not None and args.steps < 1) or args.seed < 0:
        parser.error("--steps must be positive and --seed nonnegative")
    if args.checkpoint is None and (args.action_steps is not None or args.chunk_blend_steps
                                    or args.chunk_blend_curve != "linear"
                                    or args.temporal_ensemble_coeff is not None
                                    or args.chunk_ensemble_coeff is not None or args.chunk_anchor_steps or args.trace):
        parser.error("ACT chunk arguments and --trace require --checkpoint")
    if args.chunk_blend_steps < 0:
        parser.error("--chunk-blend-steps must be nonnegative")
    if args.trace and args.trace.exists():
        parser.error(f"Choose a new trace path: {args.trace}")

    try:
        use_source(args.source)
        from pusht.recorder import load_episode

        episode = load_episode(args.episode)
        metadata = checkpoint_metadata(args.checkpoint, args.fps) if args.checkpoint else {
            "fps": FPS if args.fps is None else args.fps,
        }
        fps, camera = metadata["fps"], metadata.get("camera", CAMERA)
        controls_per_action(episode["attrs"]["control_hz"], fps)
        policy = load_policy(args.checkpoint, args.device, args.action_steps,
                             temporal_ensemble_coeff=args.temporal_ensemble_coeff) if args.checkpoint else None
        env, renderer = make_environment(episode, camera=camera, camera_config=metadata.get("camera_config"))
        writer = None
        trace_rows = [] if args.trace else None
        try:
            if args.video:
                import cv2

                if args.video.exists():
                    raise ValueError(f"Choose a new video path: {args.video}")
                args.video.parent.mkdir(parents=True, exist_ok=True)
                writer = cv2.VideoWriter(
                    str(args.video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (IMAGE_SIZE, IMAGE_SIZE),
                )
                if not writer.isOpened():
                    raise ValueError(f"Cannot open MP4 writer: {args.video}")

            def capture(tip_xy):
                frame = policy_observation(env, renderer, tip_xy, camera=camera)
                if writer is not None:
                    writer.write(cv2.cvtColor(frame[IMAGE_KEY], cv2.COLOR_RGB2BGR))
                return frame

            if policy is None:
                obs, peak = replay(
                    env, episode, capture if writer is not None else lambda _: None,
                    fps=fps, replay_actions=args.replay_actions,
                )
            else:
                obs, peak = run_policy(env, policy, args.seed, args.steps or 40 * fps, capture, fps=fps,
                                       blend_steps=args.chunk_blend_steps, blend_curve=args.chunk_blend_curve,
                                       chunk_ensemble_coeff=args.chunk_ensemble_coeff, anchor_steps=args.chunk_anchor_steps,
                                       trace_rows=trace_rows,
                                       record_video=writer is not None)
        finally:
            if writer is not None:
                writer.release()
            renderer.close()
        if args.trace:
            write_trace(args.trace, trace_rows)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(f"{fps} Hz | Success: {obs['success']} | peak coverage: {peak:.1%} | final coverage: {obs['coverage']:.1%}")


if __name__ == "__main__":
    main()
