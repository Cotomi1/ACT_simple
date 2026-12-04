"""Replay a recorded Panda Push-T episode or evaluate an ACT checkpoint."""

import argparse
import csv
import json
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


def load_policy(checkpoint, device, action_steps=None):
    import draccus
    import torch
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.policies.act.modeling_act import ACTPolicy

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
    if action_steps is not None:
        if not 1 <= action_steps <= config.chunk_size:
            raise ValueError(f"--action-steps must be between 1 and {config.chunk_size}")
        if config.temporal_ensemble_coeff is not None and action_steps != 1:
            raise ValueError("ACT temporal ensembling requires --action-steps 1")
        config.n_action_steps = action_steps
    config.device = device
    config.pretrained_backbone_weights = None
    return ACTPolicy.from_pretrained(checkpoint, config=config, strict=True)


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


def run_policy(env, policy, seed, steps, capture, *, fps=FPS, blend_steps=0, trace_rows=None,
               record_video=False):
    import torch

    stride = controls_per_action(env.control_hz, fps)
    execute = policy.config.n_action_steps
    if blend_steps and (policy.config.temporal_ensemble_coeff is not None or
                        not 1 <= blend_steps <= min(execute, policy.config.chunk_size - execute)):
        raise ValueError("Chunk blending requires an unensembled ACT queue and enough old predictions to overlap.")
    policy.reset()
    obs = env.reset(seed=seed)
    peak = obs["coverage"]
    previous_chunk = chunk = None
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
            elif record_video:
                capture(obs["tip_xy"])
            weight = 1.0
            if blend_steps:
                if index == 0:
                    previous_chunk = chunk
                    chunk = policy.predict_action_chunk(batch)[0].cpu().numpy()
                raw = target = chunk[index]
                if previous_chunk is not None and index < blend_steps:
                    # The old block's unexecuted suffix predicts the same absolute timesteps.
                    weight = (index + 1) / (blend_steps + 1)
                    target = (1 - weight) * previous_chunk[execute + index] + weight * raw
            else:
                raw = target = policy.select_action(batch)[0].cpu().numpy()
            for substep in range(stride):
                obs = env.step(target)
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
    parser.add_argument("--action-steps", type=int, help="Override the number of targets executed before re-planning")
    parser.add_argument("--chunk-blend-steps", type=int, default=0,
                        help="Blend matching timesteps at each ACT chunk boundary")
    parser.add_argument("--trace", type=Path, help="Optional new per-control-step policy CSV path")
    args = parser.parse_args()
    if (args.steps is not None and args.steps < 1) or args.seed < 0:
        parser.error("--steps must be positive and --seed nonnegative")
    if (args.action_steps is not None or args.chunk_blend_steps or args.trace) and args.checkpoint is None:
        parser.error("--action-steps, --chunk-blend-steps and --trace require --checkpoint")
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
        policy = load_policy(args.checkpoint, args.device, args.action_steps) if args.checkpoint else None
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
                                       blend_steps=args.chunk_blend_steps, trace_rows=trace_rows,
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
