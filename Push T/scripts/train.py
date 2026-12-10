"""Train LeRobot ACT at the frequency recorded in the Panda Push-T dataset."""

import argparse
from dataclasses import replace
import json
import logging
import math
import sys
from pathlib import Path

from data import DATASET_ID, DATASET_PATH, FEATURES, ROOT
from environment import CAMERA, FPS, IMAGE_KEY, IMAGE_SIZE, PUSHT_METADATA, STATE_KEY, controls_per_action
from infer import checkpoint_metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, help=f"Training dataset (fresh-run default: {DATASET_PATH})")
    parser.add_argument("--mixed-1068", action="store_true",
                        help="Use the verified 522 external + 546 human Push-T demonstrations")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "act_pusht")
    parser.add_argument("--steps", type=int, help="Total optimizer steps (fresh-run default: 10000)")
    parser.add_argument("--batch-size", type=int, help="Batch size (fresh-run default: 8; resume uses saved size)")
    parser.add_argument("--save-freq", type=int, help="Checkpoint interval in steps (fresh-run default: 20000)")
    parser.add_argument("--learning-rate", type=float, help="Override the ACT and backbone learning rates on a new run")
    start = parser.add_mutually_exclusive_group()
    start.add_argument("--resume", type=Path, help="Checkpoint directory with pretrained_model and training_state")
    start.add_argument("--init-from", type=Path, help="Start a new optimizer from an existing pretrained_model directory")
    parser.add_argument("--action-history", action="store_true",
                        help="Add short action history when initializing from a 50 Hz Push-T ACT checkpoint")
    parser.add_argument("--checkpoint-fps", type=int, help="Recorded training frequency for older checkpoints without pusht.json")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--chunk-size", type=int, help="Number of targets predicted at once (default: 2 s)")
    parser.add_argument("--action-steps", type=int, help="Targets executed before re-planning (default: about 0.5 s)")
    parser.add_argument("--no-pretrained-backbone", action="store_true", help="Skip the ResNet download")
    parser.add_argument("--fast-data", action="store_true",
                        help="Batch-read RGB and assemble ACT target chunks in memory")
    args = parser.parse_args()
    if any(value is not None and value < 1 for value in (args.steps, args.batch_size, args.save_freq)):
        parser.error("--steps, --batch-size and --save-freq must be positive")
    if args.learning_rate is not None and (not math.isfinite(args.learning_rate) or args.learning_rate <= 0
                                           or args.resume):
        parser.error("--learning-rate requires a new run and a positive finite rate")
    if args.action_history and not args.init_from:
        parser.error("--action-history requires --init-from")
    if (args.resume or args.init_from) and args.dataset is None:
        parser.error("Pass the intended --dataset when loading a checkpoint")
    if args.checkpoint_fps is not None and not (args.resume or args.init_from):
        parser.error("--checkpoint-fps requires --resume or --init-from")
    if args.output.exists():
        parser.error(f"Choose a new output directory: {args.output}")

    dataset = (args.dataset or DATASET_PATH).resolve()
    info_path = dataset / "meta" / "info.json"
    if not info_path.is_file():
        parser.error(f"Convert the dataset with data.py first: {info_path}")
    info = json.loads(info_path.read_text(encoding="utf-8"))
    if info["codebase_version"] != "v2.1" or any(
        name not in info["features"]
        or tuple(info["features"][name]["shape"]) != feature["shape"]
        or info["features"][name]["dtype"] != feature["dtype"]
        for name, feature in FEATURES.items()
    ):
        parser.error("Expected a LeRobot v2.1 Push-T dataset with RGB and 2D state/action")
    if args.mixed_1068 and (info["total_episodes"], info["total_frames"], info["fps"]) != (1068, 586916, 50):
        parser.error("--mixed-1068 expects the verified 1,068-episode, 586,916-frame, 50 Hz dataset")
    try:
        validate_training_sources(dataset, info["total_episodes"], mixed=args.mixed_1068)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    fps = info["fps"]
    metadata_path = dataset / "meta" / PUSHT_METADATA
    metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.is_file() else {"fps": fps}
    if metadata["fps"] != fps:
        parser.error(f"Dataset frequency differs between {info_path} and {metadata_path}")
    camera = metadata.get("camera", CAMERA)
    try:
        controls_per_action(FPS, fps)
    except ValueError as exc:
        parser.error(str(exc))
    import draccus
    import torch
    from lerobot.configs.default import DatasetConfig
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.configs.train import TRAIN_CONFIG_NAME, TrainPipelineConfig
    from lerobot.constants import (OPTIMIZER_PARAM_GROUPS, OPTIMIZER_STATE, PRETRAINED_MODEL_DIR, RNG_STATE,
                                   TRAINING_STATE_DIR, TRAINING_STEP)
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.scripts import train as trainer
    from lerobot.utils.train_utils import load_training_step
    from lerobot.utils.utils import init_logging

    from action_history import HistoryACTConfig, add_history_queries, make_history_policy

    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Check PyTorch and the NVIDIA driver, or pass --device cpu.")
    saved_config = resume_config_path = from_step = None
    if args.resume or args.init_from:
        weights_dir = args.resume.resolve() / PRETRAINED_MODEL_DIR if args.resume else args.init_from.resolve()
        for name in ("config.json", "model.safetensors"):
            if not (weights_dir / name).is_file():
                parser.error(f"Checkpoint is missing {weights_dir / name}")
        try:
            saved_fps = checkpoint_metadata(weights_dir, args.checkpoint_fps)["fps"]
        except ValueError as exc:
            parser.error(f"{exc} Use --checkpoint-fps when continuing training.")
        if saved_fps != fps:
            parser.error(f"Checkpoint frequency {saved_fps} Hz differs from dataset frequency {fps} Hz")
        if args.resume:
            resume_config_path = weights_dir / TRAIN_CONFIG_NAME
            state_dir = args.resume.resolve() / TRAINING_STATE_DIR
            required = (resume_config_path, *(state_dir / name for name in (
                TRAINING_STEP, OPTIMIZER_STATE, OPTIMIZER_PARAM_GROUPS, RNG_STATE)))
            for path in required:
                if not path.is_file():
                    parser.error(f"Resume needs {path}. Use --init-from for a weights-only checkpoint.")
            saved_config = TrainPipelineConfig.from_pretrained(resume_config_path)
            from_step = load_training_step(state_dir)
            if args.steps is None or args.steps <= from_step:
                parser.error(f"--steps must be a cumulative count greater than checkpoint step {from_step}")
            policy = saved_config.policy
        else:
            with (weights_dir / "config.json").open(encoding="utf-8") as file, draccus.config_type("json"):
                policy = draccus.load(PreTrainedConfig, file)
        if not isinstance(policy, ACTConfig) or (
            {name: tuple(f.shape) for name, f in policy.input_features.items()}
            != {IMAGE_KEY: (3, IMAGE_SIZE, IMAGE_SIZE), STATE_KEY: (2,)}
            or {name: tuple(f.shape) for name, f in policy.output_features.items()} != {"action": (2,)}
        ):
            parser.error("Expected ACT weights trained with the Push-T image, state and action features")
        if args.chunk_size not in (None, policy.chunk_size) or args.action_steps not in (None, policy.n_action_steps):
            parser.error("Continuation preserves the checkpoint's chunk size and action steps")
        if args.action_history and not isinstance(policy, HistoryACTConfig):
            policy = HistoryACTConfig.from_act(policy)
        policy.pretrained_path = weights_dir
        policy.device = args.device
        policy.pretrained_backbone_weights = None
        policy.push_to_hub = False
    else:
        chunk_size = 2 * fps if args.chunk_size is None else args.chunk_size
        action_steps = max(1, round(0.5 * fps)) if args.action_steps is None else args.action_steps
        if not 1 <= action_steps <= chunk_size:
            parser.error("Expected 1 <= --action-steps <= --chunk-size")
        policy = ACTConfig(device=args.device, chunk_size=chunk_size, n_action_steps=action_steps, push_to_hub=False)
        if args.no_pretrained_backbone:
            policy.pretrained_backbone_weights = None

    uses_history = isinstance(policy, HistoryACTConfig)
    if uses_history and fps != FPS:
        parser.error(f"ACT action history requires {FPS} Hz data")
    if args.learning_rate is not None:
        policy.optimizer_lr = policy.optimizer_lr_backbone = args.learning_rate
    steps = args.steps or 10_000
    settings = dict(
        dataset=DatasetConfig(repo_id=DATASET_ID, root=str(dataset), video_backend="pyav"),
        policy=policy,
        env=None,
        output_dir=args.output.resolve(),
        steps=steps,
        log_freq=min(200, steps - (from_step or 0)),
        batch_size=args.batch_size or (saved_config.batch_size if saved_config else 8),
        save_freq=args.save_freq or (saved_config.save_freq if saved_config else 20_000),
        num_workers=0,
    )
    config = replace(saved_config, **settings, resume=True) if saved_config else TrainPipelineConfig(**settings)
    config.wandb.enable = False
    init_logging()
    logging.info("Push-T at %s Hz, camera %s, predicting %s targets and executing %s",
                 fps, camera, policy.chunk_size, policy.n_action_steps)
    if from_step is not None:
        logging.info("Resuming step %d to cumulative step %d (adding %d updates)", from_step, steps, steps - from_step)
    elif args.init_from:
        logging.info("Starting a new optimizer from weights in %s", weights_dir)
    original_update = trainer.update_last_checkpoint
    original_make_dataset = trainer.make_dataset
    original_make_policy = trainer.make_policy
    original_argv = sys.argv

    def update_checkpoint(checkpoint_dir):
        metadata_file = checkpoint_dir / "pretrained_model" / PUSHT_METADATA
        metadata_file.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        if sys.platform == "win32":
            # Match Lift's workaround for the Windows checkpoint symlink.
            logging.info("Checkpoint: %s", checkpoint_dir)
        else:
            original_update(checkpoint_dir)

    trainer.update_last_checkpoint = update_checkpoint
    if uses_history:
        trainer.make_dataset = lambda cfg: add_history_queries(original_make_dataset(cfg))
        trainer.make_policy = lambda cfg, ds_meta: make_history_policy(cfg, ds_meta.stats)
    if args.fast_data:
        if config.dataset.episodes is not None or config.dataset.image_transforms.enable:
            parser.error("--fast-data requires a full dataset without image augmentation")
        from fast_push_t_dataset import FastPushTDataset

        prepared_dataset = trainer.make_dataset
        trainer.make_dataset = lambda cfg: FastPushTDataset(prepared_dataset(cfg), cfg.policy.chunk_size)
        logging.info("Using batched Push-T data loading")
    try:
        if resume_config_path:
            # LeRobot 0.3.3 validate() reads the checkpoint config path from argv.
            sys.argv = [original_argv[0], f"--config_path={resume_config_path}"]
        trainer.train(config)
    finally:
        sys.argv = original_argv
        trainer.update_last_checkpoint = original_update
        trainer.make_dataset = original_make_dataset
        trainer.make_policy = original_make_policy


def validate_training_sources(dataset, expected_count, *, mixed=False):
    manifest = dataset / "meta" / "source_episodes.json"
    if not manifest.is_file():
        raise ValueError(f"Training dataset needs a source manifest: {manifest}")
    sources = json.loads(manifest.read_text(encoding="utf-8"))
    if len(sources) != expected_count:
        raise ValueError(f"Source manifest must contain {expected_count} episodes: {manifest}")
    self_collected_dirs = {"self_collected", "published", "new_recordings", "raw_local"}
    for source in (sources[:522] if mixed else sources):
        raw_path = source.get("raw_path", "").replace("\\", "/")
        if source.get("raw_dir") in self_collected_dirs or self_collected_dirs.intersection(raw_path.split("/")):
            raise ValueError(f"Remove self-collected episodes before training: {manifest}")


if __name__ == "__main__":
    main()
