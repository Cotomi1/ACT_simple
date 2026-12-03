"""Train LeRobot ACT at the frequency recorded in the Panda Push-T dataset."""

import argparse
import json
import logging
import sys
from pathlib import Path

from data import DATASET_ID, DATASET_PATH, FEATURES, ROOT
from environment import CHECKPOINT_METADATA, FPS, controls_per_action


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    full_dataset = DATASET_PATH.with_name("all_sources")
    default_dataset = full_dataset if (full_dataset / "meta" / "info.json").is_file() else DATASET_PATH
    parser.add_argument("--dataset", type=Path, default=default_dataset, help=f"Training dataset (default: {default_dataset})")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "act_pusht")
    parser.add_argument("--steps", type=int, default=10_000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--chunk-size", type=int, help="Number of targets predicted at once (default: 2 s)")
    parser.add_argument("--action-steps", type=int, help="Targets executed before re-planning (default: about 0.5 s)")
    parser.add_argument("--no-pretrained-backbone", action="store_true", help="Skip the ResNet download")
    args = parser.parse_args()
    if min(args.steps, args.batch_size) < 1:
        parser.error("--steps and --batch-size must be positive")

    dataset = args.dataset.resolve()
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
        parser.error("Expected a LeRobot v2.1 Push-T dataset with overhead RGB and 2D state/action")
    fps = info["fps"]
    try:
        controls_per_action(FPS, fps)
    except ValueError as exc:
        parser.error(str(exc))
    chunk_size = 2 * fps if args.chunk_size is None else args.chunk_size
    action_steps = max(1, round(0.5 * fps)) if args.action_steps is None else args.action_steps
    if not 1 <= action_steps <= chunk_size:
        parser.error("Expected 1 <= --action-steps <= --chunk-size")

    import torch
    from lerobot.configs.default import DatasetConfig
    from lerobot.configs.train import TrainPipelineConfig
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.scripts import train as trainer
    from lerobot.utils.utils import init_logging

    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Check PyTorch and the NVIDIA driver, or pass --device cpu.")
    policy = ACTConfig(
        device=args.device, chunk_size=chunk_size, n_action_steps=action_steps,
        push_to_hub=False,
    )
    if args.no_pretrained_backbone:
        policy.pretrained_backbone_weights = None
    config = TrainPipelineConfig(
        dataset=DatasetConfig(repo_id=DATASET_ID, root=str(dataset), video_backend="pyav"),
        policy=policy,
        output_dir=args.output.resolve(),
        steps=args.steps,
        log_freq=min(200, args.steps),
        batch_size=args.batch_size,
        num_workers=0,
    )
    config.wandb.enable = False
    init_logging()
    logging.info("Push-T at %s Hz, predicting %s targets and executing %s", fps, chunk_size, action_steps)
    original_update = trainer.update_last_checkpoint

    def update_checkpoint(checkpoint_dir):
        metadata = checkpoint_dir / "pretrained_model" / CHECKPOINT_METADATA
        metadata.write_text(json.dumps({"fps": fps}) + "\n", encoding="utf-8")
        if sys.platform == "win32":
            # Match Lift's workaround for the Windows checkpoint symlink.
            logging.info("Checkpoint: %s", checkpoint_dir)
        else:
            original_update(checkpoint_dir)

    trainer.update_last_checkpoint = update_checkpoint
    try:
        trainer.train(config)
    finally:
        trainer.update_last_checkpoint = original_update


if __name__ == "__main__":
    main()
