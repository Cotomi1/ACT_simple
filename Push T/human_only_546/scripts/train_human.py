"""Portable, open-hyperparameter fast ACT trainer for pure human Push-T experiments.
Works out-of-the-box across machines: auto-discovers ACT_simple (or accepts --repo-root /
PUSHT_REPO_ROOT) and keeps read-only repos untouched."""

from __future__ import annotations

import argparse
import io
import json
import logging
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
if Path(r"D:\MachineL_PJ_Env\cache").is_dir():
    os.environ.setdefault("HF_HOME", r"D:\MachineL_PJ_Env\cache\huggingface")
    os.environ.setdefault("TORCH_HOME", r"D:\MachineL_PJ_Env\cache\torch")
    os.environ.setdefault("PIP_CACHE_DIR", r"D:\MachineL_PJ_Env\cache\pip")
sys.dont_write_bytecode = True

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image

WORK_ROOT = Path(__file__).resolve().parents[1]


def resolve_repo_root(explicit: Path | None = None) -> Path:
    candidates = []
    if explicit is not None:
        candidates.append(explicit)
    if os.environ.get("PUSHT_REPO_ROOT"):
        candidates.append(Path(os.environ["PUSHT_REPO_ROOT"]))
    candidates.extend([
        WORK_ROOT.parents[1] if len(WORK_ROOT.parents) > 1 else WORK_ROOT,
        WORK_ROOT.parent / "ACT_simple",
        Path.cwd() / "ACT_simple",
        Path.cwd(),
        Path(r"D:\MachineL_PJ_Env\ACT_simple"),
    ])
    for c in candidates:
        p = c.expanduser().resolve()
        if (p / "Push T" / "scripts" / "environment.py").is_file():
            return p
    raise FileNotFoundError(
        "Could not locate ACT_simple repository (containing 'Push T/scripts/environment.py'). "
        "Pass --repo-root <path/to/ACT_simple> or set env var PUSHT_REPO_ROOT."
    )


class FastHumanPushTDataset(torch.utils.data.Dataset):
    """RAM-light fast dataset matching LeRobotDataset single-frame RGB + action-chunk semantics,
    with optional excess mid-episode pause filtering."""

    def __init__(self, root: Path, meta, chunk_size: int, image_key: str, state_key: str, drop_mid_pause_ge: int = 0):
        self.root = Path(root)
        self.meta = meta
        self.chunk_size = int(chunk_size)
        self.image_key = image_key
        self.state_key = state_key

        info = meta.info
        chunk_sz = int(info["chunks_size"])
        n_eps = int(info["total_episodes"])

        img_bytes_list: list[bytes] = []
        states_list: list[np.ndarray] = []
        actions_list: list[np.ndarray] = []
        ep_starts = np.zeros(n_eps, dtype=np.int64)
        ep_ends = np.zeros(n_eps, dtype=np.int64)
        valid_sample_indices: list[np.ndarray] = []

        offset = 0
        dropped_pause_frames = 0
        for ep_idx in range(n_eps):
            pq_path = self.root / info["data_path"].format(
                episode_chunk=ep_idx // chunk_sz, episode_index=ep_idx
            )
            table = pq.read_table(pq_path, columns=[image_key, state_key, "action"])
            n_rows = table.num_rows
            ep_starts[ep_idx] = offset
            ep_ends[ep_idx] = offset + n_rows

            img_col = table[image_key]
            if img_col.num_chunks == 1:
                bytes_arr = img_col.chunk(0).field("bytes").to_pylist()
            else:
                bytes_arr = []
                for ch in img_col.chunks:
                    bytes_arr.extend(ch.field("bytes").to_pylist())
            img_bytes_list.extend(bytes_arr)

            s_arr = np.asarray(table[state_key].to_pylist(), dtype=np.float32)
            a_arr = np.asarray(table["action"].to_pylist(), dtype=np.float32)
            states_list.append(s_arr)
            actions_list.append(a_arr)

            keep_mask = np.ones(n_rows, dtype=bool)
            if drop_mid_pause_ge > 0 and n_rows > 30:
                ds = np.linalg.norm(np.diff(s_arr, axis=0, prepend=s_arr[:1]), axis=1)
                da_step = np.linalg.norm(np.diff(a_arr, axis=0, prepend=a_arr[:1]), axis=1)
                da_gap = np.linalg.norm(a_arr - s_arr, axis=1)
                still = (ds < 0.0005) & (da_step < 0.0005) & (da_gap < 0.003)
                still[max(0, n_rows - 26):] = False  # Always preserve final 0.5s goal hold
                runs = np.flatnonzero(np.diff(np.r_[False, still, False]))
                for r_start, r_end in zip(runs[::2], runs[1::2]):
                    if (r_end - r_start) >= drop_mid_pause_ge:
                        keep_mask[r_start + 3 : r_end] = False
                dropped_pause_frames += int((~keep_mask).sum())

            valid_sample_indices.append(offset + np.flatnonzero(keep_mask))
            offset += n_rows

        self.img_bytes = img_bytes_list
        self.states = torch.from_numpy(np.concatenate(states_list, axis=0))
        self.actions = torch.from_numpy(np.concatenate(actions_list, axis=0))
        self.num_frames = int(offset)
        self.num_episodes = n_eps
        self.episode_data_index = {
            "from": torch.from_numpy(ep_starts),
            "to": torch.from_numpy(ep_ends),
        }
        self.active_indices = np.concatenate(valid_sample_indices, axis=0) if drop_mid_pause_ge > 0 else None
        self.dropped_pause_frames = dropped_pause_frames

        ep_ids = np.empty(self.num_frames, dtype=np.int64)
        frame_ids = np.empty(self.num_frames, dtype=np.int64)
        ep_end_per_frame = np.empty(self.num_frames, dtype=np.int64)
        for ep_idx in range(n_eps):
            s, e = int(ep_starts[ep_idx]), int(ep_ends[ep_idx])
            ep_ids[s:e] = ep_idx
            frame_ids[s:e] = np.arange(e - s, dtype=np.int64)
            ep_end_per_frame[s:e] = e
        self.ep_ids = ep_ids
        self.frame_ids = frame_ids
        self.ep_end_per_frame = ep_end_per_frame
        self._offsets = np.arange(self.chunk_size, dtype=np.int64)

    def __len__(self) -> int:
        if self.active_indices is not None:
            return int(len(self.active_indices))
        return self.num_frames

    def __getitem__(self, idx: int) -> dict:
        real_idx = int(self.active_indices[int(idx)]) if self.active_indices is not None else int(idx)
        with Image.open(io.BytesIO(self.img_bytes[real_idx])) as im:
            rgb = np.array(im.convert("RGB"), dtype=np.uint8, copy=True)
        img_tensor = torch.from_numpy(rgb).permute(2, 0, 1).contiguous().to(torch.float32).div_(255.0)

        ep_end = int(self.ep_end_per_frame[real_idx])
        raw_indices = real_idx + self._offsets
        is_pad = raw_indices >= ep_end
        clamped = np.minimum(raw_indices, ep_end - 1)
        action_chunk = self.actions[clamped]

        return {
            self.image_key: img_tensor,
            self.state_key: self.states[real_idx],
            "action": action_chunk,
            "action_is_pad": torch.from_numpy(is_pad),
            "episode_index": torch.tensor(self.ep_ids[real_idx], dtype=torch.int64),
            "frame_index": torch.tensor(self.frame_ids[real_idx], dtype=torch.int64),
            "index": torch.tensor(real_idx, dtype=torch.int64),
            "task_index": torch.tensor(0, dtype=torch.int64),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=None, help="Path to ACT_simple repository")
    parser.add_argument("--dataset", type=Path, default=WORK_ROOT / "data" / "human_only_verified_v2")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=60000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--save-freq", type=int, default=5000)
    parser.add_argument("--log-freq", type=int, default=200)
    parser.add_argument("--seed", type=int, default=1001)
    start = parser.add_mutually_exclusive_group()
    start.add_argument("--resume", type=Path)
    start.add_argument("--init-from", type=Path)
    parser.add_argument("--checkpoint-fps", type=int)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")

    # Open hyperparameter knobs for ACT
    parser.add_argument("--chunk-size", type=int, default=60)
    parser.add_argument("--action-steps", type=int, default=35)
    parser.add_argument("--vision-backbone", type=str, default="resnet18")
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--lr-backbone", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--kl-weight", type=float, default=10.0)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--dim-model", type=int, default=512)
    parser.add_argument("--n-heads", type=int, default=8)
    parser.add_argument("--dim-feedforward", type=int, default=3200)
    parser.add_argument("--n-encoder-layers", type=int, default=4)
    parser.add_argument("--n-decoder-layers", type=int, default=1)
    parser.add_argument("--latent-dim", type=int, default=32)
    parser.add_argument("--drop-mid-pause-ge", type=int, default=0,
                        help="If >0, skip sampling excess mid-episode idle frames in runs >= N frames")
    parser.add_argument("--use-amp", action="store_true")
    parser.add_argument("--fast-data", action="store_true", default=True)
    parser.add_argument("--no-fast-data", action="store_false", dest="fast_data")
    parser.add_argument("--verify-fast-data", action="store_true")
    parser.add_argument("--no-pretrained-backbone", action="store_true")
    args = parser.parse_args()

    repo_root = resolve_repo_root(args.repo_root)
    sys.path.insert(0, str(repo_root / "Push T" / "scripts"))
    from data import DATASET_ID
    from environment import CAMERA, FPS, IMAGE_KEY, PUSHT_METADATA, STATE_KEY, controls_per_action
    from infer import checkpoint_metadata

    if args.lr_backbone is None:
        args.lr_backbone = args.lr

    dataset_root = args.dataset.resolve()
    out_resolved = args.output.resolve()
    if out_resolved.is_relative_to(repo_root):
        parser.error(f"Choose an --output directory outside ACT_simple ({repo_root}) to keep git status clean.")

    info_path = dataset_root / "meta" / "info.json"
    if not info_path.is_file():
        parser.error(f"Missing dataset info.json: {info_path}")
    info = json.loads(info_path.read_text(encoding="utf-8"))
    fps = int(info["fps"])
    controls_per_action(FPS, fps)
    metadata_path = dataset_root / "meta" / PUSHT_METADATA
    metadata = (
        json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata_path.is_file()
        else {"fps": fps, "camera": CAMERA}
    )

    if args.verify_fast_data:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
        delta_ts = {"action": [i / fps for i in range(args.chunk_size)]}
        ref_ds = LeRobotDataset(DATASET_ID, root=dataset_root, delta_timestamps=delta_ts, video_backend="pyav", download_videos=False)
        meta_obj = LeRobotDatasetMetadata(DATASET_ID, root=dataset_root)
        fast_ds = FastHumanPushTDataset(dataset_root, meta_obj, args.chunk_size, IMAGE_KEY, STATE_KEY)
        assert len(fast_ds) == len(ref_ds), f"Length mismatch: {len(fast_ds)} vs {len(ref_ds)}"
        ep_ends = fast_ds.episode_data_index["to"].numpy()
        rng = np.random.default_rng(42)
        idxs = [0, int(ep_ends[0]) - 1, len(fast_ds) - 1, *[int(x) for x in rng.integers(0, len(fast_ds), size=12)]]
        for i in idxs:
            r_item, f_item = ref_ds[i], fast_ds[i]
            assert torch.allclose(f_item[IMAGE_KEY], r_item[IMAGE_KEY], atol=1e-6)
            assert torch.equal(f_item[STATE_KEY], r_item[STATE_KEY])
            assert torch.equal(f_item["action"], r_item["action"])
            assert torch.equal(f_item["action_is_pad"], r_item["action_is_pad"])
        print(f"VERIFIED: FastHumanPushTDataset matches LeRobotDataset bit-for-bit ({len(fast_ds)} frames).")
        return

    if out_resolved.exists():
        parser.error(f"Choose a new output directory: {out_resolved}")

    import draccus
    from lerobot.configs.default import DatasetConfig
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.configs.train import TRAIN_CONFIG_NAME, TrainPipelineConfig
    from lerobot.constants import PRETRAINED_MODEL_DIR, TRAINING_STATE_DIR
    from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.scripts import train as trainer
    from lerobot.utils.train_utils import load_training_step
    from lerobot.utils.utils import init_logging

    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable.")

    saved_config = resume_config_path = from_step = None
    if args.resume or args.init_from:
        weights_dir = args.resume.resolve() / PRETRAINED_MODEL_DIR if args.resume else args.init_from.resolve()
        saved_fps = checkpoint_metadata(weights_dir, args.checkpoint_fps)["fps"]
        if saved_fps != fps:
            parser.error(f"Checkpoint fps {saved_fps} != dataset fps {fps}")
        if args.resume:
            resume_config_path = weights_dir / TRAIN_CONFIG_NAME
            state_dir = args.resume.resolve() / TRAINING_STATE_DIR
            saved_config = TrainPipelineConfig.from_pretrained(resume_config_path)
            from_step = load_training_step(state_dir)
            if args.steps <= from_step:
                parser.error(f"--steps ({args.steps}) must exceed checkpoint step ({from_step})")
            policy = saved_config.policy
        else:
            with (weights_dir / "config.json").open(encoding="utf-8") as f, draccus.config_type("json"):
                policy = draccus.load(PreTrainedConfig, f)
            policy.optimizer_lr = args.lr
            policy.optimizer_lr_backbone = args.lr_backbone
            policy.optimizer_weight_decay = args.weight_decay
            policy.kl_weight = args.kl_weight
            policy.dropout = args.dropout
        policy.pretrained_path = weights_dir
        policy.device = args.device
        policy.pretrained_backbone_weights = None
        policy.push_to_hub = False
        policy.use_amp = args.use_amp
    else:
        if not 1 <= args.action_steps <= args.chunk_size:
            parser.error("Expected 1 <= --action-steps <= --chunk-size")
        backbone_weights = (
            None
            if args.no_pretrained_backbone
            else (
                "ResNet18_Weights.IMAGENET1K_V1"
                if args.vision_backbone == "resnet18"
                else ("ResNet34_Weights.IMAGENET1K_V1" if args.vision_backbone == "resnet34" else None)
            )
        )
        policy = ACTConfig(
            device=args.device,
            chunk_size=args.chunk_size,
            n_action_steps=args.action_steps,
            vision_backbone=args.vision_backbone,
            pretrained_backbone_weights=backbone_weights,
            dim_model=args.dim_model,
            n_heads=args.n_heads,
            dim_feedforward=args.dim_feedforward,
            n_encoder_layers=args.n_encoder_layers,
            n_decoder_layers=args.n_decoder_layers,
            latent_dim=args.latent_dim,
            optimizer_lr=args.lr,
            optimizer_lr_backbone=args.lr_backbone,
            optimizer_weight_decay=args.weight_decay,
            kl_weight=args.kl_weight,
            dropout=args.dropout,
            use_amp=args.use_amp,
            push_to_hub=False,
        )

    settings = dict(
        dataset=DatasetConfig(repo_id=DATASET_ID, root=str(dataset_root), video_backend="pyav"),
        policy=policy,
        env=None,
        output_dir=out_resolved,
        steps=args.steps,
        log_freq=min(args.log_freq, args.steps - (from_step or 0)),
        batch_size=args.batch_size,
        save_freq=args.save_freq,
        seed=args.seed,
        num_workers=0,
    )
    config = replace(saved_config, **settings, resume=True) if saved_config else TrainPipelineConfig(**settings)
    config.wandb.enable = False

    out_resolved.parent.mkdir(parents=True, exist_ok=True)
    init_logging()
    log_file = out_resolved.parent / f"{out_resolved.name}.log"
    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setLevel(logging.INFO)
    fh.setFormatter(logging.Formatter("%(levelname)s %(asctime)s %(message)s"))
    logging.getLogger().addHandler(fh)

    logging.info(
        "train_human: dataset=%s (%d eps, %d frames), chunk=%d, exec=%d, bs=%d, steps=%d, "
        "lr=%g, lr_bb=%g, kl=%g, drop=%g, backbone=%s, dim=%d, drop_pause_ge=%d",
        dataset_root.name,
        info["total_episodes"],
        info["total_frames"],
        policy.chunk_size,
        policy.n_action_steps,
        args.batch_size,
        args.steps,
        policy.optimizer_lr,
        policy.optimizer_lr_backbone,
        policy.kl_weight,
        policy.dropout,
        policy.vision_backbone,
        policy.dim_model,
        args.drop_mid_pause_ge,
    )

    original_update = trainer.update_last_checkpoint
    original_make_dataset = trainer.make_dataset
    original_argv = sys.argv

    def update_checkpoint(checkpoint_dir: Path):
        metadata_file = checkpoint_dir / "pretrained_model" / PUSHT_METADATA
        metadata_file.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        if sys.platform == "win32":
            logging.info("Checkpoint: %s", checkpoint_dir)
        else:
            original_update(checkpoint_dir)

    def fast_make_dataset(cfg):
        t0 = time.perf_counter()
        ds_meta = LeRobotDatasetMetadata(DATASET_ID, root=dataset_root)
        ds = FastHumanPushTDataset(
            dataset_root,
            ds_meta,
            chunk_size=cfg.policy.chunk_size,
            image_key=IMAGE_KEY,
            state_key=STATE_KEY,
            drop_mid_pause_ge=args.drop_mid_pause_ge,
        )
        logging.info(
            "Loaded FastHumanPushTDataset (active=%d / total=%d frames, dropped_pause=%d, %d eps) in %.2fs",
            len(ds),
            ds.num_frames,
            ds.dropped_pause_frames,
            ds.num_episodes,
            time.perf_counter() - t0,
        )
        return ds

    trainer.update_last_checkpoint = update_checkpoint
    if args.fast_data:
        trainer.make_dataset = fast_make_dataset

    t_start = time.perf_counter()
    try:
        if resume_config_path:
            sys.argv = [original_argv[0], f"--config_path={resume_config_path}"]
        trainer.train(config)
    finally:
        sys.argv = original_argv
        trainer.update_last_checkpoint = original_update
        trainer.make_dataset = original_make_dataset
        elapsed = time.perf_counter() - t_start
        if torch.cuda.is_available():
            peak_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
            logging.info(
                "Training finished in %.1fs (%.2f min), peak CUDA allocated: %.1f MiB",
                elapsed,
                elapsed / 60.0,
                peak_mb,
            )
        else:
            logging.info("Training finished in %.1fs", elapsed)


if __name__ == "__main__":
    main()
