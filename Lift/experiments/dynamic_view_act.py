"""Train original and dynamically gated Lift ACT on the same sample stream."""

import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
import time

import draccus
import numpy as np
from PIL import Image
import pyarrow.parquet as pq
import torch
from torch import nn
from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
from lerobot.datasets.utils import dataset_to_policy_features
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTEncoder, ACTPolicy
from safetensors.torch import load_model

from correction import ACTION_STEPS
from data import DATASET_ID
from environment import CAMERAS
from residual_lift import append_csv


VIEWS = tuple(f"observation.images.{name}" for name in CAMERAS)
STATE = "observation.state"
CHECKPOINTS = (2500, 5000, 10000)
SEED = 1000
BATCH_SIZE = 8


class GatedEncoder(ACTEncoder):
    """Scale projected camera tokens just before the unchanged ACT encoder."""

    def __init__(self, config):
        super().__init__(config)
        self.view_gate = nn.Sequential(nn.LayerNorm(3 * config.dim_model),
                                       nn.Linear(3 * config.dim_model, 128), nn.GELU(), nn.Linear(128, 2))
        nn.init.zeros_(self.view_gate[-1].weight)
        nn.init.zeros_(self.view_gate[-1].bias)
        self.last_weights = None

    def forward(self, x, pos_embed=None, key_padding_mask=None):
        # ACT appends the equally sized camera token grids after latent and robot-state tokens.
        third_person, wrist = x[2:].chunk(2, dim=0)
        context = torch.cat((x[1], third_person.mean(dim=0), wrist.mean(dim=0)), dim=-1)
        weights = 2 * self.view_gate(context).float().softmax(dim=-1)
        if not self.training:
            self.last_weights = weights.detach()
        scale = weights.to(x.dtype)
        weighted = torch.cat((x[:2], third_person * scale[None, :, 0, None],
                              wrist * scale[None, :, 1, None]), dim=0)
        return super().forward(weighted, pos_embed=pos_embed, key_padding_mask=key_padding_mask)


def build_policy(config, gated, dataset_stats=None):
    policy = ACTPolicy(config, dataset_stats=dataset_stats)
    if gated:
        if tuple(config.image_features) != VIEWS or not config.robot_state_feature or config.env_state_feature:
            raise ValueError("Expected the two equally sized Lift views in third-person/wrist order and robot state.")
        # Preserve both the original encoder parameters and the random stream of the shared ACT.
        with torch.random.fork_rng(devices=[]):
            replacement = GatedEncoder(config)
        replacement.load_state_dict(policy.model.encoder.state_dict(), strict=False)
        policy.model.encoder = replacement
    return policy


def get_config(meta, device):
    features = dataset_to_policy_features(meta.features)
    return ACTConfig(device=device, pretrained_backbone_weights=None, push_to_hub=False,
                     input_features={key: features[key] for key in (STATE, *VIEWS)},
                     output_features={"action": features["action"]})


def init_digest(policy):
    digest = hashlib.sha256()
    for key, tensor in policy.state_dict().items():
        if ".view_gate." not in key:
            digest.update(key.encode())
            digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def prepare_frames(cache, path, *, expected_episodes=200, expected_frames=9666):
    """Decode a one-pass uint8 cache from the verified, read-only Parquet files."""
    info = json.loads((cache / "meta" / "info.json").read_text(encoding="utf-8"))
    if (info["total_episodes"], info["total_frames"], info["total_videos"], info["fps"]) != (
        expected_episodes, expected_frames, 0, 20
    ):
        raise ValueError(f"Unexpected Panda Lift dataset for {expected_episodes} episodes / {expected_frames} frames.")
    count = info["total_frames"]
    states = np.empty((count, 9), dtype=np.float32)
    actions = np.empty((count, 7), dtype=np.float32)
    episode_end = np.empty(count, dtype=np.int64)
    views = {key: np.empty((count, 3, 84, 84), dtype=np.uint8) for key in VIEWS}
    files = sorted(cache.glob("data/chunk-*/*.parquet"))
    assert len(files) == info["total_episodes"]
    cursor = 0
    for file in files:
        table = pq.read_table(file, columns=["index", STATE, "action", *VIEWS])
        end = cursor + len(table)
        np.testing.assert_array_equal(table["index"].to_numpy(), np.arange(cursor, end))
        states[cursor:end] = table[STATE].to_pylist()
        actions[cursor:end] = table["action"].to_pylist()
        episode_end[cursor:end] = end - 1
        for key in VIEWS:
            for index, encoded in enumerate(table[key].to_pylist(), cursor):
                with Image.open(BytesIO(encoded["bytes"])) as image:
                    views[key][index] = np.asarray(image.convert("RGB")).transpose(2, 0, 1)
        cursor = end
    assert cursor == count
    packed = {STATE: states, "action": actions, "end": episode_end, **views}
    temporary = path.with_suffix(".partial")
    torch.save({key: torch.from_numpy(value) for key, value in packed.items()}, temporary)
    temporary.replace(path)
    print(f"Linux cache prepared with {cursor} observations from {len(files)} episodes.", flush=True)


def batch_from(frames, indices, offsets):
    query = indices[:, None] + offsets[None]
    last = frames["end"][indices, None]
    return {STATE: frames[STATE][indices], "action": frames["action"][torch.minimum(query, last)],
            "action_is_pad": query > last, **{key: frames[key][indices].float().div_(255) for key in VIEWS}}


def reset_seed():
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)


def smoke(args, meta, frames, config):
    # Check the exact cached target/padding and camera decoding against the pinned official loader.
    standard = LeRobotDataset(DATASET_ID, root=args.cache,
                             delta_timestamps={"action": [tick / meta.fps for tick in range(config.chunk_size)]})
    indices = torch.tensor([0, int(frames["end"][0]), 4123, len(standard) - 1])
    sample = batch_from(frames, indices, torch.arange(config.chunk_size))
    for row, index in enumerate(indices.tolist()):
        expected = standard[index]
        for key, value in sample.items():
            torch.testing.assert_close(value[row], expected[key], atol=0, rtol=0)
    outputs, hashes = [], []
    batch = {key: value[:2].cuda() for key, value in sample.items()}
    for gated in (False, True):
        reset_seed()
        model = build_policy(config, gated, meta.stats).cuda()
        hashes.append(init_digest(model))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            outputs.append(model.predict_action_chunk(batch).float().cpu())
            if gated:
                assert torch.equal(model.model.encoder.last_weights.cpu(), torch.ones(2, 2))
        model.train()
        reset_seed()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, _ = model(batch)
        loss.backward()
        assert torch.isfinite(loss) and model.model.action_head.weight.grad.isfinite().all()
        if gated:
            gradient = model.model.encoder.view_gate[-1].weight.grad
            assert gradient.isfinite().all() and gradient.abs().sum() > 0
        del model
    assert hashes[0] == hashes[1]
    torch.testing.assert_close(outputs[0], outputs[1], atol=0, rtol=0)
    print(f"PASS: cache matches LeRobot, identical shared initialization {hashes[0]}, "
          "neutral (1,1) produces identical actions, bf16 backward reaches both cameras' gate.", flush=True)


def train(args, meta, packed, config):
    args.output.mkdir(parents=True, exist_ok=False)
    reset_seed()
    policy = build_policy(config, args.model == "gated", meta.stats).cuda().train()
    initial = init_digest(policy)
    opts = config.get_optimizer_preset()
    optimizer = torch.optim.AdamW(policy.get_optim_params(), lr=opts.lr, betas=opts.betas,
                                  eps=opts.eps, weight_decay=opts.weight_decay, fused=True)
    frames = {key: value.cuda() for key, value in packed.items()}
    offsets = torch.arange(config.chunk_size, device="cuda")
    stream = torch.Generator().manual_seed(SEED)
    order = hashlib.sha256()
    size = len(frames[STATE])
    config.use_amp = True
    metadata = {"variant": args.model, "seed": SEED, "steps": CHECKPOINTS[-1], "batch_size": BATCH_SIZE,
                "shared_initial_sha256": initial, "precision": "CUDA bf16 autocast, FP32 parameters/AdamW",
                "pretrained_backbone": False, "fused_adamw": True, "frames": size,
                "optimizer_lr": opts.lr, "weight_decay": opts.weight_decay, "gradient_clip": opts.grad_clip_norm,
                "parameters": sum(parameter.numel() for parameter in policy.parameters() if parameter.requires_grad)}
    print(json.dumps(metadata), flush=True)
    update = 0
    rolling = []
    started = time.monotonic()
    while update < CHECKPOINTS[-1]:
        for indices in torch.randperm(size, generator=stream).split(BATCH_SIZE):
            order.update(indices.numpy().astype("<i8", copy=False).tobytes())
            batch = batch_from(frames, indices.cuda(), offsets)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss, terms = policy(batch)
            loss.backward()
            norm = nn.utils.clip_grad_norm_(policy.parameters(), opts.grad_clip_norm, error_if_nonfinite=True)
            optimizer.step()
            rolling.append((float(loss.detach()), terms["l1_loss"], terms["kld_loss"], float(norm)))
            update += 1
            if update % 100 == 0:
                loss_avg, l1, kl, grad = np.mean(rolling, axis=0)
                row = dict(step=update, loss=float(loss_avg), l1=float(l1), kl=float(kl), grad_norm=float(grad),
                           elapsed_s=time.monotonic() - started)
                append_csv(args.output / "training.csv", row)
                print(json.dumps(row), flush=True)
                rolling.clear()
            if update in CHECKPOINTS:
                folder = args.output / "checkpoints" / str(update)
                policy.save_pretrained(folder)
                (folder / "experiment.json").write_text(json.dumps({**metadata, "step": update,
                                                                    "sample_order_sha256": order.hexdigest()}, indent=2))
                print(f"Saved {args.model} checkpoint {update}.", flush=True)
            if update == CHECKPOINTS[-1]:
                break
    (args.output / "training_summary.json").write_text(json.dumps({**metadata, "sample_order_sha256": order.hexdigest(),
                                                                  "elapsed_s": time.monotonic() - started}, indent=2))


def load_experiment(checkpoint, device="cuda"):
    metadata = json.loads((checkpoint / "experiment.json").read_text())
    with (checkpoint / "config.json").open(encoding="utf-8") as file, draccus.config_type("json"):
        config = draccus.load(PreTrainedConfig, file)
    if not isinstance(config, ACTConfig):
        raise ValueError(f"Expected ACT configuration at {checkpoint}.")
    config.device = device
    config.n_action_steps = ACTION_STEPS
    policy = build_policy(config, metadata["variant"] == "gated")
    load_model(policy, checkpoint / "model.safetensors", strict=True)
    return policy.to(device).eval(), metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("smoke", "train"))
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--model", choices=("original", "gated"))
    args = parser.parse_args()
    if not torch.cuda.is_bf16_supported():
        parser.error("A CUDA device with native bfloat16 support is required.")
    if args.mode == "train" and (args.output is None or args.model is None):
        parser.error("Training requires --model and --output.")
    path = args.cache.parent / "panda_lift_frames.pt"
    if not path.exists():
        prepare_frames(args.cache, path)
    frames = torch.load(path, map_location="cpu", weights_only=True)
    meta = LeRobotDatasetMetadata(DATASET_ID, root=args.cache)
    config = get_config(meta, "cuda")
    (smoke if args.mode == "smoke" else train)(args, meta, frames, config)


if __name__ == "__main__":
    main()
