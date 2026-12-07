"""Paired A2 fine-tuning from the recommended ACT, with frozen normalization."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from dynamic_view_act import BATCH_SIZE, SEED, STATE, batch_from, prepare_frames, reset_seed
from align_act_study import RECOMMENDED_HASH, sha256, write_json
from infer import load_policy
from residual_lift import append_csv


STEPS = 1400
SPLITS = {"original": (200, 9666), "augmented": (248, 13135)}


def normalization_hash(policy):
    digest = hashlib.sha256()
    stats = {key: tensor for key, tensor in policy.state_dict().items()
             if key.startswith(("normalize_", "unnormalize_"))}
    if len(stats) != 10:
        raise ValueError("Unexpected ACT normalization state.")
    for key, tensor in sorted(stats.items()):
        digest.update(key.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def prepare(args):
    for arm, (episodes, frames) in SPLITS.items():
        cache = args.cache / arm
        packed = cache / "frames.pt"
        if not packed.exists():
            prepare_frames(cache / "panda_lift", packed, expected_episodes=episodes, expected_frames=frames)
    a, b = (torch.load(args.cache / arm / "frames.pt", weights_only=True, mmap=True) for arm in SPLITS)
    n = len(a[STATE])
    if set(a) != set(b) or not all(torch.equal(value, b[key][:n]) for key, value in a.items()):
        raise ValueError("Augmented cache changed frames, actions or padding in the first 200 demonstrations.")
    print("PASS: all 9,666 original image/state/action frames and chunk boundaries are identical in both datasets.", flush=True)


def train(args):
    if sha256(args.weights) != RECOMMENDED_HASH:
        raise ValueError("Fine-tuning must start from the locked recommended ACT file.")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("The two arms require the same CUDA bf16 configuration.")
    args.output.mkdir(parents=True, exist_ok=False)
    reset_seed()
    policy = load_policy(args.weights, "cuda").train()
    for normalizer in (policy.normalize_inputs, policy.normalize_targets, policy.unnormalize_outputs):
        normalizer.requires_grad_(False)
    initial_hash = normalization_hash(policy)
    config = policy.config
    options = config.get_optimizer_preset()
    optimizer = torch.optim.AdamW(policy.get_optim_params(), lr=options.lr, betas=options.betas,
                                  eps=options.eps, weight_decay=options.weight_decay, fused=True)
    packed = torch.load(args.cache / args.arm / "frames.pt", weights_only=True, mmap=True)
    frames = {key: value.cuda() for key, value in packed.items()}
    offsets = torch.arange(config.chunk_size, device="cuda")
    stream = torch.Generator().manual_seed(SEED)
    order = hashlib.sha256()
    started = time.monotonic()
    count = len(frames[STATE])
    step = 0
    accumulated = []
    while step < STEPS:
        for indices in torch.randperm(count, generator=stream).split(BATCH_SIZE):
            order.update(indices.numpy().astype("<i8", copy=False).tobytes())
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss, terms = policy(batch_from(frames, indices.cuda(), offsets))
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), options.grad_clip_norm, error_if_nonfinite=True)
            optimizer.step()
            accumulated.append((float(loss.detach()), terms["l1_loss"], terms["kld_loss"]))
            step += 1
            if step % 100 == 0:
                average, l1, kl = map(float, np.mean(accumulated, axis=0))
                row = dict(step=step, loss=average, l1=l1, kl=kl, elapsed_s=time.monotonic()-started)
                append_csv(args.output / "training.csv", row)
                print(json.dumps(row), flush=True)
                accumulated.clear()
            if step == STEPS:
                break
    final_hash = normalization_hash(policy)
    if final_hash != initial_hash:
        raise RuntimeError("Continuation changed a normalization tensor.")
    checkpoint = args.output / "checkpoint"
    policy.save_pretrained(checkpoint)
    write_json(checkpoint / "experiment.json", {
        "variant": "original", "arm": args.arm, "steps": step, "seed": SEED, "batch_size": BATCH_SIZE,
        "precision": "CUDA bf16 autocast, FP32 parameters/AdamW", "fused_adamw": True,
        "lr": options.lr, "weight_decay": options.weight_decay, "grad_clip": options.grad_clip_norm,
        "starting_checkpoint_sha256": RECOMMENDED_HASH, "normalization_sha256": final_hash,
        "normalization_before_sha256": initial_hash, "samples_sha256": order.hexdigest(),
        "episodes": SPLITS[args.arm][0], "frames": count,
        "model_sha256": sha256(checkpoint / "model.safetensors"), "elapsed_s": time.monotonic()-started,
    })
    print(f"PASS: {args.arm} trained {step} steps with normalization SHA-256 {final_hash} unchanged.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "train"))
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--arm", choices=SPLITS)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.mode == "train" and (args.arm is None or args.weights is None or args.output is None):
        parser.error("train needs --arm, --weights and --output")
    (prepare if args.mode == "prepare" else train)(args)


if __name__ == "__main__":
    main()
