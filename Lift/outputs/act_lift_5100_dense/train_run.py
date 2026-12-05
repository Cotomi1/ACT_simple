"""Run the original Lift trainer, saving weights only every 20 steps from 4900."""

import csv
import sys
from pathlib import Path

from lerobot.scripts import train as trainer

output = Path(sys.argv[1]).resolve()
lift = output.parents[1]
sys.path.insert(0, str(lift))
from train import main

train, update = trainer.train, trainer.update_policy


def record_training(config):
    config.save_freq = 20
    config.save_checkpoint = False
    with (output.parent / f"{output.name}_loss.csv").open("x", newline="", encoding="utf-8", buffering=1) as file:
        writer = csv.writer(file)
        writer.writerow(("step", "loss", "l1_loss", "kl_loss"))

        def record_update(*args, **kwargs):
            metrics, parts = update(*args, **kwargs)
            step = metrics.steps + 1
            if step == 4900:
                config.save_checkpoint = True
            writer.writerow((step, metrics.loss.val, parts["l1_loss"], parts["kld_loss"]))
            return metrics, parts

        trainer.update_policy = record_update
        train(config)


def save_weights(checkpoint, step, config, policy, *unused):
    # Keep weights and configuration; omit the optimizer and RNG state to save disk space.
    model = checkpoint / "pretrained_model"
    policy.save_pretrained(model)
    config.save_pretrained(model)


trainer.save_checkpoint = save_weights
trainer.train = record_training
sys.argv = [str(lift / "train.py"), "--steps", "5100", "--batch-size", "8", "--device", "cuda",
            "--output", str(output)]
main()
