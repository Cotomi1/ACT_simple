"""Run the existing Lift trainer, saving each loss and every 5000th checkpoint."""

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
    config.save_freq = 5000
    with (config.output_dir.parent / f"{config.output_dir.name}_loss.csv").open(
        "x", newline="", encoding="utf-8", buffering=1
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow(("step", "loss", "l1_loss", "kl_loss"))

        def record_update(*args, **kwargs):
            metrics, parts = update(*args, **kwargs)
            writer.writerow((metrics.steps + 1, metrics.loss.val, parts["l1_loss"], parts["kld_loss"]))
            return metrics, parts

        trainer.update_policy = record_update
        train(config)


trainer.train = record_training
sys.argv = [str(lift / "train.py"), "--steps", "20000", "--batch-size", "8", "--device", "cuda",
            "--output", str(output)]
main()
