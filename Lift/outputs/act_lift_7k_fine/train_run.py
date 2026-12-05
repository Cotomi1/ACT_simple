"""Run the original Lift trainer and save checkpoints from 3000 to 7000."""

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
    config.save_freq = 1000
    config.save_checkpoint = False
    with (output.parent / f"{output.name}_loss.csv").open("x", newline="", encoding="utf-8", buffering=1) as file:
        writer = csv.writer(file)
        writer.writerow(("step", "loss", "l1_loss", "kl_loss"))

        def record_update(*args, **kwargs):
            metrics, parts = update(*args, **kwargs)
            step = metrics.steps + 1
            if step == 3000:
                config.save_checkpoint = True
            writer.writerow((step, metrics.loss.val, parts["l1_loss"], parts["kld_loss"]))
            return metrics, parts

        trainer.update_policy = record_update
        train(config)


trainer.train = record_training
sys.argv = [str(lift / "train.py"), "--steps", "7000", "--batch-size", "8", "--device", "cuda",
            "--output", str(output)]
main()
