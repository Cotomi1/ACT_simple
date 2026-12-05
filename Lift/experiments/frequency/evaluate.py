"""Repeat the Lift action-horizon experiment at 50 Hz."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from action_step.evaluate import main


if __name__ == "__main__":
    main(control_hz=50, output=HERE / "results", figure_name="frequency_50hz_success.png")
