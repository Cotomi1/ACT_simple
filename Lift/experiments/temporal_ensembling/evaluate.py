"""Compare 50%-overlap ACT temporal ensembling at 20 Hz."""

import sys
from pathlib import Path

from ensemble import TemporalEnsemble

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from action_step.evaluate import main


if __name__ == "__main__":
    main(output=HERE / "results", figure_name="temporal_ensembling_success.png",
         policy_wrapper=TemporalEnsemble, title="Temporal ensembling (50% overlap)",
         x_label="Prediction chunk length (n_action_steps)", reference_ylim=(0.832, 1.025))
