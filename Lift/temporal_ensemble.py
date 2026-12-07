"""ACT's 50% overlap controller from the Lift temporal-ensembling experiment."""

import math
from collections import deque


ENSEMBLE_COEFF = 0.01
FINAL_HORIZON = 20


class TemporalEnsemble:
    def __init__(self, policy, horizon=FINAL_HORIZON):
        if horizon < 2 or horizon % 2 or horizon > policy.config.chunk_size:
            raise ValueError("The 50% overlap horizon must be even and within the ACT output length.")
        self.policy = policy
        self.config = policy.config
        self.horizon = horizon
        self.stride = horizon // 2
        # Match the existing Lift experiment: action predictions are ranked from oldest to newest.
        self.new_weight = 1 / (1 + math.exp(ENSEMBLE_COEFF))
        self.chunks = deque(maxlen=2)
        self.reset()

    @property
    def needs_observation(self):
        return self.step % self.stride == 0

    def reset(self):
        self.policy.reset()
        self.chunks.clear()
        self.step = self.replans = self.blends = 0

    def select_action(self, batch):
        step = self.step
        if self.needs_observation:
            predictions = self.policy.predict_action_chunk(batch)
            if predictions.ndim != 3 or predictions.shape[1] != self.config.chunk_size:
                raise ValueError(f"Unexpected ACT chunk shape: {tuple(predictions.shape)}")
            self.chunks.append((step, predictions[:, :self.horizon].clone()))
            self.replans += 1
        start, newest = self.chunks[-1]
        action = newest[:, step - start]
        if len(self.chunks) == 2:
            start, oldest = self.chunks[0]
            action = oldest[:, step - start].lerp(action, self.new_weight)
            self.blends += 1
        self.step += 1
        return action


def observation_due(policy):
    if isinstance(policy, TemporalEnsemble):
        return policy.needs_observation
    return policy.config.temporal_ensemble_coeff is not None or not policy._action_queue
