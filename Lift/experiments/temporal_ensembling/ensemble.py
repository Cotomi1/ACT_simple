"""Overlap two ACT prediction windows without changing the underlying weights."""

import math
from collections import deque


ENSEMBLE_COEFF = 0.01


class TemporalEnsemble:
    def __init__(self, policy, horizon):
        if horizon < 2 or horizon % 2:
            raise ValueError("Use an even action chunk length for 50% overlap")
        self.policy = policy
        self.config = policy.config
        self.horizon = horizon
        self.stride = horizon // 2
        # ACT indexes exponential weights from the oldest prediction.
        self.new_weight = 1 / (1 + math.exp(ENSEMBLE_COEFF))
        self.chunks = deque(maxlen=2)

    def reset(self):
        self.policy.reset()
        self.chunks.clear()
        self.step = 0

    def select_action(self, batch):
        t = self.step
        if t % self.stride == 0:
            predictions = self.policy.predict_action_chunk(batch)[:, : self.horizon]
            self.chunks.append((t, predictions))

        start, newest = self.chunks[-1]
        action = newest[:, t - start]
        if len(self.chunks) == 2:
            start, oldest = self.chunks[0]
            action = oldest[:, t - start].lerp(action, self.new_weight)
        self.step += 1
        return action
