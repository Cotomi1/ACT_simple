"""Evaluate the submitted mixed-data 70k ACT with reversal-triggered recovery."""

from collections import deque
import math

import evaluate
from environment import IMAGE_KEY


HISTORY = 80
COOLDOWN = 40
NORMAL_STEPS = 40
RECOVERY_STEPS = 10


class ReversalWatch:
    def __init__(self, tip):
        self.points = deque([tuple(float(c) for c in tip)], maxlen=HISTORY + 1)
        self.distances = deque(maxlen=HISTORY)
        self.turns = deque()
        self.delta = 0.0, 0.0
        self.speed = 0.0

    def update(self, tip, step):
        x, y = map(float, tip)
        old_x, old_y = self.points[-1]
        dx, dy = x - old_x, y - old_y
        speed = math.hypot(dx, dy)
        prior_x, prior_y = self.delta
        reverse = (speed >= .0002 and self.speed >= .0002
                   and dx * prior_x + dy * prior_y <= -.5 * speed * self.speed)
        self.delta = dx, dy
        self.speed = speed
        self.points.append((x, y))
        self.distances.append(speed)
        if not reverse:
            return False
        while self.turns and self.turns[0] <= step - HISTORY:
            self.turns.popleft()
        self.turns.append(step)
        if len(self.turns) < 2 or len(self.distances) < HISTORY:
            return False
        path = sum(self.distances)
        start_x, start_y = self.points[0]
        return path >= .006 and math.hypot(x - start_x, y - start_y) <= .55 * path


def run_submission(env, policy, seed, steps, capture, *, fps, trace_rows, blend_steps,
                   blend_curve, chunk_ensemble_coeff, anchor_steps):
    import torch

    config = policy.config
    if (config.chunk_size, config.n_action_steps, fps, env.control_hz) != (90, NORMAL_STEPS, 50, 50):
        raise ValueError("Use the original 90-query checkpoint with --action-steps 40 in the 50 Hz scene.")
    if blend_steps or chunk_ensemble_coeff is not None or anchor_steps or config.temporal_ensemble_coeff is not None:
        raise ValueError("The submission uses hard switching and reversal-triggered recovery.")
    obs = env.reset(seed=seed)
    peak = obs["coverage"]
    watch = ReversalWatch(obs["tip_xy"])
    stick = {env.model.geom(name).id for name in ("stick", "stick_tip")}
    block = {env.model.geom(name).id for name in ("t_block_bar", "t_block_stem")}
    pending = in_recovery = False
    next_query = 0
    last_activation = -COOLDOWN
    try:
        with torch.inference_mode():
            for step in range(steps):
                at_query = step == next_query
                if at_query:
                    in_recovery = pending
                    pending = False
                    execute = RECOVERY_STEPS if in_recovery else NORMAL_STEPS
                    config.n_action_steps = execute
                    policy.reset()
                    batch = {}
                    for key, value in capture(obs["tip_xy"]).items():
                        tensor = torch.from_numpy(value)
                        if key == IMAGE_KEY:
                            tensor = tensor.permute(2, 0, 1).float().div(255)
                        batch[key] = tensor.unsqueeze(0).to(config.device)
                    next_query = step + execute
                target = policy.select_action(batch)[0].cpu().numpy()
                obs = env.step(target)
                peak = max(peak, obs["coverage"])
                contact = any(c.efc_address >= 0 and (
                    (c.geom1 in stick and c.geom2 in block) or (c.geom2 in stick and c.geom1 in block)
                ) for c in env.data.contact)
                trace_rows.append((step, (step + 1) / fps, int(at_query), 1.0, *target, *target,
                                   *obs["cmd_xy"], *obs["tip_xy"], *obs["block_pose"], obs["coverage"], int(contact)))
                if obs["success"]:
                    break
                reversal = watch.update(obs["tip_xy"], step)
                if reversal and not in_recovery and step + 1 < steps and step - last_activation >= COOLDOWN:
                    pending = True
                    next_query = step + 1
                    last_activation = step
    finally:
        config.n_action_steps = NORMAL_STEPS
    return obs, peak


if __name__ == "__main__":
    evaluate.run_policy = run_submission
    evaluate.main()
