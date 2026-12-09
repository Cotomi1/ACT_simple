"""Provide recent executed commands and measured motion to the existing ACT state token."""

from dataclasses import dataclass, fields
import json

from safetensors.torch import load_model
import torch
from torch import nn
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy

from environment import STATE_KEY


HISTORY_KEY = "observation.action_history"
HISTORY_STEPS = 5


@PreTrainedConfig.register_subclass("act_history")
@dataclass
class HistoryACTConfig(ACTConfig):
    @classmethod
    def from_act(cls, config):
        return cls(**{field.name: getattr(config, field.name) for field in fields(ACTConfig) if field.init})


def add_history_queries(dataset):
    # LeRobot clamps temporal queries at the episode boundary and emits padding masks.
    dataset.delta_indices[STATE_KEY] = [-HISTORY_STEPS, 0]
    dataset.delta_indices["action"] = [-1, *dataset.delta_indices["action"]]
    dataset.delta_timestamps[STATE_KEY] = [i / dataset.fps for i in dataset.delta_indices[STATE_KEY]]
    dataset.delta_timestamps["action"] = [i / dataset.fps for i in dataset.delta_indices["action"]]
    return dataset


def history_features(tip, past_tip, last_command, valid):
    # Encode both XY differences in units of 5 cm, independently of checkpoint statistics.
    offsets = torch.cat((last_command - tip, tip - past_tip), dim=-1) / 0.05
    return torch.cat((offsets, valid.to(offsets.dtype).unsqueeze(-1)), dim=-1)


class HistoryStateProjection(nn.Linear):
    def __init__(self, original):
        super().__init__(original.in_features, original.out_features)
        self.weight = original.weight
        self.bias = original.bias
        self.history = nn.Sequential(nn.Linear(4, 64), nn.SiLU(), nn.Linear(64, original.out_features))
        nn.init.zeros_(self.history[-1].weight)
        nn.init.zeros_(self.history[-1].bias)

    def forward(self, state):
        current = state[..., : self.in_features]
        history = state[..., self.in_features : -1]
        valid = state[..., -1:]
        return super().forward(current) + self.history(history) * valid


def append_history(_model, args):
    (batch,) = args
    state = batch[STATE_KEY]
    return ({**batch, STATE_KEY: torch.cat((state, batch[HISTORY_KEY].to(state.dtype)), dim=-1)},)


def vae_current_state_only(projection, args):
    return (args[0][..., : projection.in_features],)


class HistoryACTPolicy(ACTPolicy):
    config_class = HistoryACTConfig
    name = "act_history"

    def __init__(self, config, dataset_stats=None):
        super().__init__(config, dataset_stats)
        with torch.random.fork_rng(devices=[]):
            self.model.encoder_robot_state_input_proj = HistoryStateProjection(
                self.model.encoder_robot_state_input_proj
            )
        self.model.register_forward_pre_hook(append_history)
        if config.use_vae:
            self.model.vae_encoder_robot_state_input_proj.register_forward_pre_hook(vae_current_state_only)

    def forward(self, batch):
        state = batch[STATE_KEY]
        action = batch["action"]
        action_pad = batch["action_is_pad"]
        valid = ~(batch[f"{STATE_KEY}_is_pad"][:, 0] | action_pad[:, 0])
        return super().forward({
            **batch,
            STATE_KEY: state[:, 1],
            "action": action[:, 1:],
            "action_is_pad": action_pad[:, 1:],
            HISTORY_KEY: history_features(state[:, 1], state[:, 0], action[:, 0], valid),
        })


def make_history_policy(config, dataset_stats):
    checkpoint = config.pretrained_path
    source_type = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))["type"]
    if source_type == HistoryACTPolicy.name:
        return HistoryACTPolicy.from_pretrained(checkpoint, config=config, dataset_stats=dataset_stats, strict=True)

    policy = HistoryACTPolicy(config, dataset_stats)
    missing, unexpected = load_model(policy, str(checkpoint / "model.safetensors"), strict=False)
    branch = "model.encoder_robot_state_input_proj.history."
    expected = {key for key in policy.state_dict() if key.startswith(branch)}
    if missing != expected or unexpected:
        raise ValueError(f"Checkpoint mismatch while adding ACT action history: {missing=}, {unexpected=}")
    return policy.to(config.device)
