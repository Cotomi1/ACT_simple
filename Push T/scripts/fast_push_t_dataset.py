"""Batch the same Push-T samples as the upstream per-item loader."""

import numpy as np
import torch

from environment import IMAGE_KEY, STATE_KEY


class FastPushTDataset:
    """Read RGB and temporal queries in batches instead of once per sample."""

    def __init__(self, dataset, chunk_size):
        if dataset.meta.info["features"][IMAGE_KEY]["dtype"] != "image":
            raise ValueError("Batched loading needs embedded RGB frames.")
        deltas = dataset.delta_indices or {}
        action_deltas = deltas.get("action")
        consecutive = list(range(chunk_size))
        supported = (consecutive, [-1] + consecutive)
        if action_deltas is None or [int(delta) for delta in action_deltas] not in supported:
            raise ValueError("Batched loading needs consecutive ACT action targets.")
        unexpected = set(deltas) - {STATE_KEY, "action"}
        if unexpected:
            raise ValueError(f"Unsupported temporal queries: {sorted(unexpected)}")

        self.meta = dataset.meta
        self.num_frames = dataset.num_frames
        self.num_episodes = dataset.num_episodes
        rows = dataset.hf_dataset.with_format(None)
        self.images = rows.select_columns([IMAGE_KEY])
        self.states = torch.tensor(rows[STATE_KEY], dtype=torch.float32)
        self.actions = torch.tensor(rows["action"], dtype=torch.float32)
        self.episode_of_frame = torch.tensor(rows["episode_index"], dtype=torch.long)
        self.episode_start = dataset.episode_data_index["from"].long()
        self.episode_end = dataset.episode_data_index["to"].long()
        self.deltas = {
            key: torch.tensor([int(delta) for delta in value], dtype=torch.long)
            for key, value in deltas.items()
        }
        self.columns = {STATE_KEY: self.states, "action": self.actions}

    def __len__(self):
        return self.num_frames

    def _query(self, key, indices, starts, ends):
        # Mirror LeRobot: clamp the query inside the episode and mask what it clamped.
        positions = indices[:, None] + self.deltas[key][None, :]
        clipped = positions.clamp(min=starts[:, None], max=ends[:, None] - 1)
        padding = (positions < starts[:, None]) | (positions >= ends[:, None])
        values = self.columns[key][clipped]
        if values.shape[1] == 1:
            values = values[:, 0]
        if padding.shape[1] == 1:
            padding = padding[:, 0]
        return values, padding

    def __getitems__(self, indices):
        index = torch.as_tensor(indices, dtype=torch.long)
        episodes = self.episode_of_frame[index]
        starts = self.episode_start[episodes]
        ends = self.episode_end[episodes]
        images = self.images[index][IMAGE_KEY]
        images = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).float().div_(255)
        columns = {IMAGE_KEY: images}
        if STATE_KEY not in self.deltas:
            columns[STATE_KEY] = self.states[index]
        for key in self.deltas:
            values, padding = self._query(key, index, starts, ends)
            columns[key] = values
            columns[f"{key}_is_pad"] = padding
        return [{key: value[row] for key, value in columns.items()} for row in range(len(index))]

    def __getitem__(self, index):
        return self.__getitems__([index])[0]
