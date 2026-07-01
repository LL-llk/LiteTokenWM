"""Shared cached latent-window helpers for RECON DINOv2 experiments."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from recon_latents.io import read_json


def nhwc_to_chw(frame: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(np.transpose(frame.astype(np.float32, copy=False), (2, 0, 1)))


class CachedLatentWindowDataset(Dataset):
    """In-memory window dataset for repeated small latent rollout experiments."""

    def __init__(self, latent_root: Path, split: str, history_len: int, horizon: int) -> None:
        self.latent_root = latent_root
        self.split = split
        self.history_len = history_len
        self.horizon = horizon
        self.metadata = read_json(latent_root / "metadata.json")
        self.splits = read_json(latent_root / "splits.json")
        allowed = set(self.splits[split])
        self.trajectories: list[dict[str, Any]] = []
        self.windows: list[tuple[int, int]] = []

        for traj in self.metadata["trajectories"]:
            if traj["trajectory_id"] not in allowed:
                continue
            with np.load(latent_root / "shards" / traj["shard_file"], allow_pickle=False) as shard:
                record = {
                    "trajectory_id": str(traj["trajectory_id"]),
                    "z": shard["patch_latents"].copy(),
                    "actions": shard["actions_continuous"].astype(np.float32, copy=True),
                }
            traj_index = len(self.trajectories)
            self.trajectories.append(record)
            max_start = len(record["z"]) - history_len - horizon
            for history_start in range(max_start + 1):
                self.windows.append((traj_index, history_start))

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        traj_index, history_start = self.windows[index]
        record = self.trajectories[traj_index]
        t = history_start + self.history_len - 1
        z_t = nhwc_to_chw(record["z"][t])
        z_future = np.stack(
            [nhwc_to_chw(frame) for frame in record["z"][t + 1 : t + self.horizon + 1]],
            axis=0,
        )
        actions = record["actions"][t : t + self.horizon]
        return {
            "z_t": torch.from_numpy(z_t),
            "z_future": torch.from_numpy(np.ascontiguousarray(z_future)),
            "actions": torch.from_numpy(np.ascontiguousarray(actions)),
            "trajectory_id": record["trajectory_id"],
            "timestep": int(t),
        }

    def all_actions(self) -> np.ndarray:
        return np.concatenate([record["actions"] for record in self.trajectories], axis=0)


def make_subset_thresholds(actions: np.ndarray) -> dict[str, float]:
    abs_dyaw = np.abs(actions[:, 2])
    dx = actions[:, 0]
    return {
        "abs_dyaw_median": float(np.median(abs_dyaw)),
        "abs_dyaw_p75": float(np.quantile(abs_dyaw, 0.75)),
        "abs_dyaw_p90": float(np.quantile(abs_dyaw, 0.90)),
        "dx_p25": float(np.quantile(dx, 0.25)),
        "dx_p75": float(np.quantile(dx, 0.75)),
    }
