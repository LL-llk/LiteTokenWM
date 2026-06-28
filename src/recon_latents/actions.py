"""Action utilities for RECON pose-derived transition controls."""

from __future__ import annotations

import numpy as np


DEFAULT_ATOMIC_LABELS = ["adjust left", "adjust right", "go forward", "turn left", "turn right"]


def wrap_to_pi(angle: np.ndarray) -> np.ndarray:
    """Wrap angles in radians to [-pi, pi)."""
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


def derive_continuous_actions(positions: np.ndarray, yaw: np.ndarray) -> np.ndarray:
    """Return [dx_local, dy_local, dyaw] for each transition t -> t + 1."""
    positions = np.asarray(positions, dtype=np.float32)
    yaw = np.asarray(yaw, dtype=np.float32)
    if positions.ndim != 2 or positions.shape[1] != 2:
        raise ValueError(f"positions must have shape [T, 2], got {positions.shape}")
    if yaw.ndim != 1 or len(yaw) != len(positions):
        raise ValueError(f"yaw must have shape [T] matching positions, got {yaw.shape}")
    if len(positions) < 2:
        return np.zeros((0, 3), dtype=np.float32)

    delta_global = positions[1:] - positions[:-1]
    cos_yaw = np.cos(yaw[:-1])
    sin_yaw = np.sin(yaw[:-1])
    dx_local = cos_yaw * delta_global[:, 0] + sin_yaw * delta_global[:, 1]
    dy_local = -sin_yaw * delta_global[:, 0] + cos_yaw * delta_global[:, 1]
    delta_yaw = wrap_to_pi(yaw[1:] - yaw[:-1])
    return np.stack([dx_local, dy_local, delta_yaw], axis=1).astype(np.float32)


def one_hot_atomic_labels(labels: list[str], vocab: list[str] | None = None) -> tuple[np.ndarray, list[str]]:
    """Encode atomic labels as one-hot rows and return the vocabulary used."""
    if vocab is None:
        vocab = list(DEFAULT_ATOMIC_LABELS)
        for label in sorted(set(labels)):
            if label not in vocab:
                vocab.append(label)
    label_to_index = {label: i for i, label in enumerate(vocab)}
    one_hot = np.zeros((len(labels), len(vocab)), dtype=np.float32)
    for i, label in enumerate(labels):
        if label not in label_to_index:
            raise ValueError(f"unknown atomic label {label!r}; known labels={vocab}")
        one_hot[i, label_to_index[label]] = 1.0
    return one_hot, vocab
