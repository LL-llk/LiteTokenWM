#!/usr/bin/env python3
"""Check RECON DINOv2 latent shards and write diagnostics."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import sys
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from recon_latents.io import read_json, write_json  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--latent-root", type=Path, default=Path("data/processed/recon_dinov2_vits14_224"))
    parser.add_argument("--history-len", type=int, default=1)
    parser.add_argument("--horizon", type=int, default=4)
    parser.add_argument("--report-path", type=Path, default=Path("reports/recon_dinov2/check_summary.json"))
    args = parser.parse_args()

    metadata = read_json(args.latent_root / "metadata.json")
    splits = read_json(args.latent_root / "splits.json")
    errors: list[str] = []
    label_hist = Counter()
    continuous_actions: list[np.ndarray] = []
    latent_distances: dict[int, list[float]] = {1: [], 2: [], 4: [], 8: []}
    monotonic_checks = {"checked": 0, "decreasing": 0}
    total_windows = 0
    total_frames = 0

    for traj in metadata["trajectories"]:
        shard_path = args.latent_root / "shards" / traj["shard_file"]
        if not shard_path.exists():
            errors.append(f"missing shard {shard_path}")
            continue
        with np.load(shard_path, allow_pickle=False) as shard:
            z = shard["patch_latents"]
            actions_cont = shard["actions_continuous"]
            actions_atomic = shard["actions_atomic_onehot"]
            labels = shard["action_labels"]
            positions = shard["positions"]
            yaw = shard["yaw"]
            total_frames += len(z)

            errors.extend(validate_shard(traj["trajectory_id"], z, actions_cont, actions_atomic, positions, yaw, labels))
            label_hist.update(str(label) for label in labels)
            continuous_actions.append(actions_cont.astype(np.float32))
            total_windows += max(0, len(z) - args.history_len - args.horizon + 1)
            update_latent_distances(z, latent_distances)
            update_goal_monotonicity(z, monotonic_checks)

    action_stats = summarize_actions(np.concatenate(continuous_actions, axis=0) if continuous_actions else np.zeros((0, 3)))
    summary = {
        "latent_root": str(args.latent_root),
        "num_trajectories": len(metadata.get("trajectories", [])),
        "num_frames": total_frames,
        "split_counts": {split: len(ids) for split, ids in splits.items()},
        "valid_windows": {"history_len": args.history_len, "horizon": args.horizon, "count": total_windows},
        "atomic_label_histogram": dict(label_hist),
        "continuous_action_stats": action_stats,
        "latent_distances": {
            str(k): float(np.mean(values)) if values else None for k, values in latent_distances.items()
        },
        "goal_distance_monotonicity": {
            "checked": monotonic_checks["checked"],
            "decreasing_fraction": (
                monotonic_checks["decreasing"] / monotonic_checks["checked"] if monotonic_checks["checked"] else None
            ),
        },
        "errors": errors,
    }
    write_json(args.report_path, summary)

    print("RECON DINOv2 latent check")
    print(f"  trajectories: {summary['num_trajectories']}")
    print(f"  frames: {summary['num_frames']}")
    print(f"  valid windows K={args.history_len}, H={args.horizon}: {total_windows}")
    print(f"  split counts: {summary['split_counts']}")
    print(f"  atomic labels: {dict(label_hist)}")
    print(f"  continuous action stats: {action_stats}")
    print(f"  latent distances: {summary['latent_distances']}")
    print(f"  goal monotonicity: {summary['goal_distance_monotonicity']}")
    print(f"  wrote: {args.report_path}")
    if errors:
        for error in errors[:50]:
            print(f"  error: {error}")
        raise SystemExit(1)
    print("  status: ok")


def validate_shard(
    trajectory_id: str,
    z: np.ndarray,
    actions_cont: np.ndarray,
    actions_atomic: np.ndarray,
    positions: np.ndarray,
    yaw: np.ndarray,
    labels: np.ndarray,
) -> list[str]:
    errors: list[str] = []
    t = len(z)
    if z.dtype != np.float16:
        errors.append(f"{trajectory_id}: patch_latents dtype {z.dtype}, expected float16")
    if z.ndim != 4:
        errors.append(f"{trajectory_id}: patch_latents shape {z.shape}, expected [T,H,W,C]")
    if actions_cont.shape != (max(0, t - 1), 3):
        errors.append(f"{trajectory_id}: actions_continuous shape {actions_cont.shape}, expected {(max(0, t - 1), 3)}")
    if actions_cont.dtype != np.float32:
        errors.append(f"{trajectory_id}: actions_continuous dtype {actions_cont.dtype}, expected float32")
    if len(actions_atomic) != t:
        errors.append(f"{trajectory_id}: actions_atomic_onehot length {len(actions_atomic)}, expected {t}")
    if len(positions) != t or positions.shape[-1] != 2:
        errors.append(f"{trajectory_id}: positions shape {positions.shape}, expected [{t},2]")
    if len(yaw) != t:
        errors.append(f"{trajectory_id}: yaw length {len(yaw)}, expected {t}")
    if len(labels) != t:
        errors.append(f"{trajectory_id}: action_labels length {len(labels)}, expected {t}")
    return errors


def summarize_actions(actions: np.ndarray) -> dict[str, dict[str, float | None]]:
    names = ["dx_local", "dy_local", "dyaw"]
    if len(actions) == 0:
        return {name: {"mean": None, "std": None, "min": None, "max": None} for name in names}
    return {
        name: {
            "mean": float(actions[:, i].mean()),
            "std": float(actions[:, i].std()),
            "min": float(actions[:, i].min()),
            "max": float(actions[:, i].max()),
        }
        for i, name in enumerate(names)
    }


def update_latent_distances(z: np.ndarray, distances: dict[int, list[float]]) -> None:
    z32 = z.astype(np.float32)
    for gap in distances:
        if len(z32) > gap:
            diffs = z32[gap:] - z32[:-gap]
            norms = np.linalg.norm(diffs.reshape(len(diffs), -1), axis=1)
            distances[gap].append(float(norms.mean()))


def update_goal_monotonicity(z: np.ndarray, checks: dict[str, int]) -> None:
    if len(z) < 5:
        return
    z32 = z.astype(np.float32).reshape(len(z), -1)
    for start in range(0, len(z32) - 4, max(1, len(z32) // 16)):
        goal = min(len(z32) - 1, start + 4)
        d0 = float(np.linalg.norm(z32[start] - z32[goal]))
        d1 = float(np.linalg.norm(z32[start + 2] - z32[goal]))
        checks["checked"] += 1
        if d1 <= d0:
            checks["decreasing"] += 1


if __name__ == "__main__":
    main()
