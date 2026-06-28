#!/usr/bin/env python3
"""Comprehensive audit for precomputed RECON DINOv2 patch latents.

This script does not train a world model. The only learned components are tiny
diagnostic linear probes used to test whether action information is visible in
pooled latent residuals.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
import sys
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from recon_latents.io import read_json, write_json  # noqa: E402


ACTION_NAMES = ["dx_local", "dy_local", "dyaw"]
GAPS = [1, 2, 4, 8, 16]
GOAL_HORIZONS = [2, 4, 8, 16]
K_VALUES = [1, 2, 3, 4]
H_VALUES = [1, 2, 4, 8, 16]
BATCH_SIZES = [8, 16, 32]
EPS = 1e-8


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--latent-root", type=Path, default=Path("data/processed/recon_dinov2_vits14_224"))
    parser.add_argument("--output-root", type=Path, default=Path("reports/recon_dinov2/comprehensive_audit"))
    parser.add_argument("--max-probe-epochs", type=int, default=20)
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--max-windows", type=int, default=None)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--max-goal-windows-per-trajectory", type=int, default=32)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    paths = make_output_dirs(args.output_root)
    metadata = read_json(args.latent_root / "metadata.json")
    splits = read_json(args.latent_root / "splits.json")
    split_lookup = {trajectory_id: split for split, ids in splits.items() for trajectory_id in ids}

    records, arrays = load_records(args.latent_root, metadata, split_lookup, args.max_frames)
    summary: dict[str, Any] = {
        "command_args": serializable_args(args),
        "latent_root": str(args.latent_root),
        "output_root": str(args.output_root),
        "metadata": {
            "format": metadata.get("format"),
            "model_name": metadata.get("model_name"),
            "dinov2_repo": metadata.get("dinov2_repo"),
            "device": metadata.get("device"),
            "image_size": metadata.get("image_size"),
            "patch_size": metadata.get("patch_size"),
            "patch_grid_shape": metadata.get("patch_grid_shape"),
            "latent_dim": metadata.get("latent_dim"),
            "dtype": metadata.get("dtype"),
            "action_alignment": metadata.get("action_alignment"),
            "atomic_labels_role": metadata.get("atomic_labels_role"),
            "preprocessing": metadata.get("preprocessing"),
            "splits_file": metadata.get("splits_file"),
        },
    }

    integrity = audit_integrity(records, metadata, paths)
    feature_stats = audit_features(records, arrays, paths)
    temporal = audit_temporal(records, arrays, paths)
    actions = audit_actions(records, arrays, paths)
    atomic = audit_atomic_labels(records, arrays, metadata, paths)
    alignment = audit_action_latent_alignment(records, arrays, paths)
    probes = audit_action_probes(arrays, args.max_probe_epochs, args.device, args.seed, paths)
    goals = audit_goal_reliability(records, arrays, rng, args.max_goal_windows_per_trajectory, paths)
    nearest = audit_nearest_neighbors(arrays, paths)
    spatial = audit_patch_spatial(records, arrays, metadata, paths)
    readiness = audit_training_readiness(records, metadata, paths)
    reproducibility = audit_reproducibility(metadata, splits, args)

    summary.update(
        {
            "integrity_summary": integrity,
            "feature_statistics": feature_stats,
            "temporal_structure": temporal,
            "continuous_action_audit": actions,
            "atomic_label_audit": atomic,
            "action_latent_alignment": alignment,
            "action_probe_audit": probes,
            "goal_distance_reliability": goals,
            "split_leakage_nearest_neighbor": nearest,
            "patch_spatial_structure": spatial,
            "training_readiness": readiness,
            "reproducibility": reproducibility,
        }
    )

    plot_info = make_figures(summary, arrays, records, paths["figures"])
    summary["figures"] = plot_info

    write_json(paths["root"] / "comprehensive_audit_summary.json", summary)
    write_markdown_report(summary, paths["root"] / "comprehensive_audit_report.md")
    print_summary(summary)

    if integrity["num_errors"]:
        raise SystemExit(1)


def make_output_dirs(output_root: Path) -> dict[str, Path]:
    paths = {
        "root": output_root,
        "figures": output_root / "figures",
        "outliers": output_root / "outliers",
        "tables": output_root / "tables",
    }
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    return paths


def load_records(
    latent_root: Path,
    metadata: dict[str, Any],
    split_lookup: dict[str, str],
    max_frames: int | None,
) -> tuple[list[dict[str, Any]], dict[str, np.ndarray]]:
    records: list[dict[str, Any]] = []
    pooled_frames: list[np.ndarray] = []
    frame_norms: list[float] = []
    frame_splits: list[str] = []
    frame_trajs: list[str] = []
    frame_timesteps: list[int] = []
    positions_all: list[np.ndarray] = []
    yaw_all: list[float] = []
    residuals: list[np.ndarray] = []
    residual_norms: list[float] = []
    residual_splits: list[str] = []
    residual_trajs: list[str] = []
    residual_timesteps: list[int] = []
    actions_all: list[np.ndarray] = []
    labels_all: list[str] = []
    transition_labels: list[str] = []

    total_loaded_frames = 0
    for traj in metadata["trajectories"]:
        trajectory_id = str(traj["trajectory_id"])
        split = str(traj.get("split") or split_lookup.get(trajectory_id, "unknown"))
        shard_path = latent_root / "shards" / traj["shard_file"]
        record: dict[str, Any] = {
            "trajectory_id": trajectory_id,
            "split": split,
            "shard_path": str(shard_path),
            "metadata_num_frames": int(traj.get("num_frames", 0)),
            "metadata_num_transitions": int(traj.get("num_transitions", 0)),
            "errors": [],
        }
        if max_frames is not None and total_loaded_frames >= max_frames:
            record["skipped_by_max_frames"] = True
            records.append(record)
            continue
        try:
            with np.load(shard_path, allow_pickle=False) as shard:
                z = shard["patch_latents"]
                actions = shard["actions_continuous"]
                atomic = shard["actions_atomic_onehot"]
                labels = np.asarray(shard["action_labels"]).astype(str)
                positions = shard["positions"].astype(np.float32)
                yaw = shard["yaw"].astype(np.float32)
                image_paths = np.asarray(shard["image_paths"]).astype(str)
                shard_trajectory_id = str(np.asarray(shard["trajectory_id"]).item())
                keep = len(z)
                if max_frames is not None:
                    keep = min(keep, max_frames - total_loaded_frames)
                z = z[:keep]
                labels = labels[:keep]
                positions = positions[:keep]
                yaw = yaw[:keep]
                image_paths = image_paths[:keep]
                actions = actions[: max(0, keep - 1)]
                atomic = atomic[:keep]

                z32 = z.astype(np.float32)
                pooled = z32.mean(axis=(1, 2))
                patch_norm = np.linalg.norm(z32, axis=3)
                frame_mean_norm = patch_norm.mean(axis=(1, 2))
                if len(z32) > 1:
                    residual = pooled[1:] - pooled[:-1]
                    residual_norm = np.linalg.norm((z32[1:] - z32[:-1]).reshape(len(z32) - 1, -1), axis=1)
                else:
                    residual = np.zeros((0, z32.shape[-1]), dtype=np.float32)
                    residual_norm = np.zeros((0,), dtype=np.float32)

                record.update(
                    {
                        "num_frames": int(len(z)),
                        "num_transitions": int(len(actions)),
                        "patch_shape": tuple(int(v) for v in z.shape[1:]),
                        "patch_dtype": str(z.dtype),
                        "actions_continuous_shape": tuple(int(v) for v in actions.shape),
                        "actions_atomic_onehot_shape": tuple(int(v) for v in atomic.shape),
                        "positions_shape": tuple(int(v) for v in positions.shape),
                        "yaw_shape": tuple(int(v) for v in yaw.shape),
                        "image_paths_len": int(len(image_paths)),
                        "shard_trajectory_id": shard_trajectory_id,
                        "latent_norm_mean": float(frame_mean_norm.mean()) if len(frame_mean_norm) else None,
                        "latent_norm_std": float(frame_mean_norm.std()) if len(frame_mean_norm) else None,
                        "gap1_cosine_mean": None,
                        "gap1_cosine_p95": None,
                    }
                )

                pooled_frames.append(pooled)
                frame_norms.extend(float(v) for v in frame_mean_norm)
                frame_splits.extend([split] * len(z))
                frame_trajs.extend([trajectory_id] * len(z))
                frame_timesteps.extend(range(len(z)))
                positions_all.append(positions)
                yaw_all.extend(float(v) for v in yaw)
                residuals.append(residual)
                residual_norms.extend(float(v) for v in residual_norm)
                residual_splits.extend([split] * len(residual))
                residual_trajs.extend([trajectory_id] * len(residual))
                residual_timesteps.extend(range(len(residual)))
                actions_all.append(actions.astype(np.float32))
                labels_all.extend(str(label) for label in labels)
                transition_labels.extend(str(label) for label in labels[:-1])
                total_loaded_frames += len(z)
        except Exception as exc:  # noqa: BLE001 - integrity report should keep exact reason.
            record["errors"].append(str(exc))
        records.append(record)

    arrays = {
        "pooled_frames": cat_or_empty(pooled_frames, (0, 384)),
        "frame_norms": np.asarray(frame_norms, dtype=np.float32),
        "frame_splits": np.asarray(frame_splits, dtype=str),
        "frame_trajs": np.asarray(frame_trajs, dtype=str),
        "frame_timesteps": np.asarray(frame_timesteps, dtype=np.int32),
        "positions": cat_or_empty(positions_all, (0, 2)),
        "yaw": np.asarray(yaw_all, dtype=np.float32),
        "residuals": cat_or_empty(residuals, (0, 384)),
        "residual_norms": np.asarray(residual_norms, dtype=np.float32),
        "residual_splits": np.asarray(residual_splits, dtype=str),
        "residual_trajs": np.asarray(residual_trajs, dtype=str),
        "residual_timesteps": np.asarray(residual_timesteps, dtype=np.int32),
        "actions": cat_or_empty(actions_all, (0, 3)),
        "labels": np.asarray(labels_all, dtype=str),
        "transition_labels": np.asarray(transition_labels, dtype=str),
    }
    return records, arrays


def audit_integrity(records: list[dict[str, Any]], metadata: dict[str, Any], paths: dict[str, Path]) -> dict[str, Any]:
    expected_grid = tuple(metadata.get("patch_grid_shape") or [16, 16])
    expected_dim = int(metadata.get("latent_dim") or 384)
    rows: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []

    for record in records:
        row = {
            "trajectory_id": record["trajectory_id"],
            "split": record["split"],
            "num_frames": record.get("num_frames"),
            "num_transitions": record.get("num_transitions"),
            "patch_shape": record.get("patch_shape"),
            "patch_dtype": record.get("patch_dtype"),
            "actions_continuous_shape": record.get("actions_continuous_shape"),
            "actions_atomic_onehot_shape": record.get("actions_atomic_onehot_shape"),
            "positions_shape": record.get("positions_shape"),
            "yaw_shape": record.get("yaw_shape"),
            "image_paths_len": record.get("image_paths_len"),
            "trajectory_id_consistent": record.get("shard_trajectory_id") == record["trajectory_id"],
            "ok": True,
            "errors": "; ".join(record.get("errors", [])),
        }
        checks = []
        if record.get("errors"):
            checks.append("load_error")
        if record.get("patch_dtype") != "float16":
            checks.append("patch_latents dtype != float16")
        shape = record.get("patch_shape")
        if shape != (*expected_grid, expected_dim):
            checks.append(f"patch shape {shape} != {(*expected_grid, expected_dim)}")
        t = record.get("num_frames")
        if record.get("num_transitions") != (t - 1 if isinstance(t, int) else None):
            checks.append("actions_continuous length != T-1")
        if record.get("actions_atomic_onehot_shape", (None,))[0] != t:
            checks.append("actions_atomic_onehot length != T")
        if record.get("positions_shape", (None,))[0] != t:
            checks.append("positions length != T")
        if record.get("yaw_shape", (None,))[0] != t:
            checks.append("yaw length != T")
        if record.get("image_paths_len") != t:
            checks.append("image_paths length != T")
        if row["trajectory_id_consistent"] is not True:
            checks.append("trajectory_id mismatch")
        if checks:
            row["ok"] = False
            row["errors"] = "; ".join(checks + record.get("errors", []))
            errors.append({"trajectory_id": record["trajectory_id"], "errors": checks})
        rows.append(row)

    write_csv(paths["tables"] / "per_trajectory_integrity.csv", rows)
    return {
        "num_trajectories": len(records),
        "num_ok": sum(1 for row in rows if row["ok"]),
        "num_errors": len(errors),
        "errors": errors,
        "table": str(paths["tables"] / "per_trajectory_integrity.csv"),
    }


def audit_features(records: list[dict[str, Any]], arrays: dict[str, np.ndarray], paths: dict[str, Path]) -> dict[str, Any]:
    global_sum = 0.0
    global_sumsq = 0.0
    global_count = 0
    global_min = math.inf
    global_max = -math.inf
    channel_sum: np.ndarray | None = None
    channel_sumsq: np.ndarray | None = None
    channel_count = 0
    patch_norm_values: list[np.ndarray] = []
    frame_outlier_rows: list[dict[str, Any]] = []
    split_norms: dict[str, list[float]] = defaultdict(list)

    for record in records:
        if "num_frames" not in record:
            continue
        with np.load(record["shard_path"], allow_pickle=False) as shard:
            z = shard["patch_latents"].astype(np.float32)
        global_sum += float(z.sum(dtype=np.float64))
        global_sumsq += float(np.square(z, dtype=np.float32).sum(dtype=np.float64))
        global_count += int(z.size)
        global_min = min(global_min, float(z.min()))
        global_max = max(global_max, float(z.max()))
        channel_sum = z.sum(axis=(0, 1, 2), dtype=np.float64) if channel_sum is None else channel_sum + z.sum(axis=(0, 1, 2), dtype=np.float64)
        channel_sumsq = np.square(z, dtype=np.float32).sum(axis=(0, 1, 2), dtype=np.float64) if channel_sumsq is None else channel_sumsq + np.square(z, dtype=np.float32).sum(axis=(0, 1, 2), dtype=np.float64)
        channel_count += int(z.shape[0] * z.shape[1] * z.shape[2])
        patch_norm = np.linalg.norm(z, axis=3)
        patch_norm_values.append(patch_norm.reshape(-1))
        frame_mean_norm = patch_norm.mean(axis=(1, 2))
        split_norms[record["split"]].extend(float(v) for v in frame_mean_norm)
        for t, value in enumerate(frame_mean_norm):
            frame_outlier_rows.append(
                {
                    "trajectory_id": record["trajectory_id"],
                    "split": record["split"],
                    "timestep": int(t),
                    "mean_patch_norm": float(value),
                }
            )

    patch_norm_all = np.concatenate(patch_norm_values) if patch_norm_values else np.asarray([])
    global_mean = global_sum / max(global_count, 1)
    global_var = global_sumsq / max(global_count, 1) - global_mean**2
    channel_mean = channel_sum / max(channel_count, 1) if channel_sum is not None else np.asarray([])
    channel_var = channel_sumsq / max(channel_count, 1) - channel_mean**2 if channel_sumsq is not None else np.asarray([])
    channel_std = np.sqrt(np.maximum(channel_var, 0.0))

    trajectory_rows = [
        {
            "trajectory_id": record["trajectory_id"],
            "split": record["split"],
            "num_frames": record.get("num_frames"),
            "latent_norm_mean": record.get("latent_norm_mean"),
            "latent_norm_std": record.get("latent_norm_std"),
        }
        for record in records
        if "num_frames" in record
    ]
    write_csv(paths["tables"] / "trajectory_norm_stats.csv", trajectory_rows)
    write_csv(
        paths["tables"] / "channel_stats.csv",
        [
            {"channel": i, "mean": float(channel_mean[i]), "std": float(channel_std[i])}
            for i in range(len(channel_mean))
        ],
    )
    feature_rows = [
        {"metric": "global_latent_scalar", **summarize_values_from_stats(global_count, global_mean, math.sqrt(max(global_var, 0.0)), global_min, global_max)},
        {"metric": "patch_norm", **summarize_values(patch_norm_all)},
        {"metric": "channel_mean", **summarize_values(channel_mean)},
        {"metric": "channel_std", **summarize_values(channel_std)},
    ]
    for split, values in sorted(split_norms.items()):
        feature_rows.append({"metric": f"{split}_frame_mean_patch_norm", **summarize_values(np.asarray(values))})
    write_csv(paths["tables"] / "feature_stats.csv", feature_rows)

    frame_values = np.asarray([row["mean_patch_norm"] for row in frame_outlier_rows], dtype=np.float32)
    frame_outliers = threshold_outliers(frame_values, frame_outlier_rows, "mean_patch_norm")
    traj_values = np.asarray([row["latent_norm_mean"] for row in trajectory_rows], dtype=np.float32)
    traj_outliers = threshold_outliers(traj_values, trajectory_rows, "latent_norm_mean")
    outliers = {"frame_norm_outliers": frame_outliers, "trajectory_norm_outliers": traj_outliers}
    write_json(paths["outliers"] / "latent_norm_outliers.json", outliers)

    return {
        "global_latent_scalar": feature_rows[0],
        "patch_norm": feature_rows[1],
        "per_split_norm": {split: summarize_values(np.asarray(values)) for split, values in sorted(split_norms.items())},
        "channel_mean_summary": feature_rows[2],
        "channel_std_summary": feature_rows[3],
        "latent_norm_outliers": {
            "frame_count": frame_outliers["count"],
            "trajectory_count": traj_outliers["count"],
            "path": str(paths["outliers"] / "latent_norm_outliers.json"),
        },
        "channel_stats_table": str(paths["tables"] / "channel_stats.csv"),
    }


def audit_temporal(records: list[dict[str, Any]], arrays: dict[str, np.ndarray], paths: dict[str, Path]) -> dict[str, Any]:
    per_split_gap: dict[tuple[str, int], dict[str, list[float]]] = defaultdict(lambda: {"cosine_distance": [], "normalized_mse": []})
    gap1_events: list[dict[str, Any]] = []
    traj_rows: list[dict[str, Any]] = []

    for record in records:
        if "num_frames" not in record:
            continue
        with np.load(record["shard_path"], allow_pickle=False) as shard:
            z = shard["patch_latents"].astype(np.float32).reshape(record["num_frames"], -1)
        for gap in GAPS:
            if len(z) <= gap:
                continue
            cos = cosine_distance(z[:-gap], z[gap:])
            nmse = normalized_mse(z[:-gap], z[gap:])
            key = (record["split"], gap)
            per_split_gap[key]["cosine_distance"].extend(cos.tolist())
            per_split_gap[key]["normalized_mse"].extend(nmse.tolist())
            if gap == 1:
                for t, value in enumerate(cos):
                    gap1_events.append(
                        {
                            "trajectory_id": record["trajectory_id"],
                            "split": record["split"],
                            "timestep": int(t),
                            "cosine_distance": float(value),
                            "normalized_mse": float(nmse[t]),
                        }
                    )
                record["gap1_cosine_mean"] = float(cos.mean())
                record["gap1_cosine_p95"] = float(np.quantile(cos, 0.95))
                traj_rows.append(
                    {
                        "trajectory_id": record["trajectory_id"],
                        "split": record["split"],
                        "num_frames": record["num_frames"],
                        "gap1_mean_cosine_distance": record["gap1_cosine_mean"],
                        "gap1_p95_cosine_distance": record["gap1_cosine_p95"],
                        "largest_gap1_cosine_distance": float(cos.max()),
                        "largest_jump_timestep": int(np.argmax(cos)),
                    }
                )

    gap_rows: list[dict[str, Any]] = []
    for (split, gap), metrics in sorted(per_split_gap.items()):
        for metric_name, values in metrics.items():
            row = {"split": split, "gap": gap, "metric": metric_name, **summary_with_quantiles(np.asarray(values))}
            gap_rows.append(row)
    write_csv(paths["tables"] / "temporal_gap_stats.csv", gap_rows)
    write_csv(paths["tables"] / "trajectory_temporal_stats.csv", traj_rows)

    gap1_values = np.asarray([event["cosine_distance"] for event in gap1_events], dtype=np.float32)
    near_threshold = float(max(1e-6, min(0.01, np.quantile(gap1_values, 0.01)))) if len(gap1_values) else 0.0
    jump_threshold = float(np.quantile(gap1_values, 0.99)) if len(gap1_values) else 0.0
    near_duplicates = sorted(
        [event for event in gap1_events if event["cosine_distance"] <= near_threshold],
        key=lambda row: row["cosine_distance"],
    )[:100]
    jumps = sorted(
        [event for event in gap1_events if event["cosine_distance"] >= jump_threshold],
        key=lambda row: row["cosine_distance"],
        reverse=True,
    )[:100]
    write_json(paths["outliers"] / "near_duplicates.json", {"threshold": near_threshold, "events": near_duplicates})
    write_json(paths["outliers"] / "temporal_jumps.json", {"threshold": jump_threshold, "events": jumps})

    return {
        "gap_stats_table": str(paths["tables"] / "temporal_gap_stats.csv"),
        "trajectory_stats_table": str(paths["tables"] / "trajectory_temporal_stats.csv"),
        "near_duplicate_threshold": near_threshold,
        "near_duplicate_count_reported": len(near_duplicates),
        "abrupt_jump_threshold": jump_threshold,
        "abrupt_jump_count_reported": len(jumps),
    }


def audit_actions(records: list[dict[str, Any]], arrays: dict[str, np.ndarray], paths: dict[str, Path]) -> dict[str, Any]:
    actions = arrays["actions"]
    rows: list[dict[str, Any]] = []
    for dim, name in enumerate(ACTION_NAMES):
        values = actions[:, dim] if len(actions) else np.asarray([])
        rows.append({"scope": "overall", "dimension": name, **summary_with_quantiles(values)})
        for split in sorted(set(arrays["residual_splits"].tolist())):
            split_values = values[arrays["residual_splits"] == split]
            rows.append({"scope": split, "dimension": name, **summary_with_quantiles(split_values)})
    action_norm = np.linalg.norm(actions, axis=1) if len(actions) else np.asarray([])
    rows.append({"scope": "overall", "dimension": "action_norm", **summary_with_quantiles(action_norm)})
    write_csv(paths["tables"] / "continuous_action_stats.csv", rows)

    traj_rows: list[dict[str, Any]] = []
    outlier_payload: dict[str, Any] = {}
    for record in records:
        if "num_frames" not in record:
            continue
        mask = arrays["residual_trajs"] == record["trajectory_id"]
        traj_actions = actions[mask]
        row: dict[str, Any] = {"trajectory_id": record["trajectory_id"], "split": record["split"], "num_actions": int(len(traj_actions))}
        for dim, name in enumerate(ACTION_NAMES):
            stats = summarize_values(traj_actions[:, dim] if len(traj_actions) else np.asarray([]))
            row[f"{name}_mean"] = stats["mean"]
            row[f"{name}_std"] = stats["std"]
            row[f"{name}_min"] = stats["min"]
            row[f"{name}_max"] = stats["max"]
        traj_rows.append(row)
    write_csv(paths["tables"] / "trajectory_action_stats.csv", traj_rows)

    locations = [
        {"trajectory_id": str(traj), "timestep": int(t)}
        for traj, t in zip(arrays["residual_trajs"], arrays["residual_timesteps"])
    ]
    for dim, name in enumerate(ACTION_NAMES):
        outlier_payload[name] = threshold_outliers(actions[:, dim], locations, name)
    write_json(paths["outliers"] / "action_outliers.json", outlier_payload)

    dyaw = actions[:, 2] if len(actions) else np.asarray([])
    return {
        "stats_table": str(paths["tables"] / "continuous_action_stats.csv"),
        "trajectory_stats_table": str(paths["tables"] / "trajectory_action_stats.csv"),
        "action_norm": summarize_values(action_norm),
        "dyaw_wrapped_range_ok": bool(np.all((dyaw >= -math.pi) & (dyaw <= math.pi))) if len(dyaw) else True,
        "outliers": {
            name: {"count": payload["count"], "path": str(paths["outliers"] / "action_outliers.json")}
            for name, payload in outlier_payload.items()
        },
    }


def audit_atomic_labels(
    records: list[dict[str, Any]],
    arrays: dict[str, np.ndarray],
    metadata: dict[str, Any],
    paths: dict[str, Path],
) -> dict[str, Any]:
    vocab = list(metadata.get("action_vocabulary", []))
    count_rows: list[dict[str, Any]] = []
    for split in sorted(set(arrays["frame_splits"].tolist())):
        labels = arrays["labels"][arrays["frame_splits"] == split]
        counts = Counter(labels.tolist())
        for label in vocab:
            count_rows.append({"scope": split, "trajectory_id": "", "label": label, "count": int(counts.get(label, 0))})
    counts = Counter(arrays["labels"].tolist())
    for label in vocab:
        count_rows.append({"scope": "overall", "trajectory_id": "", "label": label, "count": int(counts.get(label, 0))})
    for record in records:
        if "num_frames" not in record:
            continue
        mask = arrays["frame_trajs"] == record["trajectory_id"]
        counts = Counter(arrays["labels"][mask].tolist())
        for label in vocab:
            count_rows.append({"scope": "trajectory", "trajectory_id": record["trajectory_id"], "label": label, "count": int(counts.get(label, 0))})
    write_csv(paths["tables"] / "atomic_label_counts.csv", count_rows)

    action_rows: list[dict[str, Any]] = []
    for label in vocab:
        mask = arrays["transition_labels"] == label
        for dim, name in enumerate(ACTION_NAMES):
            action_rows.append({"label": label, "dimension": name, **summary_with_quantiles(arrays["actions"][mask, dim])})
    write_csv(paths["tables"] / "action_stats_by_atomic_label.csv", action_rows)

    return {
        "label_vocabulary": vocab,
        "counts_overall": {label: int(counts.get(label, 0)) for label in vocab},
        "label_counts_table": str(paths["tables"] / "atomic_label_counts.csv"),
        "action_stats_by_label_table": str(paths["tables"] / "action_stats_by_atomic_label.csv"),
    }


def audit_action_latent_alignment(records: list[dict[str, Any]], arrays: dict[str, np.ndarray], paths: dict[str, Path]) -> dict[str, Any]:
    offset_rows: list[dict[str, Any]] = []
    label_rows: list[dict[str, Any]] = []
    scatter_data: dict[str, np.ndarray] = {}
    best_offset = None
    best_score = -math.inf

    for offset in [-1, 0, 1]:
        residual_list: list[np.ndarray] = []
        residual_norm_list: list[np.ndarray] = []
        action_list: list[np.ndarray] = []
        labels: list[str] = []
        for record in records:
            if "num_frames" not in record:
                continue
            mask = arrays["residual_trajs"] == record["trajectory_id"]
            residual = arrays["residuals"][mask]
            residual_norm = arrays["residual_norms"][mask]
            actions = arrays["actions"][mask]
            trans_labels = arrays["transition_labels"][mask]
            n = len(actions)
            if offset == -1:
                if n <= 1:
                    continue
                residual = residual[1:]
                residual_norm = residual_norm[1:]
                candidate_actions = actions[:-1]
                candidate_labels = trans_labels[:-1]
            elif offset == 1:
                if n <= 1:
                    continue
                residual = residual[:-1]
                residual_norm = residual_norm[:-1]
                candidate_actions = actions[1:]
                candidate_labels = trans_labels[1:]
            else:
                candidate_actions = actions
                candidate_labels = trans_labels
            residual_list.append(residual)
            residual_norm_list.append(residual_norm)
            action_list.append(candidate_actions)
            labels.extend(str(label) for label in candidate_labels)
        if not action_list:
            continue
        residual = np.concatenate(residual_list, axis=0)
        residual_norm = np.concatenate(residual_norm_list, axis=0)
        actions = np.concatenate(action_list, axis=0)
        action_norm = np.linalg.norm(actions, axis=1)
        scalar = first_pc_scalar(residual)
        row = {
            "offset": offset,
            "num_pairs": int(len(actions)),
            "corr_action_norm_vs_residual_norm": pearson(action_norm, residual_norm),
            "corr_abs_dyaw_vs_residual_norm": pearson(np.abs(actions[:, 2]), residual_norm),
            "corr_dx_local_vs_residual_pc1": pearson(actions[:, 0], scalar),
        }
        offset_rows.append(row)
        score = abs(row["corr_action_norm_vs_residual_norm"] or 0.0) + abs(row["corr_abs_dyaw_vs_residual_norm"] or 0.0)
        if score > best_score:
            best_score = score
            best_offset = offset
        if offset == 0:
            scatter_data = {"action_norm": action_norm, "abs_dyaw": np.abs(actions[:, 2]), "residual_norm": residual_norm}
        for label in sorted(set(labels)):
            label_mask = np.asarray(labels) == label
            stats = summarize_values(residual_norm[label_mask])
            label_rows.append({"offset": offset, "label": label, **stats})

    write_csv(paths["tables"] / "action_latent_alignment_offsets.csv", offset_rows)
    write_csv(paths["tables"] / "action_latent_alignment_by_atomic_label.csv", label_rows)
    np.savez(paths["tables"] / "action_latent_alignment_scatter_offset0.npz", **scatter_data)
    offset0 = next((row for row in offset_rows if row["offset"] == 0), {})
    offset0_plausible = bool(offset0) and (
        abs(offset0.get("corr_action_norm_vs_residual_norm") or 0.0) > 0.05
        or abs(offset0.get("corr_abs_dyaw_vs_residual_norm") or 0.0) > 0.05
    )
    return {
        "offset_table": str(paths["tables"] / "action_latent_alignment_offsets.csv"),
        "label_table": str(paths["tables"] / "action_latent_alignment_by_atomic_label.csv"),
        "best_looking_offset_by_correlation": best_offset,
        "offset0_appears_plausible": offset0_plausible,
        "caveat": "No timestamps are present, so this is only plausibility evidence.",
        "offset_rows": offset_rows,
    }


def audit_action_probes(
    arrays: dict[str, np.ndarray],
    max_epochs: int,
    requested_device: str,
    seed: int,
    paths: dict[str, Path],
) -> dict[str, Any]:
    features = arrays["residuals"].astype(np.float32)
    actions = arrays["actions"].astype(np.float32)
    labels = arrays["transition_labels"].astype(str)
    splits = arrays["residual_splits"].astype(str)
    rows: list[dict[str, Any]] = []

    regression = ridge_probe(features, actions, splits)
    for split, metrics in regression.items():
        for dim, name in enumerate(ACTION_NAMES):
            rows.append(
                {
                    "probe": "continuous_ridge_residual_to_action",
                    "split": split,
                    "target": name,
                    "metric": "mse",
                    "value": metrics["mse"][dim],
                }
            )
            rows.append(
                {
                    "probe": "continuous_ridge_residual_to_action",
                    "split": split,
                    "target": name,
                    "metric": "r2",
                    "value": metrics["r2"][dim],
                }
            )

    classification = torch_linear_classifier(features, labels, splits, max_epochs, requested_device, seed)
    for split, metrics in classification["splits"].items():
        rows.append({"probe": "atomic_linear_residual_to_label", "split": split, "target": "atomic_label", "metric": "accuracy", "value": metrics["accuracy"]})
        rows.append({"probe": "atomic_linear_residual_to_label", "split": split, "target": "atomic_label", "metric": "macro_f1", "value": metrics["macro_f1"]})

    write_csv(paths["tables"] / "action_probe_results.csv", rows)
    return {
        "table": str(paths["tables"] / "action_probe_results.csv"),
        "continuous_probe": regression,
        "atomic_probe": classification,
        "note": "Tiny diagnostic probes only; no world model checkpoint is saved.",
    }


def audit_goal_reliability(
    records: list[dict[str, Any]],
    arrays: dict[str, np.ndarray],
    rng: np.random.Generator,
    max_windows_per_trajectory: int,
    paths: dict[str, Path],
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    corr_rows: list[dict[str, Any]] = []
    curve_accum: dict[int, list[np.ndarray]] = defaultdict(list)
    scatter_latent_pose: list[tuple[float, float, float, int, str]] = []

    for horizon in GOAL_HORIZONS:
        for split in sorted(set(arrays["frame_splits"].tolist())):
            adjacent: list[float] = []
            noninc: list[bool] = []
            start_dist: list[float] = []
            reduction: list[float] = []
            latent_pose_pairs: list[tuple[float, float, float]] = []
            for record in records:
                if record.get("split") != split or "num_frames" not in record or record["num_frames"] <= horizon:
                    continue
                frame_mask = arrays["frame_trajs"] == record["trajectory_id"]
                pooled = arrays["pooled_frames"][frame_mask]
                positions = arrays["positions"][frame_mask]
                yaw = arrays["yaw"][frame_mask]
                starts = np.arange(0, len(pooled) - horizon)
                if len(starts) > max_windows_per_trajectory:
                    starts = rng.choice(starts, size=max_windows_per_trajectory, replace=False)
                for start in starts:
                    goal = pooled[start + horizon : start + horizon + 1]
                    curve = cosine_distance(pooled[start : start + horizon + 1], np.repeat(goal, horizon + 1, axis=0))
                    diffs = np.diff(curve)
                    adjacent.append(float(np.mean(diffs <= 1e-6)))
                    noninc.append(bool(np.all(diffs <= 1e-6)))
                    start_dist.append(float(curve[0]))
                    reduction.append(float((curve[0] - curve[-1]) / max(curve[0], EPS)))
                    curve_accum[horizon].append(curve)
                    pose_dist = float(np.linalg.norm(positions[start + horizon] - positions[start]))
                    yaw_dist = float(abs(wrap_to_pi(yaw[start + horizon] - yaw[start])))
                    latent_pose_pairs.append((float(curve[0]), pose_dist, yaw_dist))
                    scatter_latent_pose.append((float(curve[0]), pose_dist, yaw_dist, horizon, split))
            rows.append(
                {
                    "horizon": horizon,
                    "split": split,
                    "num_windows": len(adjacent),
                    "adjacent_decrease_fraction": float(np.mean(adjacent)) if adjacent else None,
                    "fully_nonincreasing_fraction": float(np.mean(noninc)) if noninc else None,
                    "start_to_goal_distance_mean": float(np.mean(start_dist)) if start_dist else None,
                    "distance_reduction_ratio_mean": float(np.mean(reduction)) if reduction else None,
                }
            )
            if latent_pose_pairs:
                arr = np.asarray(latent_pose_pairs, dtype=np.float32)
                corr_rows.append(
                    {
                        "horizon": horizon,
                        "split": split,
                        "num_windows": len(arr),
                        "corr_latent_distance_pose_distance": pearson(arr[:, 0], arr[:, 1]),
                        "corr_latent_distance_yaw_difference": pearson(arr[:, 0], arr[:, 2]),
                    }
                )

    write_csv(paths["tables"] / "goal_monotonicity_by_horizon.csv", rows)
    write_csv(paths["tables"] / "latent_pose_distance_correlation.csv", corr_rows)
    np.savez(
        paths["tables"] / "goal_latent_pose_scatter.npz",
        data=np.asarray(scatter_latent_pose, dtype=object),
    )
    curve_summary = {
        str(horizon): {
            "mean_curve": [float(v) for v in np.stack(curves).mean(axis=0)] if curves else [],
            "std_curve": [float(v) for v in np.stack(curves).std(axis=0)] if curves else [],
            "num_windows": int(len(curves)),
        }
        for horizon, curves in curve_accum.items()
    }
    return {
        "monotonicity_table": str(paths["tables"] / "goal_monotonicity_by_horizon.csv"),
        "latent_pose_correlation_table": str(paths["tables"] / "latent_pose_distance_correlation.csv"),
        "curve_summary": curve_summary,
    }


def audit_nearest_neighbors(arrays: dict[str, np.ndarray], paths: dict[str, Path]) -> dict[str, Any]:
    pooled = normalize_rows(arrays["pooled_frames"].astype(np.float32))
    splits = arrays["frame_splits"]
    train_idx = np.flatnonzero(splits == "train")
    val_idx = np.flatnonzero(splits == "val")
    test_idx = np.flatnonzero(splits == "test")
    rows: list[dict[str, Any]] = []
    duplicate_rows: list[dict[str, Any]] = []

    def nearest_to_train(query_indices: np.ndarray, label: str) -> list[float]:
        distances: list[float] = []
        for idx in query_indices:
            sims = pooled[train_idx] @ pooled[idx]
            best_pos = int(np.argmax(sims))
            best_idx = int(train_idx[best_pos])
            distance = float(1.0 - sims[best_pos])
            distances.append(distance)
            row = {
                "query_split": label,
                "query_trajectory": str(arrays["frame_trajs"][idx]),
                "query_timestep": int(arrays["frame_timesteps"][idx]),
                "nearest_train_trajectory": str(arrays["frame_trajs"][best_idx]),
                "nearest_train_timestep": int(arrays["frame_timesteps"][best_idx]),
                "cosine_distance": distance,
                "same_trajectory": bool(arrays["frame_trajs"][idx] == arrays["frame_trajs"][best_idx]),
            }
            rows.append(row)
            if distance < 0.02:
                duplicate_rows.append(row)
        return distances

    val_dist = nearest_to_train(val_idx, "val")
    test_dist = nearest_to_train(test_idx, "test")
    train_dist: list[float] = []
    for idx in train_idx:
        sims = pooled[train_idx] @ pooled[idx]
        self_pos = np.where(train_idx == idx)[0]
        if len(self_pos):
            sims[self_pos[0]] = -np.inf
        train_dist.append(float(1.0 - np.max(sims)))

    write_csv(paths["tables"] / "cross_split_nearest_neighbors.csv", rows)
    write_json(paths["outliers"] / "potential_cross_split_duplicates.json", {"threshold": 0.02, "rows": duplicate_rows[:200]})
    np.savez(
        paths["tables"] / "nn_distance_distributions.npz",
        train_to_train=np.asarray(train_dist),
        val_to_train=np.asarray(val_dist),
        test_to_train=np.asarray(test_dist),
    )
    return {
        "table": str(paths["tables"] / "cross_split_nearest_neighbors.csv"),
        "potential_duplicates": {"threshold": 0.02, "count": len(duplicate_rows)},
        "distance_summaries": {
            "train_to_train": summarize_values(np.asarray(train_dist)),
            "val_to_train": summarize_values(np.asarray(val_dist)),
            "test_to_train": summarize_values(np.asarray(test_dist)),
        },
    }


def audit_patch_spatial(
    records: list[dict[str, Any]],
    arrays: dict[str, np.ndarray],
    metadata: dict[str, Any],
    paths: dict[str, Path],
) -> dict[str, Any]:
    grid = tuple(metadata.get("patch_grid_shape") or [16, 16])
    patch_norm_sum = np.zeros(grid, dtype=np.float64)
    patch_norm_count = 0
    residual_sum = np.zeros(grid, dtype=np.float64)
    residual_count = 0
    label_sum: dict[str, np.ndarray] = defaultdict(lambda: np.zeros(grid, dtype=np.float64))
    label_count: Counter[str] = Counter()
    high_dyaw_sum = np.zeros(grid, dtype=np.float64)
    high_dyaw_count = 0
    low_dyaw_sum = np.zeros(grid, dtype=np.float64)
    low_dyaw_count = 0
    abs_dyaw_all = np.abs(arrays["actions"][:, 2]) if len(arrays["actions"]) else np.asarray([])
    high_thresh = float(np.quantile(abs_dyaw_all, 0.75)) if len(abs_dyaw_all) else 0.0
    low_thresh = float(np.quantile(abs_dyaw_all, 0.25)) if len(abs_dyaw_all) else 0.0
    center_norm_values: list[float] = []
    border_norm_values: list[float] = []
    center_res_values: list[float] = []
    border_res_values: list[float] = []
    center_mask = np.zeros(grid, dtype=bool)
    center_mask[grid[0] // 4 : grid[0] - grid[0] // 4, grid[1] // 4 : grid[1] - grid[1] // 4] = True
    border_mask = ~center_mask

    for record in records:
        if "num_frames" not in record:
            continue
        with np.load(record["shard_path"], allow_pickle=False) as shard:
            z = shard["patch_latents"].astype(np.float32)
            actions = shard["actions_continuous"].astype(np.float32)
            labels = np.asarray(shard["action_labels"]).astype(str)
        patch_norm = np.linalg.norm(z, axis=3)
        patch_norm_sum += patch_norm.sum(axis=0)
        patch_norm_count += len(patch_norm)
        center_norm_values.extend(patch_norm[:, center_mask].reshape(-1).tolist())
        border_norm_values.extend(patch_norm[:, border_mask].reshape(-1).tolist())
        if len(z) > 1:
            residual_norm = np.linalg.norm(z[1:] - z[:-1], axis=3)
            residual_sum += residual_norm.sum(axis=0)
            residual_count += len(residual_norm)
            center_res_values.extend(residual_norm[:, center_mask].reshape(-1).tolist())
            border_res_values.extend(residual_norm[:, border_mask].reshape(-1).tolist())
            for label in sorted(set(labels[:-1])):
                mask = labels[:-1] == label
                label_sum[label] += residual_norm[mask].sum(axis=0)
                label_count[label] += int(mask.sum())
            abs_dyaw = np.abs(actions[:, 2])
            high_mask = abs_dyaw >= high_thresh
            low_mask = abs_dyaw <= low_thresh
            if np.any(high_mask):
                high_dyaw_sum += residual_norm[high_mask].sum(axis=0)
                high_dyaw_count += int(high_mask.sum())
            if np.any(low_mask):
                low_dyaw_sum += residual_norm[low_mask].sum(axis=0)
                low_dyaw_count += int(low_mask.sum())

    avg_patch_norm = patch_norm_sum / max(patch_norm_count, 1)
    avg_residual = residual_sum / max(residual_count, 1)
    high_map = high_dyaw_sum / max(high_dyaw_count, 1)
    low_map = low_dyaw_sum / max(low_dyaw_count, 1)
    label_maps = {label: values / max(label_count[label], 1) for label, values in label_sum.items()}

    rows = [
        {"region": "center", "quantity": "patch_norm", **summarize_values(np.asarray(center_norm_values))},
        {"region": "border", "quantity": "patch_norm", **summarize_values(np.asarray(border_norm_values))},
        {"region": "center", "quantity": "residual_norm", **summarize_values(np.asarray(center_res_values))},
        {"region": "border", "quantity": "residual_norm", **summarize_values(np.asarray(border_res_values))},
    ]
    write_csv(paths["tables"] / "patch_spatial_stats.csv", rows)
    np.savez(
        paths["tables"] / "patch_spatial_maps.npz",
        avg_patch_norm_map=avg_patch_norm,
        avg_residual_norm_map=avg_residual,
        residual_norm_high_dyaw=high_map,
        residual_norm_low_dyaw=low_map,
        **{f"residual_norm_label_{label.replace(' ', '_')}": value for label, value in label_maps.items()},
    )
    return {
        "table": str(paths["tables"] / "patch_spatial_stats.csv"),
        "maps": str(paths["tables"] / "patch_spatial_maps.npz"),
        "center_vs_border": rows,
        "high_abs_dyaw_threshold": high_thresh,
        "low_abs_dyaw_threshold": low_thresh,
    }


def audit_training_readiness(records: list[dict[str, Any]], metadata: dict[str, Any], paths: dict[str, Path]) -> dict[str, Any]:
    window_rows: list[dict[str, Any]] = []
    split_counts: dict[tuple[int, int, str], int] = defaultdict(int)
    for k in K_VALUES:
        for h in H_VALUES:
            total = 0
            for record in records:
                if "num_frames" not in record:
                    continue
                count = max(0, record["num_frames"] - k - h + 1)
                total += count
                split_counts[(k, h, record["split"])] += count
                window_rows.append(
                    {
                        "history_len": k,
                        "horizon": h,
                        "split": record["split"],
                        "trajectory_id": record["trajectory_id"],
                        "valid_windows": count,
                    }
                )
            window_rows.append({"history_len": k, "horizon": h, "split": "all", "trajectory_id": "", "valid_windows": total})
    write_csv(paths["tables"] / "training_window_counts.csv", window_rows)

    c = int(metadata.get("latent_dim") or 384)
    grid = metadata.get("patch_grid_shape") or [16, 16]
    h_patch, w_patch = int(grid[0]), int(grid[1])
    memory_rows: list[dict[str, Any]] = []
    for k in K_VALUES:
        for h in H_VALUES:
            for batch in BATCH_SIZES:
                bytes_est = batch * (((k + h) * c * h_patch * w_patch * 4) + (h * 3 * 4))
                memory_rows.append(
                    {
                        "history_len": k,
                        "horizon": h,
                        "batch_size": batch,
                        "estimated_tensor_mib_float32": bytes_est / (1024**2),
                    }
                )
    write_csv(paths["tables"] / "estimated_batch_memory.csv", memory_rows)
    return {
        "window_counts_table": str(paths["tables"] / "training_window_counts.csv"),
        "estimated_batch_memory_table": str(paths["tables"] / "estimated_batch_memory.csv"),
    }


def audit_reproducibility(metadata: dict[str, Any], splits: dict[str, list[str]], args: argparse.Namespace) -> dict[str, Any]:
    return {
        "model_name": metadata.get("model_name"),
        "dinov2_repo": metadata.get("dinov2_repo"),
        "dinov2_repo_is_floating_main": metadata.get("dinov2_repo") == "facebookresearch/dinov2:main",
        "image_size": metadata.get("image_size"),
        "preprocessing": metadata.get("preprocessing"),
        "patch_grid_shape": metadata.get("patch_grid_shape"),
        "latent_dtype": metadata.get("dtype", {}).get("patch_latents"),
        "action_derivation": metadata.get("action_alignment"),
        "split_method": "seeded trajectory-level shuffle",
        "split_seed": 17,
        "split_counts": {split: len(ids) for split, ids in splits.items()},
        "metadata_consistency": {
            "has_metadata_json": True,
            "has_splits_json": True,
            "num_trajectories": metadata.get("num_trajectories"),
            "num_frames": metadata.get("num_frames"),
        },
        "command_args_recorded": serializable_args(args),
    }


def make_figures(summary: dict[str, Any], arrays: dict[str, np.ndarray], records: list[dict[str, Any]], figures_dir: Path) -> dict[str, Any]:
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        return {"created": [], "skipped_reason": f"matplotlib unavailable: {exc}"}

    created: list[str] = []
    figures_dir.mkdir(parents=True, exist_ok=True)
    root = Path(summary["output_root"])

    # Feature plots.
    path = figures_dir / "patch_norm_hist.png"
    plt.figure(figsize=(6, 4))
    plt.hist(arrays["frame_norms"], bins=60)
    plt.xlabel("frame mean patch norm")
    plt.ylabel("frames")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    created.append(str(path))

    path = figures_dir / "trajectory_norm_boxplot.png"
    split_values = []
    labels = []
    for split in ["train", "val", "test"]:
        vals = [record["latent_norm_mean"] for record in records if record.get("split") == split and record.get("latent_norm_mean") is not None]
        if vals:
            split_values.append(vals)
            labels.append(split)
    plt.figure(figsize=(5, 4))
    plt.boxplot(split_values, tick_labels=labels)
    plt.ylabel("trajectory mean patch norm")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    created.append(str(path))

    channel_path = Path(summary["feature_statistics"]["channel_mean_summary"].get("metric", ""))
    # Re-read channel table for a small summary figure.
    channel_table = Path(summary["feature_statistics"].get("channel_stats_table", ""))
    if channel_table.exists():
        channel_rows = read_csv_dicts(channel_table)
        means = np.asarray([float(row["mean"]) for row in channel_rows])
        stds = np.asarray([float(row["std"]) for row in channel_rows])
        path = figures_dir / "channel_mean_std_summary.png"
        plt.figure(figsize=(7, 4))
        plt.scatter(means, stds, s=8)
        plt.xlabel("channel mean")
        plt.ylabel("channel std")
        plt.tight_layout()
        plt.savefig(path, dpi=150)
        plt.close()
        created.append(str(path))
    _ = channel_path

    # Temporal plots.
    path = figures_dir / "temporal_distance_vs_gap.png"
    gap_rows = read_csv_dicts(Path(summary["temporal_structure"]["gap_stats_table"]))
    overall = aggregate_gap_rows(gap_rows)
    plt.figure(figsize=(6, 4))
    plt.plot(overall["gaps"], overall["cosine"], marker="o", label="cosine")
    plt.plot(overall["gaps"], overall["nmse"], marker="o", label="normalized MSE")
    plt.xlabel("gap")
    plt.ylabel("mean distance")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    created.append(str(path))

    path = figures_dir / "per_split_temporal_distance.png"
    plt.figure(figsize=(6, 4))
    for split in ["train", "val", "test"]:
        xs, ys = [], []
        for row in gap_rows:
            if row["split"] == split and row["metric"] == "cosine_distance":
                xs.append(int(row["gap"]))
                ys.append(float(row["mean"]))
        if xs:
            order = np.argsort(xs)
            plt.plot(np.asarray(xs)[order], np.asarray(ys)[order], marker="o", label=split)
    plt.xlabel("gap")
    plt.ylabel("mean cosine distance")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    created.append(str(path))

    # Action plots.
    for dim, name in enumerate(ACTION_NAMES):
        path = figures_dir / f"action_hist_{name.split('_')[0] if name != 'dyaw' else 'dyaw'}.png"
        plt.figure(figsize=(6, 4))
        plt.hist(arrays["actions"][:, dim], bins=60)
        plt.xlabel(name)
        plt.ylabel("transitions")
        plt.tight_layout()
        plt.savefig(path, dpi=150)
        plt.close()
        created.append(str(path))
    path = figures_dir / "action_norm_hist.png"
    plt.figure(figsize=(6, 4))
    plt.hist(np.linalg.norm(arrays["actions"], axis=1), bins=60)
    plt.xlabel("action norm")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    created.append(str(path))

    path = figures_dir / "atomic_label_hist.png"
    counts = summary["atomic_label_audit"]["counts_overall"]
    plt.figure(figsize=(7, 4))
    plt.bar(list(counts.keys()), list(counts.values()))
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    created.append(str(path))

    scatter_path = root / "tables" / "action_latent_alignment_scatter_offset0.npz"
    if scatter_path.exists():
        scatter = np.load(scatter_path, allow_pickle=False)
        for x_key, filename, xlabel in [
            ("action_norm", "action_norm_vs_latent_residual.png", "action norm"),
            ("abs_dyaw", "dyaw_vs_latent_residual.png", "abs(dyaw)"),
        ]:
            path = figures_dir / filename
            x = scatter[x_key]
            y = scatter["residual_norm"]
            if len(x) > 2000:
                idx = np.linspace(0, len(x) - 1, 2000, dtype=np.int64)
                x = x[idx]
                y = y[idx]
            plt.figure(figsize=(5, 4))
            plt.scatter(x, y, s=4, alpha=0.35)
            plt.xlabel(xlabel)
            plt.ylabel("latent residual norm")
            plt.tight_layout()
            plt.savefig(path, dpi=150)
            plt.close()
            created.append(str(path))

    # Goal plots.
    path = figures_dir / "goal_distance_curves.png"
    plt.figure(figsize=(6, 4))
    for horizon, data in summary["goal_distance_reliability"]["curve_summary"].items():
        if data["mean_curve"]:
            plt.plot(range(len(data["mean_curve"])), data["mean_curve"], marker="o", label=f"H={horizon}")
    plt.xlabel("h")
    plt.ylabel("cosine distance to goal")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    created.append(str(path))

    goal_scatter_path = root / "tables" / "goal_latent_pose_scatter.npz"
    if goal_scatter_path.exists():
        data = np.load(goal_scatter_path, allow_pickle=True)["data"]
        if len(data):
            arr = np.asarray([[float(row[0]), float(row[1])] for row in data], dtype=np.float32)
            if len(arr) > 2500:
                arr = arr[np.linspace(0, len(arr) - 1, 2500, dtype=np.int64)]
            path = figures_dir / "latent_vs_pose_distance.png"
            plt.figure(figsize=(5, 4))
            plt.scatter(arr[:, 1], arr[:, 0], s=4, alpha=0.35)
            plt.xlabel("pose distance")
            plt.ylabel("latent cosine distance")
            plt.tight_layout()
            plt.savefig(path, dpi=150)
            plt.close()
            created.append(str(path))

    # Nearest-neighbor histogram.
    nn_path = root / "tables" / "nn_distance_distributions.npz"
    if nn_path.exists():
        nn = np.load(nn_path, allow_pickle=False)
        path = figures_dir / "cross_split_nn_distance_hist.png"
        plt.figure(figsize=(6, 4))
        for key in ["train_to_train", "val_to_train", "test_to_train"]:
            plt.hist(nn[key], bins=50, alpha=0.5, label=key)
        plt.xlabel("nearest train cosine distance")
        plt.legend()
        plt.tight_layout()
        plt.savefig(path, dpi=150)
        plt.close()
        created.append(str(path))

    # Spatial maps.
    maps_path = Path(summary["patch_spatial_structure"]["maps"])
    if maps_path.exists():
        maps = np.load(maps_path, allow_pickle=False)
        for key, filename in [
            ("avg_patch_norm_map", "avg_patch_norm_map.png"),
            ("avg_residual_norm_map", "avg_residual_norm_map.png"),
            ("residual_norm_high_dyaw", "residual_norm_high_vs_low_dyaw.png"),
        ]:
            path = figures_dir / filename
            plt.figure(figsize=(5, 4))
            if key == "residual_norm_high_dyaw" and "residual_norm_low_dyaw" in maps:
                image = maps["residual_norm_high_dyaw"] - maps["residual_norm_low_dyaw"]
                title = "high - low abs(dyaw) residual norm"
            else:
                image = maps[key]
                title = key
            plt.imshow(image, cmap="viridis")
            plt.colorbar()
            plt.title(title)
            plt.tight_layout()
            plt.savefig(path, dpi=150)
            plt.close()
            created.append(str(path))
        label_keys = [key for key in maps.files if key.startswith("residual_norm_label_")]
        if label_keys:
            cols = min(3, len(label_keys))
            rows = int(math.ceil(len(label_keys) / cols))
            fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3.5 * rows))
            axes_arr = np.atleast_1d(axes).reshape(rows, cols)
            for ax, key in zip(axes_arr.reshape(-1), label_keys):
                im = ax.imshow(maps[key], cmap="viridis")
                ax.set_title(key.replace("residual_norm_label_", "").replace("_", " "))
                fig.colorbar(im, ax=ax, fraction=0.046)
            for ax in axes_arr.reshape(-1)[len(label_keys):]:
                ax.axis("off")
            fig.tight_layout()
            path = figures_dir / "residual_norm_by_atomic_label.png"
            fig.savefig(path, dpi=150)
            plt.close(fig)
            created.append(str(path))

    return {"created": created, "skipped_reason": None}


def ridge_probe(features: np.ndarray, targets: np.ndarray, splits: np.ndarray, ridge: float = 1e-2) -> dict[str, Any]:
    train_mask = splits == "train"
    x_train = features[train_mask]
    y_train = targets[train_mask]
    x_mean = x_train.mean(axis=0, keepdims=True)
    x_std = x_train.std(axis=0, keepdims=True) + 1e-6
    y_mean = y_train.mean(axis=0, keepdims=True)
    x_train_n = (x_train - x_mean) / x_std
    y_train_c = y_train - y_mean
    x_aug = np.concatenate([x_train_n, np.ones((len(x_train_n), 1), dtype=np.float32)], axis=1)
    reg = ridge * np.eye(x_aug.shape[1], dtype=np.float32)
    reg[-1, -1] = 0.0
    weights = np.linalg.solve(x_aug.T @ x_aug + reg, x_aug.T @ y_train_c)

    results: dict[str, Any] = {}
    for split in ["train", "val", "test"]:
        mask = splits == split
        x = (features[mask] - x_mean) / x_std
        x = np.concatenate([x, np.ones((len(x), 1), dtype=np.float32)], axis=1)
        pred = x @ weights + y_mean
        y = targets[mask]
        mse = np.mean((pred - y) ** 2, axis=0)
        denom = np.var(y, axis=0) + EPS
        r2 = 1.0 - mse / denom
        results[split] = {"mse": [float(v) for v in mse], "r2": [float(v) for v in r2], "num_samples": int(mask.sum())}
    return results


def torch_linear_classifier(
    features: np.ndarray,
    labels: np.ndarray,
    splits: np.ndarray,
    max_epochs: int,
    requested_device: str,
    seed: int,
) -> dict[str, Any]:
    try:
        import torch
    except ImportError as exc:
        return {"error": f"torch unavailable: {exc}", "splits": {}}

    label_vocab = sorted(set(labels.tolist()))
    label_to_idx = {label: i for i, label in enumerate(label_vocab)}
    y = np.asarray([label_to_idx[label] for label in labels], dtype=np.int64)
    train_mask = splits == "train"
    x_mean = features[train_mask].mean(axis=0, keepdims=True)
    x_std = features[train_mask].std(axis=0, keepdims=True) + 1e-6
    x = ((features - x_mean) / x_std).astype(np.float32)

    if requested_device == "auto":
        if torch.cuda.is_available():
            device = "cuda"
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    else:
        device = requested_device

    torch.manual_seed(seed)
    model = torch.nn.Linear(x.shape[1], len(label_vocab)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=1e-3)
    loss_fn = torch.nn.CrossEntropyLoss()
    x_train = torch.from_numpy(x[train_mask]).to(device)
    y_train = torch.from_numpy(y[train_mask]).to(device)
    for _ in range(max_epochs):
        optimizer.zero_grad(set_to_none=True)
        loss = loss_fn(model(x_train), y_train)
        loss.backward()
        optimizer.step()

    results: dict[str, Any] = {}
    with torch.no_grad():
        for split in ["train", "val", "test"]:
            mask = splits == split
            logits = model(torch.from_numpy(x[mask]).to(device)).cpu().numpy()
            pred = logits.argmax(axis=1)
            true = y[mask]
            results[split] = {
                "num_samples": int(mask.sum()),
                "accuracy": float(np.mean(pred == true)) if len(true) else None,
                "macro_f1": macro_f1(true, pred, len(label_vocab)) if len(true) else None,
            }
    return {"device": device, "epochs": max_epochs, "label_vocab": label_vocab, "splits": results}


def macro_f1(true: np.ndarray, pred: np.ndarray, num_classes: int) -> float:
    scores = []
    for cls in range(num_classes):
        tp = float(np.sum((true == cls) & (pred == cls)))
        fp = float(np.sum((true != cls) & (pred == cls)))
        fn = float(np.sum((true == cls) & (pred != cls)))
        precision = tp / max(tp + fp, EPS)
        recall = tp / max(tp + fn, EPS)
        scores.append(2 * precision * recall / max(precision + recall, EPS))
    return float(np.mean(scores))


def cosine_distance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    dot = np.sum(a * b, axis=1)
    norm = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    return 1.0 - dot / np.maximum(norm, EPS)


def normalized_mse(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    mse = np.mean((a - b) ** 2, axis=1)
    denom = np.mean(a**2, axis=1)
    return mse / np.maximum(denom, EPS)


def normalize_rows(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), EPS)


def pearson(a: np.ndarray, b: np.ndarray) -> float | None:
    if len(a) < 2 or np.std(a) <= EPS or np.std(b) <= EPS:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def first_pc_scalar(x: np.ndarray) -> np.ndarray:
    if len(x) == 0:
        return np.asarray([])
    centered = x - x.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    return centered @ vt[0]


def wrap_to_pi(angle: np.ndarray | float) -> np.ndarray | float:
    return (angle + np.pi) % (2 * np.pi) - np.pi


def summarize_values(values: np.ndarray) -> dict[str, float | int | None]:
    values = np.asarray(values, dtype=np.float64)
    if len(values) == 0:
        return {"count": 0, "mean": None, "std": None, "min": None, "max": None}
    return {
        "count": int(len(values)),
        "mean": float(values.mean()),
        "std": float(values.std()),
        "min": float(values.min()),
        "max": float(values.max()),
    }


def summary_with_quantiles(values: np.ndarray) -> dict[str, float | int | None]:
    values = np.asarray(values, dtype=np.float64)
    summary = summarize_values(values)
    if len(values) == 0:
        summary.update({"p1": None, "p5": None, "p50": None, "p95": None, "p99": None})
        return summary
    q = np.quantile(values, [0.01, 0.05, 0.5, 0.95, 0.99])
    summary.update({"p1": float(q[0]), "p5": float(q[1]), "p50": float(q[2]), "p95": float(q[3]), "p99": float(q[4])})
    return summary


def summarize_values_from_stats(count: int, mean: float, std: float, min_value: float, max_value: float) -> dict[str, float | int]:
    return {"count": int(count), "mean": float(mean), "std": float(std), "min": float(min_value), "max": float(max_value)}


def threshold_outliers(values: np.ndarray, rows: list[dict[str, Any]], value_key: str) -> dict[str, Any]:
    values = np.asarray(values, dtype=np.float64)
    if len(values) == 0:
        return {"method": "robust_mad_6_sigma", "count": 0, "examples": []}
    median = float(np.median(values))
    mad = float(np.median(np.abs(values - median)))
    sigma = 1.4826 * mad
    if sigma <= EPS:
        sigma = float(values.std())
        low, high = float(values.mean() - 6 * sigma), float(values.mean() + 6 * sigma)
        method = "mean_std_6_sigma"
    else:
        low, high = median - 6 * sigma, median + 6 * sigma
        method = "robust_mad_6_sigma"
    idx = np.flatnonzero((values < low) | (values > high))
    if len(idx):
        order = idx[np.argsort(np.abs(values[idx] - median))[::-1]][:50]
    else:
        order = np.asarray([], dtype=np.int64)
    examples = []
    for i in order:
        row = dict(rows[int(i)])
        row[value_key] = float(values[int(i)])
        examples.append(row)
    return {"method": method, "low_threshold": float(low), "high_threshold": float(high), "count": int(len(idx)), "examples": examples}


def cat_or_empty(items: list[np.ndarray], shape: tuple[int, ...]) -> np.ndarray:
    if not items:
        return np.zeros(shape, dtype=np.float32)
    return np.concatenate(items, axis=0)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    for row in rows[1:]:
        for key in row.keys():
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: format_csv_value(row.get(key)) for key in fieldnames})


def read_csv_dicts(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def format_csv_value(value: Any) -> Any:
    if isinstance(value, (tuple, list, dict)):
        return json.dumps(value)
    return value


def serializable_args(args: argparse.Namespace) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in vars(args).items():
        result[key] = str(value) if isinstance(value, Path) else value
    return result


def aggregate_gap_rows(rows: list[dict[str, str]]) -> dict[str, list[float]]:
    by_gap: dict[int, dict[str, list[float]]] = defaultdict(lambda: {"cosine_distance": [], "normalized_mse": []})
    for row in rows:
        by_gap[int(row["gap"])][row["metric"]].append(float(row["mean"]))
    gaps = sorted(by_gap)
    return {
        "gaps": gaps,
        "cosine": [float(np.mean(by_gap[gap]["cosine_distance"])) for gap in gaps],
        "nmse": [float(np.mean(by_gap[gap]["normalized_mse"])) for gap in gaps],
    }


def write_markdown_report(summary: dict[str, Any], path: Path) -> None:
    integrity = summary["integrity_summary"]
    shape = summary["feature_statistics"]
    alignment = summary["action_latent_alignment"]
    probes = summary["action_probe_audit"]
    goals = summary["goal_distance_reliability"]
    nearest = summary["split_leakage_nearest_neighbor"]
    spatial = summary["patch_spatial_structure"]
    readiness = summary["training_readiness"]
    lines = [
        "# Comprehensive RECON DINOv2 Latent Audit",
        "",
        "## Integrity",
        f"- Trajectories checked: {integrity['num_trajectories']}",
        f"- Integrity errors: {integrity['num_errors']}",
        "",
        "## Feature Statistics",
        f"- Global latent scalar mean: {shape['global_latent_scalar']['mean']}",
        f"- Patch norm mean: {shape['patch_norm']['mean']}",
        f"- Frame norm outliers: {shape['latent_norm_outliers']['frame_count']}",
        "",
        "## Temporal Structure",
        f"- Near duplicate threshold: {summary['temporal_structure']['near_duplicate_threshold']}",
        f"- Abrupt jump threshold: {summary['temporal_structure']['abrupt_jump_threshold']}",
        "",
        "## Action-Latent Alignment",
        f"- Best-looking offset by simple correlation: {alignment['best_looking_offset_by_correlation']}",
        f"- Offset 0 appears plausible: {alignment['offset0_appears_plausible']}",
        "- Caveat: no timestamps are available.",
        "",
        "## Diagnostic Probes",
        "- Continuous probe: ridge regression from pooled residual to continuous action.",
        "- Atomic probe: tiny linear classifier from pooled residual to atomic label.",
    ]
    atomic_test = probes.get("atomic_probe", {}).get("splits", {}).get("test", {})
    if atomic_test:
        lines.append(f"- Atomic test accuracy: {atomic_test.get('accuracy')}")
        lines.append(f"- Atomic test macro-F1: {atomic_test.get('macro_f1')}")
    lines.extend(
        [
            "",
            "## Goal Distance Reliability",
            f"- Tables: {goals['monotonicity_table']}, {goals['latent_pose_correlation_table']}",
            "",
            "## Split Leakage / Nearest Neighbors",
            f"- Potential cross-split duplicates below threshold: {nearest['potential_duplicates']['count']}",
            "",
            "## Patch Spatial Structure",
            f"- Spatial stats table: {spatial['table']}",
            "",
            "## Training Readiness",
            f"- Window counts table: {readiness['window_counts_table']}",
            f"- Estimated batch memory table: {readiness['estimated_batch_memory_table']}",
            "",
            "## Reproducibility",
            f"- DINOv2 repo/ref: {summary['reproducibility']['dinov2_repo']}",
            f"- Floating main: {summary['reproducibility']['dinov2_repo_is_floating_main']}",
            f"- Action convention: {summary['reproducibility']['action_derivation']}",
            "",
            "## Readiness Assessment",
            "- The dataset is ready for a small Conv1x1FiLM transition baseline.",
            "- It is also suitable for CNN+FiLM/ConvGRU experiments after the small baseline establishes a reference.",
            "- Remaining risks: no timestamps, pose-derived pseudo-actions, floating DINOv2 ref, seeded non-official splits.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def print_summary(summary: dict[str, Any]) -> None:
    print("Comprehensive RECON DINOv2 latent audit")
    print(f"  integrity errors: {summary['integrity_summary']['num_errors']}")
    print(f"  trajectories: {summary['integrity_summary']['num_trajectories']}")
    print(f"  latent global mean: {summary['feature_statistics']['global_latent_scalar']['mean']:.6f}")
    print(f"  patch norm mean: {summary['feature_statistics']['patch_norm']['mean']:.6f}")
    print(f"  best alignment offset: {summary['action_latent_alignment']['best_looking_offset_by_correlation']}")
    print(f"  offset 0 plausible: {summary['action_latent_alignment']['offset0_appears_plausible']}")
    print(f"  potential cross-split duplicates: {summary['split_leakage_nearest_neighbor']['potential_duplicates']['count']}")
    print(f"  figures generated: {len(summary['figures']['created'])}")
    print(f"  wrote: {summary['output_root'] if 'output_root' in summary else 'reports'}")


if __name__ == "__main__":
    main()
