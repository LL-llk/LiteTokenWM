#!/usr/bin/env python3
"""Analyze precomputed RECON DINOv2 patch latents without training a model."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import sys
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from recon_latents.io import read_json, write_json  # noqa: E402


ACTION_NAMES = ["dx_local", "dy_local", "dyaw"]
GAPS = [1, 2, 4, 8]
GOAL_HORIZONS = [4, 8]
EPS = 1e-8


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--latent-root", type=Path, default=Path("data/processed/recon_dinov2_vits14_224"))
    parser.add_argument("--report-path", type=Path, default=Path("reports/recon_dinov2/latent_analysis_summary.json"))
    parser.add_argument("--figures-dir", type=Path, default=Path("reports/recon_dinov2/figures"))
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--max-goal-windows-per-trajectory", type=int, default=32)
    parser.add_argument("--hist-bins", type=int, default=40)
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()

    metadata = read_json(args.latent_root / "metadata.json")
    splits = read_json(args.latent_root / "splits.json")
    split_lookup = {trajectory_id: split for split, ids in splits.items() for trajectory_id in ids}
    rng = np.random.default_rng(args.seed)

    temporal: dict[int, dict[str, list[float]]] = {
        gap: {"cosine_distance": [], "normalized_mse": []} for gap in GAPS
    }
    identity: dict[int, dict[str, list[float]]] = {
        gap: {"cosine_distance": [], "normalized_mse": []} for gap in GAPS
    }
    goal_curves: dict[int, list[np.ndarray]] = {horizon: [] for horizon in GOAL_HORIZONS}
    goal_nonincreasing: dict[int, list[bool]] = {horizon: [] for horizon in GOAL_HORIZONS}
    goal_adjacent_decreases: dict[int, list[float]] = {horizon: [] for horizon in GOAL_HORIZONS}
    label_counts_by_split: dict[str, Counter[str]] = defaultdict(Counter)
    actions_all: list[np.ndarray] = []
    action_locations: list[tuple[str, int]] = []

    total_frames = 0
    total_transitions = 0
    patch_shapes = Counter()
    latent_dims = Counter()
    errors: list[str] = []

    for traj in metadata["trajectories"]:
        trajectory_id = str(traj["trajectory_id"])
        split = str(traj.get("split") or split_lookup.get(trajectory_id, "unknown"))
        shard_path = args.latent_root / "shards" / traj["shard_file"]
        if not shard_path.exists():
            errors.append(f"missing shard: {shard_path}")
            continue

        with np.load(shard_path, allow_pickle=False) as shard:
            z = shard["patch_latents"]
            actions = shard["actions_continuous"]
            labels = shard["action_labels"]

            total_frames += int(len(z))
            total_transitions += int(len(actions))
            if z.ndim == 4:
                patch_shapes[tuple(int(v) for v in z.shape[1:3])] += 1
                latent_dims[int(z.shape[3])] += 1
            label_counts_by_split[split].update(str(label) for label in labels)
            actions_all.append(actions.astype(np.float32))
            action_locations.extend((trajectory_id, timestep) for timestep in range(len(actions)))

            z_flat = z.astype(np.float32).reshape(len(z), -1)
            update_temporal_metrics(z_flat, temporal, identity)
            update_goal_metrics(z_flat, goal_curves, goal_nonincreasing, goal_adjacent_decreases, rng, args.max_goal_windows_per_trajectory)

    actions_arr = np.concatenate(actions_all, axis=0) if actions_all else np.zeros((0, 3), dtype=np.float32)
    summary = {
        "latent_root": str(args.latent_root),
        "dataset_shape_summary": {
            "num_trajectories": int(len(metadata.get("trajectories", []))),
            "num_frames": int(total_frames),
            "num_transitions": int(total_transitions),
            "patch_grid_shape": most_common_key(patch_shapes),
            "latent_dim": most_common_key(latent_dims),
            "patch_grid_shape_histogram": stringify_counter(patch_shapes),
            "latent_dim_histogram": stringify_counter(latent_dims),
            "split_counts": {split: int(len(ids)) for split, ids in splits.items()},
        },
        "temporal_smoothness": {
            "metric_definitions": metric_definitions(),
            "gaps": summarize_metric_lists(temporal),
        },
        "continuous_action_statistics": summarize_actions(actions_arr, action_locations, args.hist_bins),
        "atomic_label_statistics": {
            "label_vocabulary": metadata.get("action_vocabulary", []),
            "counts_per_split": {
                split: {label: int(count) for label, count in counts.items()}
                for split, counts in sorted(label_counts_by_split.items())
            },
        },
        "goal_distance_monotonicity": summarize_goal_metrics(goal_curves, goal_nonincreasing, goal_adjacent_decreases),
        "identity_baseline": {
            "description": "Predict z[t+h] as z[t]; this is a no-action/no-dynamics baseline.",
            "metric_definitions": metric_definitions(),
            "one_step": summarize_metric_lists({1: identity[1]})["1"],
            "multi_step": summarize_metric_lists(identity),
        },
        "errors": errors,
    }

    if args.no_plots:
        summary["plots"] = {"created": [], "skipped_reason": "--no-plots"}
    else:
        summary["plots"] = make_plots(summary, actions_arr, args.figures_dir)

    write_json(args.report_path, summary)
    print_summary(summary, args.report_path)
    if errors:
        raise SystemExit(1)


def update_temporal_metrics(
    z_flat: np.ndarray,
    temporal: dict[int, dict[str, list[float]]],
    identity: dict[int, dict[str, list[float]]],
) -> None:
    for gap in GAPS:
        if len(z_flat) <= gap:
            continue
        a = z_flat[:-gap]
        b = z_flat[gap:]
        cosine = cosine_distance(a, b)
        nmse = normalized_mse(a, b)
        temporal[gap]["cosine_distance"].extend(cosine.tolist())
        temporal[gap]["normalized_mse"].extend(nmse.tolist())
        identity[gap]["cosine_distance"].extend(cosine.tolist())
        identity[gap]["normalized_mse"].extend(nmse.tolist())


def update_goal_metrics(
    z_flat: np.ndarray,
    goal_curves: dict[int, list[np.ndarray]],
    nonincreasing: dict[int, list[bool]],
    adjacent_decreases: dict[int, list[float]],
    rng: np.random.Generator,
    max_windows_per_trajectory: int,
) -> None:
    for horizon in GOAL_HORIZONS:
        if len(z_flat) <= horizon:
            continue
        starts = np.arange(0, len(z_flat) - horizon, dtype=np.int64)
        if len(starts) > max_windows_per_trajectory:
            starts = rng.choice(starts, size=max_windows_per_trajectory, replace=False)
        for start in starts:
            goal = z_flat[start + horizon : start + horizon + 1]
            curve = cosine_distance(z_flat[start : start + horizon + 1], np.repeat(goal, horizon + 1, axis=0))
            goal_curves[horizon].append(curve)
            diffs = np.diff(curve)
            nonincreasing[horizon].append(bool(np.all(diffs <= 1e-6)))
            adjacent_decreases[horizon].append(float(np.mean(diffs <= 1e-6)))


def cosine_distance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    dot = np.sum(a * b, axis=1)
    norm = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    return 1.0 - dot / np.maximum(norm, EPS)


def normalized_mse(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    mse = np.mean((a - b) ** 2, axis=1)
    denom = np.mean(a**2, axis=1)
    return mse / np.maximum(denom, EPS)


def summarize_metric_lists(metrics: dict[int, dict[str, list[float]]]) -> dict[str, dict[str, dict[str, float | int | None]]]:
    return {
        str(gap): {
            metric_name: summarize_values(np.asarray(values, dtype=np.float64))
            for metric_name, values in metric_values.items()
        }
        for gap, metric_values in metrics.items()
    }


def summarize_values(values: np.ndarray) -> dict[str, float | int | None]:
    if len(values) == 0:
        return {"count": 0, "mean": None, "std": None, "min": None, "max": None}
    return {
        "count": int(len(values)),
        "mean": float(values.mean()),
        "std": float(values.std()),
        "min": float(values.min()),
        "max": float(values.max()),
    }


def summarize_actions(
    actions: np.ndarray,
    locations: list[tuple[str, int]],
    hist_bins: int,
) -> dict[str, Any]:
    per_dim: dict[str, Any] = {}
    for dim, name in enumerate(ACTION_NAMES):
        values = actions[:, dim] if len(actions) else np.asarray([], dtype=np.float32)
        stats = summarize_values(values.astype(np.float64))
        if len(values):
            quantiles = np.quantile(values, [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99])
            counts, edges = np.histogram(values, bins=hist_bins)
            outliers = detect_outliers(values, locations)
        else:
            quantiles = np.asarray([])
            counts = np.asarray([], dtype=np.int64)
            edges = np.asarray([], dtype=np.float32)
            outliers = {"method": "robust_mad_6_sigma", "count": 0, "examples": []}
        per_dim[name] = {
            **stats,
            "quantiles": {
                key: float(value)
                for key, value in zip(["p01", "p05", "p25", "p50", "p75", "p95", "p99"], quantiles)
            },
            "histogram": {
                "bin_edges": [float(v) for v in edges.tolist()],
                "counts": [int(v) for v in counts.tolist()],
            },
            "large_outliers": outliers,
        }
    return {
        "num_actions": int(len(actions)),
        "dimensions": ACTION_NAMES,
        "per_dimension": per_dim,
    }


def detect_outliers(values: np.ndarray, locations: list[tuple[str, int]]) -> dict[str, Any]:
    median = float(np.median(values))
    mad = float(np.median(np.abs(values - median)))
    robust_sigma = 1.4826 * mad
    if robust_sigma <= EPS:
        mean = float(values.mean())
        std = float(values.std())
        low = mean - 6.0 * std
        high = mean + 6.0 * std
        method = "mean_std_6_sigma"
    else:
        low = median - 6.0 * robust_sigma
        high = median + 6.0 * robust_sigma
        method = "robust_mad_6_sigma"
    mask = (values < low) | (values > high)
    outlier_indices = np.flatnonzero(mask)
    if len(outlier_indices):
        order = outlier_indices[np.argsort(np.abs(values[outlier_indices]))[::-1]][:10]
    else:
        order = np.asarray([], dtype=np.int64)
    return {
        "method": method,
        "low_threshold": float(low),
        "high_threshold": float(high),
        "count": int(len(outlier_indices)),
        "examples": [
            {
                "trajectory_id": locations[int(index)][0],
                "timestep": int(locations[int(index)][1]),
                "value": float(values[int(index)]),
            }
            for index in order
        ],
    }


def summarize_goal_metrics(
    curves_by_horizon: dict[int, list[np.ndarray]],
    nonincreasing_by_horizon: dict[int, list[bool]],
    adjacent_decreases_by_horizon: dict[int, list[float]],
) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "distance_metric": "cosine_distance",
        "horizons": {},
    }
    for horizon, curves in curves_by_horizon.items():
        if not curves:
            summary["horizons"][str(horizon)] = {
                "num_windows": 0,
                "nonincreasing_fraction": None,
                "adjacent_decrease_fraction": None,
                "mean_curve": [],
                "std_curve": [],
            }
            continue
        arr = np.stack(curves, axis=0)
        summary["horizons"][str(horizon)] = {
            "num_windows": int(len(curves)),
            "nonincreasing_fraction": float(np.mean(nonincreasing_by_horizon[horizon])),
            "adjacent_decrease_fraction": float(np.mean(adjacent_decreases_by_horizon[horizon])),
            "mean_curve": [float(v) for v in arr.mean(axis=0).tolist()],
            "std_curve": [float(v) for v in arr.std(axis=0).tolist()],
        }
    return summary


def make_plots(summary: dict[str, Any], actions: np.ndarray, figures_dir: Path) -> dict[str, Any]:
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        return {"created": [], "skipped_reason": f"matplotlib unavailable: {exc}"}

    figures_dir.mkdir(parents=True, exist_ok=True)
    created: list[str] = []

    gaps = [int(gap) for gap in summary["temporal_smoothness"]["gaps"].keys()]
    cosine_means = [
        summary["temporal_smoothness"]["gaps"][str(gap)]["cosine_distance"]["mean"] for gap in gaps
    ]
    nmse_means = [
        summary["temporal_smoothness"]["gaps"][str(gap)]["normalized_mse"]["mean"] for gap in gaps
    ]
    path = figures_dir / "temporal_distance_vs_gap.png"
    plt.figure(figsize=(6, 4))
    plt.plot(gaps, cosine_means, marker="o", label="cosine distance")
    plt.plot(gaps, nmse_means, marker="o", label="normalized MSE")
    plt.xlabel("gap")
    plt.ylabel("mean distance")
    plt.title("Temporal latent distance")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    created.append(str(path))

    if len(actions):
        path = figures_dir / "action_histograms.png"
        fig, axes = plt.subplots(1, 3, figsize=(10, 3))
        for dim, name in enumerate(ACTION_NAMES):
            axes[dim].hist(actions[:, dim], bins=40)
            axes[dim].set_title(name)
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)
        created.append(str(path))

    path = figures_dir / "goal_distance_curves.png"
    plt.figure(figsize=(6, 4))
    for horizon, data in summary["goal_distance_monotonicity"]["horizons"].items():
        if data["mean_curve"]:
            plt.plot(range(len(data["mean_curve"])), data["mean_curve"], marker="o", label=f"H={horizon}")
    plt.xlabel("h")
    plt.ylabel("cosine distance to goal")
    plt.title("Future goal distance curves")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    created.append(str(path))

    return {"created": created, "skipped_reason": None}


def metric_definitions() -> dict[str, str]:
    return {
        "cosine_distance": "1 - cosine_similarity(flattened z_a, flattened z_b)",
        "normalized_mse": "mean((z_a - z_b)^2) / mean(z_a^2), computed on flattened patch latents",
    }


def most_common_key(counter: Counter[Any]) -> Any:
    if not counter:
        return None
    key = counter.most_common(1)[0][0]
    if isinstance(key, tuple):
        return [int(v) for v in key]
    return int(key) if isinstance(key, (np.integer, int)) else key


def stringify_counter(counter: Counter[Any]) -> dict[str, int]:
    return {str(key): int(value) for key, value in counter.items()}


def print_summary(summary: dict[str, Any], report_path: Path) -> None:
    shape = summary["dataset_shape_summary"]
    print("RECON DINOv2 latent analysis")
    print(f"  trajectories: {shape['num_trajectories']}")
    print(f"  frames: {shape['num_frames']}")
    print(f"  transitions: {shape['num_transitions']}")
    print(f"  patch grid: {shape['patch_grid_shape']}")
    print(f"  latent dim: {shape['latent_dim']}")
    print(f"  split counts: {shape['split_counts']}")
    print("  temporal cosine distance means:")
    for gap, data in summary["temporal_smoothness"]["gaps"].items():
        print(f"    gap {gap}: {data['cosine_distance']['mean']:.6f}")
    print("  identity baseline normalized MSE means:")
    for gap, data in summary["identity_baseline"]["multi_step"].items():
        print(f"    gap {gap}: {data['normalized_mse']['mean']:.6f}")
    print(f"  plots: {summary['plots']}")
    print(f"  wrote: {report_path}")


if __name__ == "__main__":
    main()
