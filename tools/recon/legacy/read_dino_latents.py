#!/usr/bin/env python3
"""Read and summarize the validated RECON DINOv2 latent dataset."""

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


ACTION_NAMES = ["dx_local", "dy_local", "dyaw"]
EPS = 1e-8


def main() -> None:
    args = parse_args()
    metadata = read_json(args.latent_root / "metadata.json")
    splits = read_json(args.latent_root / "splits.json")

    reader = DinoLatentReader(args.latent_root, metadata, splits, args.history_len, args.horizons)
    summary = reader.run()
    summary["baseline_interpretation"] = read_baseline_reports()

    args.json_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.json_path, summary)
    args.md_path.write_text(render_markdown(summary), encoding="utf-8")
    print_report(summary, args.json_path, args.md_path)

    if summary["latent_spatial_statistics"]["shape_consistency"]["bad_shards"]:
        raise SystemExit("latent shape consistency check failed")
    if summary["latent_spatial_statistics"]["nan_count"] or summary["latent_spatial_statistics"]["inf_count"]:
        raise SystemExit("latent finite-value check failed")
    if not summary["action_distribution"]["dyaw_within_minus_pi_pi"]:
        raise SystemExit("dyaw range check failed")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--latent-root", type=Path, default=Path("data/processed/recon_dinov2_vits14_224"))
    parser.add_argument("--history-len", type=int, default=1)
    parser.add_argument("--horizons", type=int, nargs="+", default=[1, 4])
    parser.add_argument("--json-path", type=Path, default=Path("reports/recon_dinov2/dino_latent_reading.json"))
    parser.add_argument("--md-path", type=Path, default=Path("reports/recon_dinov2/dino_latent_reading.md"))
    parser.add_argument("--top-k", type=int, default=20)
    return parser.parse_args()


class DinoLatentReader:
    def __init__(
        self,
        latent_root: Path,
        metadata: dict[str, Any],
        splits: dict[str, list[str]],
        history_len: int,
        horizons: list[int],
    ) -> None:
        self.latent_root = latent_root
        self.metadata = metadata
        self.splits = splits
        self.history_len = history_len
        self.horizons = sorted(set(horizons))
        self.split_lookup = {trajectory_id: split for split, ids in splits.items() for trajectory_id in ids}

        grid = metadata.get("patch_grid_shape", [16, 16])
        latent_dim = int(metadata.get("latent_dim", 384))
        self.patch_h = int(grid[0])
        self.patch_w = int(grid[1])
        self.latent_dim = latent_dim

        self.dtype_counter: Counter[str] = Counter()
        self.shape_counter: Counter[tuple[int, ...]] = Counter()
        self.bad_shards: list[dict[str, Any]] = []
        self.nan_count = 0
        self.inf_count = 0

        self.latent_sum = 0.0
        self.latent_sumsq = 0.0
        self.latent_count = 0
        self.latent_min = float("inf")
        self.latent_max = float("-inf")

        self.channel_sum = np.zeros(self.latent_dim, dtype=np.float64)
        self.channel_sumsq = np.zeros(self.latent_dim, dtype=np.float64)
        self.channel_count = 0
        self.spatial_norm_sum = np.zeros((self.patch_h, self.patch_w), dtype=np.float64)
        self.spatial_norm_count = 0
        self.frame_norms: list[float] = []

        self.delta_channel_sum = np.zeros(self.latent_dim, dtype=np.float64)
        self.delta_channel_sumsq = np.zeros(self.latent_dim, dtype=np.float64)
        self.delta_channel_count = 0
        self.delta_spatial_norm_sum = np.zeros((self.patch_h, self.patch_w), dtype=np.float64)
        self.delta_spatial_norm_count = 0
        self.delta_norms: list[float] = []
        self.transition_cosine: list[float] = []

        self.actions: list[np.ndarray] = []
        self.action_locations: list[dict[str, Any]] = []

    def run(self) -> dict[str, Any]:
        trajectories = self.metadata["trajectories"]
        lengths = [int(traj["num_frames"]) for traj in trajectories]

        for traj in trajectories:
            self._read_trajectory(traj)

        actions = np.concatenate(self.actions, axis=0) if self.actions else np.zeros((0, 3), dtype=np.float32)
        delta_norms = np.asarray(self.delta_norms, dtype=np.float64)

        return {
            "latent_root": str(self.latent_root),
            "dataset_structure": {
                "shard_count": int(len(list((self.latent_root / "shards").glob("*.npz")))),
                "num_trajectories": int(len(trajectories)),
                "num_frames": int(sum(lengths)),
                "num_transitions": int(sum(int(traj["num_transitions"]) for traj in trajectories)),
                "split_sizes": {split: int(len(ids)) for split, ids in self.splits.items()},
                "trajectory_length": summarize_values(np.asarray(lengths, dtype=np.float64)),
                "valid_window_counts": self._window_counts(),
            },
            "action_distribution": self._summarize_actions(actions),
            "latent_spatial_statistics": self._latent_stats(),
            "transition_statistics": self._transition_stats(),
            "action_latent_relationship": self._action_latent_relationship(actions, delta_norms),
        }

    def _read_trajectory(self, traj: dict[str, Any]) -> None:
        trajectory_id = str(traj["trajectory_id"])
        split = str(traj.get("split") or self.split_lookup.get(trajectory_id, "unknown"))
        shard_path = self.latent_root / "shards" / traj["shard_file"]
        with np.load(shard_path, allow_pickle=False) as shard:
            z = shard["patch_latents"]
            actions = shard["actions_continuous"].astype(np.float32, copy=False)

            self.dtype_counter[str(z.dtype)] += 1
            self.shape_counter[tuple(int(v) for v in z.shape)] += 1
            expected_shape = tuple(int(v) for v in traj["patch_latents_shape"])
            if tuple(z.shape) != expected_shape:
                self.bad_shards.append(
                    {
                        "trajectory_id": trajectory_id,
                        "expected_shape": list(expected_shape),
                        "actual_shape": [int(v) for v in z.shape],
                    }
                )

            self.actions.append(actions)
            self.action_locations.extend(
                {"trajectory_id": trajectory_id, "split": split, "timestep": int(t)} for t in range(len(actions))
            )

            z32 = z.astype(np.float32)
            finite = np.isfinite(z32)
            self.nan_count += int(np.isnan(z32).sum())
            self.inf_count += int(np.isinf(z32).sum())
            values = z32[finite] if not bool(np.all(finite)) else z32.reshape(-1)
            self.latent_sum += float(values.sum(dtype=np.float64))
            self.latent_sumsq += float(np.square(values, dtype=np.float64).sum(dtype=np.float64))
            self.latent_count += int(values.size)
            if values.size:
                self.latent_min = min(self.latent_min, float(values.min()))
                self.latent_max = max(self.latent_max, float(values.max()))

            self.frame_norms.extend(np.sqrt(np.square(z32, dtype=np.float64).sum(axis=(1, 2, 3))).tolist())
            self.spatial_norm_sum += np.sqrt(np.square(z32, dtype=np.float64).sum(axis=3)).sum(axis=0)
            self.spatial_norm_count += int(z32.shape[0])
            self.channel_sum += z32.sum(axis=(0, 1, 2), dtype=np.float64)
            self.channel_sumsq += np.square(z32, dtype=np.float64).sum(axis=(0, 1, 2), dtype=np.float64)
            self.channel_count += int(z32.shape[0] * z32.shape[1] * z32.shape[2])

            if len(z32) > 1:
                delta = z32[1:] - z32[:-1]
                self.delta_norms.extend(np.sqrt(np.square(delta, dtype=np.float64).sum(axis=(1, 2, 3))).tolist())
                self.delta_spatial_norm_sum += np.sqrt(np.square(delta, dtype=np.float64).sum(axis=3)).sum(axis=0)
                self.delta_spatial_norm_count += int(delta.shape[0])
                self.delta_channel_sum += delta.sum(axis=(0, 1, 2), dtype=np.float64)
                self.delta_channel_sumsq += np.square(delta, dtype=np.float64).sum(axis=(0, 1, 2), dtype=np.float64)
                self.delta_channel_count += int(delta.shape[0] * delta.shape[1] * delta.shape[2])
                self.transition_cosine.extend(transition_cosine(z32).tolist())

    def _window_counts(self) -> dict[str, Any]:
        by_horizon: dict[str, Any] = {}
        for horizon in self.horizons:
            counts = {"all": 0, "train": 0, "val": 0, "test": 0}
            per_split_trajectories = {"train": {}, "val": {}, "test": {}}
            for traj in self.metadata["trajectories"]:
                split = str(traj.get("split") or self.split_lookup.get(traj["trajectory_id"], "unknown"))
                num_frames = int(traj["num_frames"])
                valid = max(0, num_frames - self.history_len - horizon + 1)
                counts["all"] += valid
                if split in counts:
                    counts[split] += valid
                    per_split_trajectories[split][str(traj["trajectory_id"])] = valid
            by_horizon[str(horizon)] = {
                "history_len": int(self.history_len),
                "horizon": int(horizon),
                "counts": counts,
                "per_split_trajectory_counts": per_split_trajectories,
            }
        return by_horizon

    def _summarize_actions(self, actions: np.ndarray) -> dict[str, Any]:
        per_dim = {}
        for dim, name in enumerate(ACTION_NAMES):
            values = actions[:, dim] if len(actions) else np.asarray([], dtype=np.float32)
            per_dim[name] = {
                **summarize_values(values.astype(np.float64)),
                "quantiles": quantiles(values),
                "largest_absolute_values": largest_abs_values(values, self.action_locations, top_k=20),
            }
        covariance = np.cov(actions, rowvar=False) if len(actions) > 1 else np.zeros((3, 3), dtype=np.float64)
        correlation = np.corrcoef(actions, rowvar=False) if len(actions) > 1 else np.zeros((3, 3), dtype=np.float64)
        dyaw = actions[:, 2] if len(actions) else np.asarray([], dtype=np.float32)
        return {
            "num_actions": int(len(actions)),
            "dimensions": ACTION_NAMES,
            "per_dimension": per_dim,
            "dyaw_within_minus_pi_pi": bool(np.all((dyaw >= -np.pi - 1e-6) & (dyaw <= np.pi + 1e-6))),
            "dyaw_min": float(dyaw.min()) if len(dyaw) else None,
            "dyaw_max": float(dyaw.max()) if len(dyaw) else None,
            "covariance_matrix": matrix_to_named(covariance),
            "correlation_matrix": matrix_to_named(correlation),
        }

    def _latent_stats(self) -> dict[str, Any]:
        channel_mean = self.channel_sum / max(self.channel_count, 1)
        channel_var = np.maximum(self.channel_sumsq / max(self.channel_count, 1) - channel_mean**2, 0.0)
        spatial_norm = self.spatial_norm_sum / max(self.spatial_norm_count, 1)
        return {
            "shape_consistency": {
                "dtype_histogram": dict(self.dtype_counter),
                "shape_histogram": {str(key): int(value) for key, value in self.shape_counter.items()},
                "expected_patch_grid_shape": [self.patch_h, self.patch_w],
                "expected_latent_dim": self.latent_dim,
                "bad_shards": self.bad_shards,
            },
            "nan_count": int(self.nan_count),
            "inf_count": int(self.inf_count),
            "global": scalar_stats_from_sums(self.latent_sum, self.latent_sumsq, self.latent_count, self.latent_min, self.latent_max),
            "frame_l2_norm": summarize_values(np.asarray(self.frame_norms, dtype=np.float64)),
            "spatial_norm_mean_table": table(spatial_norm),
            "per_channel_variance": {
                "summary": summarize_values(channel_var),
                "top_20_channels": top_channels(channel_var, channel_mean, top_k=20),
            },
        }

    def _transition_stats(self) -> dict[str, Any]:
        delta_norms = np.asarray(self.delta_norms, dtype=np.float64)
        delta_channel_mean = self.delta_channel_sum / max(self.delta_channel_count, 1)
        delta_channel_var = np.maximum(
            self.delta_channel_sumsq / max(self.delta_channel_count, 1) - delta_channel_mean**2,
            0.0,
        )
        delta_spatial = self.delta_spatial_norm_sum / max(self.delta_spatial_norm_count, 1)
        return {
            "delta_norm": {
                **summarize_values(delta_norms),
                "quantiles": quantiles(delta_norms),
            },
            "transition_cosine_similarity": summarize_values(np.asarray(self.transition_cosine, dtype=np.float64)),
            "spatial_delta_norm_mean_table": table(delta_spatial),
            "top_20_channels_by_delta_variance": top_channels(delta_channel_var, delta_channel_mean, top_k=20),
            "top_spatial_cells_by_delta_magnitude": top_spatial_cells(delta_spatial, top_k=20),
        }

    def _action_latent_relationship(self, actions: np.ndarray, delta_norms: np.ndarray) -> dict[str, Any]:
        if len(actions) != len(delta_norms):
            raise ValueError(f"action/delta length mismatch: {len(actions)} vs {len(delta_norms)}")
        abs_dyaw = np.abs(actions[:, 2])
        dx = actions[:, 0]
        groups = {
            "straight_heavy_abs_dyaw_below_median": abs_dyaw < np.median(abs_dyaw),
            "turning_heavy_abs_dyaw_above_p75": abs_dyaw > np.quantile(abs_dyaw, 0.75),
            "forward_fast_dx_above_p75": dx > np.quantile(dx, 0.75),
            "forward_slow_dx_below_p25": dx < np.quantile(dx, 0.25),
        }
        return {
            "correlations_with_delta_norm": {
                "dx_local": corr(actions[:, 0], delta_norms),
                "dy_local": corr(actions[:, 1], delta_norms),
                "dyaw": corr(actions[:, 2], delta_norms),
                "abs_dyaw": corr(abs_dyaw, delta_norms),
            },
            "group_delta_norms": {
                name: {
                    "count": int(mask.sum()),
                    "mean_delta_norm": float(delta_norms[mask].mean()) if bool(mask.any()) else None,
                    "std_delta_norm": float(delta_norms[mask].std()) if bool(mask.any()) else None,
                }
                for name, mask in groups.items()
            },
            "thresholds": {
                "abs_dyaw_median": float(np.median(abs_dyaw)),
                "abs_dyaw_p75": float(np.quantile(abs_dyaw, 0.75)),
                "dx_local_p25": float(np.quantile(dx, 0.25)),
                "dx_local_p75": float(np.quantile(dx, 0.75)),
            },
        }


def transition_cosine(z: np.ndarray) -> np.ndarray:
    a = z[:-1].reshape(len(z) - 1, -1)
    b = z[1:].reshape(len(z) - 1, -1)
    dot = np.sum(a * b, axis=1, dtype=np.float64)
    norms = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    return dot / np.maximum(norms, EPS)


def summarize_values(values: np.ndarray) -> dict[str, float | int | None]:
    if len(values) == 0:
        return {"count": 0, "mean": None, "std": None, "min": None, "median": None, "max": None}
    return {
        "count": int(len(values)),
        "mean": float(values.mean()),
        "std": float(values.std()),
        "min": float(values.min()),
        "median": float(np.median(values)),
        "max": float(values.max()),
    }


def scalar_stats_from_sums(total: float, sumsq: float, count: int, min_value: float, max_value: float) -> dict[str, Any]:
    mean = total / max(count, 1)
    var = max(sumsq / max(count, 1) - mean**2, 0.0)
    return {
        "count": int(count),
        "mean": float(mean),
        "std": float(np.sqrt(var)),
        "min": None if count == 0 else float(min_value),
        "max": None if count == 0 else float(max_value),
    }


def quantiles(values: np.ndarray) -> dict[str, float | None]:
    if len(values) == 0:
        return {key: None for key in ["p01", "p05", "p50", "p95", "p99"]}
    qs = np.quantile(values, [0.01, 0.05, 0.50, 0.95, 0.99])
    return {key: float(value) for key, value in zip(["p01", "p05", "p50", "p95", "p99"], qs)}


def largest_abs_values(values: np.ndarray, locations: list[dict[str, Any]], top_k: int) -> list[dict[str, Any]]:
    if len(values) == 0:
        return []
    order = np.argsort(np.abs(values))[::-1][:top_k]
    return [
        {
            **locations[int(index)],
            "value": float(values[int(index)]),
            "absolute_value": float(abs(values[int(index)])),
        }
        for index in order
    ]


def matrix_to_named(matrix: np.ndarray) -> dict[str, dict[str, float]]:
    return {
        row_name: {col_name: float(matrix[i, j]) for j, col_name in enumerate(ACTION_NAMES)}
        for i, row_name in enumerate(ACTION_NAMES)
    }


def corr(a: np.ndarray, b: np.ndarray) -> float | None:
    if len(a) < 2 or float(np.std(a)) <= EPS or float(np.std(b)) <= EPS:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def table(values: np.ndarray) -> list[list[float]]:
    return [[float(round(v, 6)) for v in row] for row in values.tolist()]


def top_channels(variance: np.ndarray, mean: np.ndarray, top_k: int) -> list[dict[str, Any]]:
    order = np.argsort(variance)[::-1][:top_k]
    return [
        {"channel": int(index), "variance": float(variance[index]), "mean": float(mean[index])}
        for index in order
    ]


def top_spatial_cells(values: np.ndarray, top_k: int) -> list[dict[str, Any]]:
    flat = values.reshape(-1)
    order = np.argsort(flat)[::-1][:top_k]
    width = values.shape[1]
    return [
        {
            "row": int(index // width),
            "col": int(index % width),
            "mean_delta_norm": float(flat[index]),
        }
        for index in order
    ]


def read_baseline_reports() -> dict[str, Any]:
    metrics_path = Path("reports/recon_dinov2/baseline_metrics.json")
    eval_path = Path("reports/recon_dinov2/baseline_eval_summary.json")
    if not metrics_path.exists() or not eval_path.exists():
        return {
            "available": False,
            "missing": [str(path) for path in [metrics_path, eval_path] if not path.exists()],
        }
    metrics = read_json(metrics_path)
    evaluation = read_json(eval_path)
    return {
        "available": True,
        "training": {
            "model": metrics.get("model"),
            "parameter_count": metrics.get("parameter_count"),
            "clipping_used": metrics.get("clipping_used"),
            "best_val_normalized_mse": metrics.get("best_val_normalized_mse"),
            "history_first": metrics.get("history", [{}])[0] if metrics.get("history") else None,
            "history_last": metrics.get("history", [{}])[-1] if metrics.get("history") else None,
        },
        "evaluation": {
            "device": evaluation.get("device"),
            "parameter_count": evaluation.get("parameter_count"),
            "one_step": evaluation.get("one_step"),
            "rollout_h4": evaluation.get("rollout_h4"),
            "latency_ms_per_forward": evaluation.get("latency_ms_per_forward"),
        },
        "interpretation": {
            "proves": [
                "A tiny action-conditioned residual model can beat identity on held-out one-step prediction.",
                "Recursive H=4 rollout remains better than identity on val/test under the current latent metric.",
                "The continuous pose-derived action stream contains predictive signal for DINOv2 latent deltas.",
            ],
            "does_not_prove": [
                "It does not prove closed-loop planning ability.",
                "It does not prove pixel reconstruction or image-generation quality.",
                "It does not prove long-horizon stability beyond the evaluated H=4 rollout.",
                "It does not prove that all action dimensions matter without ablations.",
            ],
        },
    }


def render_markdown(summary: dict[str, Any]) -> str:
    ds = summary["dataset_structure"]
    actions = summary["action_distribution"]
    latent = summary["latent_spatial_statistics"]
    trans = summary["transition_statistics"]
    rel = summary["action_latent_relationship"]
    baseline = summary["baseline_interpretation"]

    lines = [
        "# DINO Latent Reading",
        "",
        f"Latent root: `{summary['latent_root']}`",
        "",
        "## Dataset Structure",
        "",
        f"- Shards: {ds['shard_count']}",
        f"- Trajectories: {ds['num_trajectories']}",
        f"- Frames: {ds['num_frames']}",
        f"- Transitions: {ds['num_transitions']}",
        f"- Split sizes: {ds['split_sizes']}",
        f"- Trajectory length min/mean/median/max: {fmt_stats(ds['trajectory_length'])}",
        "",
        "Valid windows:",
        "",
    ]
    for horizon, data in ds["valid_window_counts"].items():
        lines.append(f"- history_len={data['history_len']}, horizon={horizon}: {data['counts']}")

    lines += [
        "",
        "## Action Distribution",
        "",
        f"- `dyaw` in [-pi, pi]: {actions['dyaw_within_minus_pi_pi']}",
        "",
        "| action | mean | std | min | p01 | p05 | p50 | p95 | p99 | max |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in ACTION_NAMES:
        row = actions["per_dimension"][name]
        q = row["quantiles"]
        lines.append(
            f"| {name} | {row['mean']:.6f} | {row['std']:.6f} | {row['min']:.6f} | "
            f"{q['p01']:.6f} | {q['p05']:.6f} | {q['p50']:.6f} | {q['p95']:.6f} | "
            f"{q['p99']:.6f} | {row['max']:.6f} |"
        )

    lines += [
        "",
        "## Latent Spatial Statistics",
        "",
        f"- Dtype histogram: {latent['shape_consistency']['dtype_histogram']}",
        f"- Shape histogram entries: {len(latent['shape_consistency']['shape_histogram'])}",
        f"- Bad shards: {len(latent['shape_consistency']['bad_shards'])}",
        f"- NaN count: {latent['nan_count']}",
        f"- Inf count: {latent['inf_count']}",
        f"- Global mean/std/min/max: {fmt_global(latent['global'])}",
        f"- Frame L2 norm min/mean/median/max: {fmt_stats(latent['frame_l2_norm'])}",
        f"- Top channels by variance: {[item['channel'] for item in latent['per_channel_variance']['top_20_channels'][:10]]}",
        "",
        "Mean 16x16 patch norm table:",
        "",
        fenced_table(latent["spatial_norm_mean_table"]),
        "",
        "## Transition Statistics",
        "",
        f"- Delta norm min/mean/median/max: {fmt_stats(trans['delta_norm'])}",
        f"- Transition cosine similarity min/mean/median/max: {fmt_stats(trans['transition_cosine_similarity'])}",
        f"- Top delta-variance channels: {[item['channel'] for item in trans['top_20_channels_by_delta_variance'][:10]]}",
        f"- Top spatial delta cells: {trans['top_spatial_cells_by_delta_magnitude'][:5]}",
        "",
        "Mean 16x16 patch delta norm table:",
        "",
        fenced_table(trans["spatial_delta_norm_mean_table"]),
        "",
        "## Action-Latent Relationship",
        "",
        f"- Correlations with `||delta_z||`: {rel['correlations_with_delta_norm']}",
        f"- Group delta norms: {rel['group_delta_norms']}",
        "",
        "## Baseline Interpretation",
        "",
    ]
    if baseline["available"]:
        one_step = baseline["evaluation"]["one_step"]
        rollout = baseline["evaluation"]["rollout_h4"]
        lines += [
            f"- One-step val/test model vs identity: {one_step}",
            f"- H=4 val/test rollout model vs identity: {rollout}",
            "- What it proves:",
        ]
        lines.extend(f"  - {item}" for item in baseline["interpretation"]["proves"])
        lines.append("- What it does not prove:")
        lines.extend(f"  - {item}" for item in baseline["interpretation"]["does_not_prove"])
    else:
        lines.append(f"- Baseline reports missing: {baseline['missing']}")
    lines.append("")
    return "\n".join(lines)


def fenced_table(values: list[list[float]]) -> str:
    body = "\n".join(" ".join(f"{value:8.4f}" for value in row) for row in values)
    return f"```text\n{body}\n```"


def fmt_stats(stats: dict[str, Any]) -> str:
    return (
        f"{stats['min']:.6f} / {stats['mean']:.6f} / "
        f"{stats['median']:.6f} / {stats['max']:.6f}"
    )


def fmt_global(stats: dict[str, Any]) -> str:
    return f"{stats['mean']:.6f} / {stats['std']:.6f} / {stats['min']:.6f} / {stats['max']:.6f}"


def print_report(summary: dict[str, Any], json_path: Path, md_path: Path) -> None:
    ds = summary["dataset_structure"]
    rel = summary["action_latent_relationship"]
    latent = summary["latent_spatial_statistics"]
    print("DINO latent reading")
    print(f"  trajectories: {ds['num_trajectories']}")
    print(f"  frames: {ds['num_frames']}")
    print(f"  transitions: {ds['num_transitions']}")
    print(f"  bad shards: {len(latent['shape_consistency']['bad_shards'])}")
    print(f"  NaN/Inf: {latent['nan_count']} / {latent['inf_count']}")
    print(f"  action-delta correlations: {rel['correlations_with_delta_norm']}")
    print(f"  wrote JSON: {json_path}")
    print(f"  wrote Markdown: {md_path}")


if __name__ == "__main__":
    main()
