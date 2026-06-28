#!/usr/bin/env python3
"""Analyze whether RECON DINOv2 patch latents support a simple warp hypothesis."""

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


EPS = 1e-8


def main() -> None:
    args = parse_args()
    metadata = read_json(args.latent_root / "metadata.json")
    splits = read_json(args.latent_root / "splits.json")

    analyzer = WarpFitAnalyzer(args.latent_root, metadata, splits, args.max_transitions, args.max_shift)
    report = analyzer.run()
    args.json_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.json_path, report)
    args.md_path.write_text(render_markdown(report), encoding="utf-8")
    print_summary(report, args.json_path, args.md_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--latent-root", type=Path, default=Path("data/processed/recon_dinov2_vits14_224"))
    parser.add_argument("--max-transitions", type=int, default=4969)
    parser.add_argument("--max-shift", type=int, default=2)
    parser.add_argument("--json-path", type=Path, default=Path("reports/recon_dinov2/latent_warp_fit.json"))
    parser.add_argument("--md-path", type=Path, default=Path("reports/recon_dinov2/latent_warp_fit.md"))
    return parser.parse_args()


class WarpFitAnalyzer:
    def __init__(
        self,
        latent_root: Path,
        metadata: dict[str, Any],
        splits: dict[str, list[str]],
        max_transitions: int,
        max_shift: int,
    ) -> None:
        self.latent_root = latent_root
        self.metadata = metadata
        self.splits = splits
        self.max_transitions = max_transitions
        self.max_shift = max_shift
        self.shifts = [(dy, dx) for dy in range(-max_shift, max_shift + 1) for dx in range(-max_shift, max_shift + 1)]

    def run(self) -> dict[str, Any]:
        shape_counter: Counter[str] = Counter()
        dtype_counter: Counter[str] = Counter()
        nan_count = 0
        inf_count = 0
        total_frames = 0
        total_transitions = 0

        action_rows: list[np.ndarray] = []
        delta_norms: list[np.ndarray] = []
        transition_cosines: list[np.ndarray] = []
        best_shift_y: list[np.ndarray] = []
        best_shift_x: list[np.ndarray] = []
        best_shift_cosine: list[np.ndarray] = []
        zero_shift_cosine: list[np.ndarray] = []
        processed = 0

        for traj in self.metadata["trajectories"]:
            if processed >= self.max_transitions:
                break
            shard_path = self.latent_root / "shards" / traj["shard_file"]
            with np.load(shard_path, allow_pickle=False) as shard:
                z = shard["patch_latents"]
                actions = shard["actions_continuous"].astype(np.float32, copy=False)
                take = min(len(actions), self.max_transitions - processed)
                if take <= 0:
                    continue

                shape_counter[str(tuple(int(v) for v in z.shape))] += 1
                dtype_counter[str(z.dtype)] += 1
                z32 = z.astype(np.float32)
                nan_count += int(np.isnan(z32).sum())
                inf_count += int(np.isinf(z32).sum())
                total_frames += int(len(z))
                total_transitions += int(len(actions))

                z0 = z32[:take]
                z1 = z32[1 : take + 1]
                action_rows.append(actions[:take])
                delta = z1 - z0
                delta_norms.append(np.sqrt(np.square(delta, dtype=np.float64).sum(axis=(1, 2, 3))))
                transition_cosines.append(frame_cosine(z0, z1))

                shift_result = best_integer_shifts(z0, z1, self.shifts)
                best_shift_y.append(shift_result["best_dy"])
                best_shift_x.append(shift_result["best_dx"])
                best_shift_cosine.append(shift_result["best_cosine"])
                zero_shift_cosine.append(shift_result["zero_cosine"])
                processed += take

        actions_all = np.concatenate(action_rows, axis=0) if action_rows else np.zeros((0, 3), dtype=np.float32)
        delta_all = np.concatenate(delta_norms, axis=0) if delta_norms else np.asarray([], dtype=np.float64)
        cos_all = np.concatenate(transition_cosines, axis=0) if transition_cosines else np.asarray([], dtype=np.float64)
        best_y = np.concatenate(best_shift_y, axis=0) if best_shift_y else np.asarray([], dtype=np.int64)
        best_x = np.concatenate(best_shift_x, axis=0) if best_shift_x else np.asarray([], dtype=np.int64)
        best_cos = np.concatenate(best_shift_cosine, axis=0) if best_shift_cosine else np.asarray([], dtype=np.float64)
        zero_cos = np.concatenate(zero_shift_cosine, axis=0) if zero_shift_cosine else np.asarray([], dtype=np.float64)
        improvement = best_cos - zero_cos
        shift_mag = np.sqrt(best_x.astype(np.float64) ** 2 + best_y.astype(np.float64) ** 2)

        thresholds = subset_thresholds(actions_all)
        groups = make_groups(actions_all, thresholds)
        return {
            "latent_root": str(self.latent_root),
            "dataset_tensor_sanity": {
                "shard_count": int(len(list((self.latent_root / "shards").glob("*.npz")))),
                "metadata_trajectories": int(len(self.metadata["trajectories"])),
                "metadata_frames": int(self.metadata["num_frames"]),
                "metadata_transitions": int(sum(int(t["num_transitions"]) for t in self.metadata["trajectories"])),
                "processed_transitions": int(len(actions_all)),
                "frame_count_seen": int(total_frames),
                "transition_count_seen": int(total_transitions),
                "shape_histogram": dict(shape_counter),
                "dtype_histogram": dict(dtype_counter),
                "nan_count": int(nan_count),
                "inf_count": int(inf_count),
                "storage_layout": "NHWC patch_latents in .npz shards",
                "training_conversion": "datasets/scripts convert NHWC to NCHW [B,384,16,16] before models",
            },
            "transition_delta_context": {
                "delta_norm": with_quantiles(delta_all),
                "cosine_similarity": with_quantiles(cos_all),
                "groups": {
                    name: {
                        "count": int(mask.sum()),
                        "delta_norm": with_quantiles(delta_all[mask]),
                        "cosine_similarity": with_quantiles(cos_all[mask]),
                    }
                    for name, mask in groups.items()
                },
            },
            "patch_shift_matching": {
                "max_shift": int(self.max_shift),
                "metric": "mean spatial patch-token cosine after per-token L2 normalization",
                "best_shift_x_distribution": distribution(best_x),
                "best_shift_y_distribution": distribution(best_y),
                "nonzero_best_shift_fraction": float(np.mean((best_x != 0) | (best_y != 0))) if len(best_x) else None,
                "best_shift_magnitude": with_quantiles(shift_mag),
                "best_shift_cosine": with_quantiles(best_cos),
                "zero_shift_cosine": with_quantiles(zero_cos),
                "best_minus_zero_cosine": with_quantiles(improvement),
                "corr_best_shift_x_dx_local": corr(best_x.astype(np.float64), actions_all[:, 0]) if len(actions_all) else None,
                "corr_best_shift_y_dx_local": corr(best_y.astype(np.float64), actions_all[:, 0]) if len(actions_all) else None,
                "corr_best_shift_x_dyaw": corr(best_x.astype(np.float64), actions_all[:, 2]) if len(actions_all) else None,
                "corr_best_shift_y_dyaw": corr(best_y.astype(np.float64), actions_all[:, 2]) if len(actions_all) else None,
                "corr_shift_magnitude_abs_dyaw": corr(shift_mag, np.abs(actions_all[:, 2])) if len(actions_all) else None,
                "corr_shift_magnitude_dx_local": corr(shift_mag, actions_all[:, 0]) if len(actions_all) else None,
                "groups": {
                    name: {
                        "count": int(mask.sum()),
                        "nonzero_best_shift_fraction": float(np.mean((best_x[mask] != 0) | (best_y[mask] != 0))) if mask.any() else None,
                        "best_shift_magnitude": with_quantiles(shift_mag[mask]),
                        "best_minus_zero_cosine": with_quantiles(improvement[mask]),
                        "best_shift_x_distribution": distribution(best_x[mask]),
                        "best_shift_y_distribution": distribution(best_y[mask]),
                    }
                    for name, mask in groups.items()
                },
            },
            "action_spatial_relation": {
                "thresholds": thresholds,
                "turning_heavy_larger_shift_than_straight_low_turn": compare_group_means(
                    shift_mag, groups["turning_heavy"], groups["straight_low_turn"]
                ),
                "strongest_turn_larger_shift_than_straight_low_turn": compare_group_means(
                    shift_mag, groups["strongest_turn"], groups["straight_low_turn"]
                ),
                "forward_fast_larger_shift_than_forward_slow": compare_group_means(
                    shift_mag, groups["forward_fast"], groups["forward_slow"]
                ),
                "forward_fast_larger_delta_than_forward_slow": compare_group_means(
                    delta_all, groups["forward_fast"], groups["forward_slow"]
                ),
            },
            "interpretation": interpret(improvement, shift_mag, groups),
        }


def best_integer_shifts(z0: np.ndarray, z1: np.ndarray, shifts: list[tuple[int, int]]) -> dict[str, np.ndarray]:
    z0n = normalize_patch_tokens(z0)
    z1n = normalize_patch_tokens(z1)
    scores = []
    zero_index = 0
    for index, (dy, dx) in enumerate(shifts):
        shifted = integer_shift_nhwc(z0n, dy=dy, dx=dx)
        score = np.mean(np.sum(shifted * z1n, axis=3), axis=(1, 2))
        scores.append(score)
        if dy == 0 and dx == 0:
            zero_index = index
    score_arr = np.stack(scores, axis=1)
    best = np.argmax(score_arr, axis=1)
    best_dy = np.asarray([shifts[int(i)][0] for i in best], dtype=np.int64)
    best_dx = np.asarray([shifts[int(i)][1] for i in best], dtype=np.int64)
    return {
        "best_dy": best_dy,
        "best_dx": best_dx,
        "best_cosine": score_arr[np.arange(len(best)), best],
        "zero_cosine": score_arr[:, zero_index],
    }


def normalize_patch_tokens(z: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(z, axis=3, keepdims=True)
    return z / np.maximum(norm, EPS)


def integer_shift_nhwc(z: np.ndarray, dy: int, dx: int) -> np.ndarray:
    _, height, width, _ = z.shape
    pad = max(abs(dy), abs(dx), 1)
    padded = np.pad(z, ((0, 0), (pad, pad), (pad, pad), (0, 0)), mode="edge")
    start_y = pad - dy
    start_x = pad - dx
    return padded[:, start_y : start_y + height, start_x : start_x + width, :]


def frame_cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    flat_a = a.reshape(len(a), -1)
    flat_b = b.reshape(len(b), -1)
    dot = np.sum(flat_a * flat_b, axis=1, dtype=np.float64)
    norm = np.linalg.norm(flat_a, axis=1) * np.linalg.norm(flat_b, axis=1)
    return dot / np.maximum(norm, EPS)


def subset_thresholds(actions: np.ndarray) -> dict[str, float]:
    abs_dyaw = np.abs(actions[:, 2])
    dx = actions[:, 0]
    return {
        "abs_dyaw_median": float(np.median(abs_dyaw)),
        "abs_dyaw_p75": float(np.quantile(abs_dyaw, 0.75)),
        "abs_dyaw_p90": float(np.quantile(abs_dyaw, 0.90)),
        "dx_p25": float(np.quantile(dx, 0.25)),
        "dx_p75": float(np.quantile(dx, 0.75)),
    }


def make_groups(actions: np.ndarray, thresholds: dict[str, float]) -> dict[str, np.ndarray]:
    abs_dyaw = np.abs(actions[:, 2])
    dx = actions[:, 0]
    return {
        "straight_low_turn": abs_dyaw <= thresholds["abs_dyaw_median"],
        "turning_heavy": abs_dyaw >= thresholds["abs_dyaw_p75"],
        "strongest_turn": abs_dyaw >= thresholds["abs_dyaw_p90"],
        "forward_slow": dx <= thresholds["dx_p25"],
        "forward_fast": dx >= thresholds["dx_p75"],
    }


def with_quantiles(values: np.ndarray) -> dict[str, float | int | None]:
    values = np.asarray(values, dtype=np.float64)
    if len(values) == 0:
        return {"count": 0, "mean": None, "std": None, "min": None, "p50": None, "p90": None, "p95": None, "p99": None, "max": None}
    quant = np.quantile(values, [0.5, 0.9, 0.95, 0.99])
    return {
        "count": int(len(values)),
        "mean": float(values.mean()),
        "std": float(values.std()),
        "min": float(values.min()),
        "p50": float(quant[0]),
        "p90": float(quant[1]),
        "p95": float(quant[2]),
        "p99": float(quant[3]),
        "max": float(values.max()),
    }


def distribution(values: np.ndarray) -> dict[str, int]:
    counter = Counter(int(v) for v in values.tolist())
    return {str(k): int(counter[k]) for k in sorted(counter)}


def corr(a: np.ndarray, b: np.ndarray) -> float | None:
    if len(a) < 2 or float(np.std(a)) <= EPS or float(np.std(b)) <= EPS:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def compare_group_means(values: np.ndarray, mask_a: np.ndarray, mask_b: np.ndarray) -> dict[str, float | int | None]:
    if not mask_a.any() or not mask_b.any():
        return {"a_count": int(mask_a.sum()), "b_count": int(mask_b.sum()), "a_mean": None, "b_mean": None, "difference": None}
    a_mean = float(values[mask_a].mean())
    b_mean = float(values[mask_b].mean())
    return {
        "a_count": int(mask_a.sum()),
        "b_count": int(mask_b.sum()),
        "a_mean": a_mean,
        "b_mean": b_mean,
        "difference": a_mean - b_mean,
    }


def interpret(improvement: np.ndarray, shift_mag: np.ndarray, groups: dict[str, np.ndarray]) -> dict[str, Any]:
    mean_improvement = float(improvement.mean()) if len(improvement) else 0.0
    turning_shift = float(shift_mag[groups["turning_heavy"]].mean()) if groups["turning_heavy"].any() else None
    straight_shift = float(shift_mag[groups["straight_low_turn"]].mean()) if groups["straight_low_turn"].any() else None
    plausible = bool(mean_improvement > 1e-4 and turning_shift is not None and straight_shift is not None and turning_shift >= straight_shift)
    return {
        "simple_spatial_warp_hypothesis_plausible": plausible,
        "summary": (
            "Integer shifts improve mean patch-token cosine over zero shift and turning-heavy transitions "
            "show at least as much shift magnitude as straight-low-turn transitions."
            if plausible
            else "The integer-shift diagnostic gives weak or mixed support for a simple spatial-warp hypothesis."
        ),
        "caveats": [
            "DINO patch latents are not pixels, depth, or occupancy maps.",
            "Integer shifts and affine warps are diagnostic inductive biases, not exact camera geometry.",
            "The sign of a learned affine theta should be learned from data because PyTorch affine_grid maps output coordinates to input coordinates.",
        ],
    }


def render_markdown(report: dict[str, Any]) -> str:
    sanity = report["dataset_tensor_sanity"]
    shift = report["patch_shift_matching"]
    relation = report["action_spatial_relation"]
    lines = [
        "# Latent Warp-Fit Analysis",
        "",
        f"Latent root: `{report['latent_root']}`",
        "",
        "## Dataset Sanity",
        "",
        f"- Shards: {sanity['shard_count']}",
        f"- Metadata frames/transitions: {sanity['metadata_frames']} / {sanity['metadata_transitions']}",
        f"- Processed transitions: {sanity['processed_transitions']}",
        f"- NaN/Inf: {sanity['nan_count']} / {sanity['inf_count']}",
        f"- Storage: {sanity['storage_layout']}",
        f"- Training conversion: {sanity['training_conversion']}",
        "",
        "## Shift Matching",
        "",
        f"- Max integer shift: {shift['max_shift']}",
        f"- Nonzero best-shift fraction: {shift['nonzero_best_shift_fraction']:.4f}",
        f"- Mean best-minus-zero cosine: {shift['best_minus_zero_cosine']['mean']:.6f}",
        f"- Mean shift magnitude: {shift['best_shift_magnitude']['mean']:.6f}",
        f"- Corr shift magnitude vs abs(dyaw): {shift['corr_shift_magnitude_abs_dyaw']}",
        f"- Corr shift magnitude vs dx_local: {shift['corr_shift_magnitude_dx_local']}",
        "",
        "## Groups",
        "",
        "| group | count | mean shift mag | mean best-zero cosine | nonzero fraction |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, payload in shift["groups"].items():
        lines.append(
            f"| {name} | {payload['count']} | {payload['best_shift_magnitude']['mean']:.6f} | "
            f"{payload['best_minus_zero_cosine']['mean']:.6f} | {payload['nonzero_best_shift_fraction']:.4f} |"
        )
    lines += [
        "",
        "## Action-Spatial Relation",
        "",
        f"- Turning-heavy minus straight-low-turn shift magnitude: {relation['turning_heavy_larger_shift_than_straight_low_turn']['difference']}",
        f"- Strongest-turn minus straight-low-turn shift magnitude: {relation['strongest_turn_larger_shift_than_straight_low_turn']['difference']}",
        f"- Forward-fast minus forward-slow shift magnitude: {relation['forward_fast_larger_shift_than_forward_slow']['difference']}",
        f"- Forward-fast minus forward-slow delta norm: {relation['forward_fast_larger_delta_than_forward_slow']['difference']}",
        "",
        "## Interpretation",
        "",
        f"- Plausible: {report['interpretation']['simple_spatial_warp_hypothesis_plausible']}",
        f"- {report['interpretation']['summary']}",
        "",
    ]
    return "\n".join(lines)


def print_summary(report: dict[str, Any], json_path: Path, md_path: Path) -> None:
    shift = report["patch_shift_matching"]
    print("latent warp-fit analysis")
    print(f"  processed transitions: {report['dataset_tensor_sanity']['processed_transitions']}")
    print(f"  nonzero best-shift fraction: {shift['nonzero_best_shift_fraction']:.4f}")
    print(f"  mean best-zero cosine: {shift['best_minus_zero_cosine']['mean']:.6f}")
    print(f"  plausible: {report['interpretation']['simple_spatial_warp_hypothesis_plausible']}")
    print(f"  wrote JSON: {json_path}")
    print(f"  wrote Markdown: {md_path}")


if __name__ == "__main__":
    main()
