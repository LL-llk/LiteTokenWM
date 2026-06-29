#!/usr/bin/env python3
"""Audit whether H8 reversed-action endpoint neutrality follows action geometry."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from recon_latents import CONTINUOUS_ACTION_NAMES, select_action_dims  # noqa: E402
from recon_latents.io import write_json  # noqa: E402
from eval_awr_wm_h8_action_diagnostics import (  # noqa: E402
    CHECKPOINTS,
    choose_device,
    load_checkpoint,
    transform_raw_actions,
    window_metrics,
)
from run_latent_action_ablations import CachedLatentWindowDataset  # noqa: E402


GEOMETRY_ACTION_MODES = [
    "reversed_action_sequence",
    "shuffled_actions_within_batch",
    "repeat_first_action",
    "zero_actions",
    "gaussian_noisy_actions_0_5x",
    "gaussian_noisy_actions_1_0x",
]

GEOMETRY_GAP_KEYS = [
    "endpoint_translation_gap",
    "endpoint_yaw_gap",
    "endpoint_se2_gap",
    "path_translation_gap",
    "path_yaw_gap",
    "path_se2_gap",
]

GEOMETRY_STRESS_SUBSETS = [
    "top_20_reverse_endpoint_se2_gap",
    "top_20_reverse_path_se2_gap",
    "top_20_reverse_endpoint_yaw_gap",
    "top_20_reverse_path_yaw_gap",
    "top_20_reverse_endpoint_translation_gap",
    "top_20_reverse_path_translation_gap",
]

GEOMETRY_SUBSETS = ["all", *GEOMETRY_STRESS_SUBSETS]

LATENT_GAP_KEYS = [
    "h8_latent_reverse_gap",
    "path_latent_reverse_gap",
    "path_delta_cosine_reverse_gap",
]


def main() -> None:
    args = parse_args()
    if args.horizon != 8:
        raise ValueError(f"this diagnostic is H8-only; got --horizon {args.horizon}")

    device = choose_device(args.device)
    dataset = CachedLatentWindowDataset(args.latent_root, args.split, args.history_len, args.horizon)
    reference_record = load_checkpoint(Path(CHECKPOINTS["current_best"]), device)
    geometry = collect_geometry(dataset, reference_record["normalizer"], args)

    records = {name: reference_record if name == "current_best" else load_checkpoint(Path(path), device) for name, path in CHECKPOINTS.items()}
    checkpoint_reports = {
        name: evaluate_checkpoint_reverse(
            record=record,
            dataset=dataset,
            geometry_arrays=geometry["arrays"],
            geometry_masks=geometry["masks"],
            args=args,
            device=device,
        )
        for name, record in records.items()
    }

    previous_report = read_previous_report(args.previous_path_report)
    report = {
        "latent_root": str(args.latent_root),
        "split": args.split,
        "horizon": args.horizon,
        "device": device,
        "batch_size": args.batch_size,
        "geometry_action_modes": GEOMETRY_ACTION_MODES,
        "action_dim_names": list(CONTINUOUS_ACTION_NAMES),
        "integration": {
            "pose_0": {"x": 0.0, "y": 0.0, "yaw": 0.0},
            "convention": "Apply [dx_local, dy_local] rotated by current yaw, then update yaw += dyaw.",
            "yaw_gap": "absolute wrapped angle difference in radians",
            "se2_gap": f"sqrt(translation_gap^2 + ({args.yaw_weight} * yaw_gap)^2)",
            "noise_std_source": "current_best checkpoint action normalizer std",
        },
        "thresholds": {
            "geometry_top_fraction": args.geometry_top_fraction,
            "latent_endpoint_neutral_threshold": args.latent_endpoint_neutral_threshold,
            "large_path_se2_threshold": args.large_path_se2_threshold,
            "large_endpoint_se2_threshold": args.large_endpoint_se2_threshold,
            "path_over_endpoint_explains_ratio": args.path_over_endpoint_explains_ratio,
        },
        "previous_path_temporal_order_report": previous_report,
        "geometry_checks": geometry["checks"],
        "geometry_degenerate_gaps": geometry["degenerate_gaps"],
        "geometry_thresholds": geometry["thresholds"],
        "geometry_subset_counts": geometry["subset_counts"],
        "geometry_mode_summaries": geometry["summaries"],
        "checkpoints": checkpoint_reports,
    }
    report["comparison"] = compare_geometry_and_model(report)

    serializable = strip_internal_arrays(report)
    args.json_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.json_path, serializable)
    args.md_path.write_text(render_markdown(serializable), encoding="utf-8")
    print_summary(serializable, args.json_path, args.md_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--latent-root", type=Path, default=Path("data/processed/recon_dinov2_vits14_224"))
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--history-len", type=int, default=1)
    parser.add_argument("--horizon", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--yaw-weight", type=float, default=1.0)
    parser.add_argument("--geometry-top-fraction", type=float, default=0.20)
    parser.add_argument("--latent-endpoint-neutral-threshold", type=float, default=0.005)
    parser.add_argument("--large-path-se2-threshold", type=float, default=0.05)
    parser.add_argument("--large-endpoint-se2-threshold", type=float, default=0.05)
    parser.add_argument("--path-over-endpoint-explains-ratio", type=float, default=2.0)
    parser.add_argument(
        "--previous-path-report",
        type=Path,
        default=Path("reports/recon_dinov2/awr_wm_h8_path_temporal_order_audit.json"),
    )
    parser.add_argument("--json-path", type=Path, default=Path("reports/recon_dinov2/awr_wm_h8_action_geometry_audit.json"))
    parser.add_argument("--md-path", type=Path, default=Path("reports/recon_dinov2/awr_wm_h8_action_geometry_audit.md"))
    return parser.parse_args()


def collect_geometry(
    dataset: CachedLatentWindowDataset,
    normalizer: Any,
    args: argparse.Namespace,
) -> dict[str, Any]:
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    rng = np.random.default_rng(args.seed)
    per_mode_rows: dict[str, list[dict[str, np.ndarray]]] = {mode: [] for mode in GEOMETRY_ACTION_MODES}
    raw_shapes: list[list[int]] = []
    finite_flags: list[bool] = []

    for batch in loader:
        raw_actions = batch["actions"].float()
        raw_shapes.append(list(raw_actions.shape))
        finite_flags.append(bool(torch.isfinite(raw_actions).all()))
        true_poses = integrate_se2(raw_actions)
        for mode in GEOMETRY_ACTION_MODES:
            mode_actions = transform_raw_actions(raw_actions, mode, normalizer, rng)
            mode_poses = integrate_se2(mode_actions)
            per_mode_rows[mode].append(geometry_metrics(true_poses, mode_poses, args.yaw_weight))

    arrays = {mode: concatenate_metric_rows(rows) for mode, rows in per_mode_rows.items()}
    reverse = arrays["reversed_action_sequence"]
    thresholds = reverse_geometry_thresholds(reverse, args.geometry_top_fraction)
    masks = make_geometry_masks(reverse, thresholds)
    degenerate_gaps = {
        key: bool(np.asarray(reverse[key], dtype=np.float64).std() <= 1e-12)
        for key in GEOMETRY_GAP_KEYS
    }
    summaries = {
        mode: {
            subset: summarize_geometry_subset(mode_arrays, mask)
            for subset, mask in masks.items()
        }
        for mode, mode_arrays in arrays.items()
    }
    subset_counts = {subset: int(mask.sum()) for subset, mask in masks.items()}
    raw_ndim_ok = all(len(shape) == 3 for shape in raw_shapes)
    raw_horizon_ok = all(shape[1] == args.horizon for shape in raw_shapes if len(shape) == 3)
    raw_action_dim_ok = all(shape[2] == len(CONTINUOUS_ACTION_NAMES) for shape in raw_shapes if len(shape) == 3)
    checks = {
        "num_windows": int(len(dataset)),
        "raw_action_shapes_seen": raw_shapes[:5],
        "raw_action_ndim_is_3": raw_ndim_ok,
        "horizon_dim_index": 1,
        "action_dim_index": 2,
        "horizon_dim_matches_h8": raw_horizon_ok,
        "action_dim_matches_dx_dy_dyaw": raw_action_dim_ok,
        "action_dim_names": list(CONTINUOUS_ACTION_NAMES),
        "all_raw_actions_finite": all(finite_flags),
        "all_geometry_metrics_finite": all(
            bool(np.isfinite(values).all())
            for mode_arrays in arrays.values()
            for values in mode_arrays.values()
        ),
        "script_or_geometry_issue_found": False,
    }
    checks["script_or_geometry_issue_found"] = not all(
        [
            checks["raw_action_ndim_is_3"],
            checks["horizon_dim_matches_h8"],
            checks["action_dim_matches_dx_dy_dyaw"],
            checks["all_raw_actions_finite"],
            checks["all_geometry_metrics_finite"],
        ]
    )
    return {
        "arrays": arrays,
        "masks": masks,
        "thresholds": thresholds,
        "degenerate_gaps": degenerate_gaps,
        "subset_counts": subset_counts,
        "summaries": summaries,
        "checks": checks,
    }


def integrate_se2(actions: torch.Tensor) -> torch.Tensor:
    if actions.ndim != 3 or actions.shape[2] != 3:
        raise ValueError(f"expected actions with shape [batch, horizon, 3], got {tuple(actions.shape)}")
    batch, horizon, _ = actions.shape
    poses = torch.empty((batch, horizon, 3), dtype=actions.dtype, device=actions.device)
    x = torch.zeros(batch, dtype=actions.dtype, device=actions.device)
    y = torch.zeros(batch, dtype=actions.dtype, device=actions.device)
    yaw = torch.zeros(batch, dtype=actions.dtype, device=actions.device)
    for step in range(horizon):
        dx_local = actions[:, step, 0]
        dy_local = actions[:, step, 1]
        dyaw = actions[:, step, 2]
        cos_yaw = torch.cos(yaw)
        sin_yaw = torch.sin(yaw)
        x = x + dx_local * cos_yaw - dy_local * sin_yaw
        y = y + dx_local * sin_yaw + dy_local * cos_yaw
        yaw = yaw + dyaw
        poses[:, step, 0] = x
        poses[:, step, 1] = y
        poses[:, step, 2] = yaw
    return poses


def geometry_metrics(true_poses: torch.Tensor, mode_poses: torch.Tensor, yaw_weight: float) -> dict[str, np.ndarray]:
    xy_gap = torch.linalg.vector_norm(mode_poses[:, :, :2] - true_poses[:, :, :2], dim=2)
    yaw_gap = torch.abs(wrap_angle(mode_poses[:, :, 2] - true_poses[:, :, 2]))
    se2_gap = torch.sqrt(xy_gap.square() + (yaw_weight * yaw_gap).square())
    return {
        "step_translation_gap": xy_gap.numpy(),
        "step_yaw_gap": yaw_gap.numpy(),
        "step_se2_gap": se2_gap.numpy(),
        "endpoint_translation_gap": xy_gap[:, -1].numpy(),
        "endpoint_yaw_gap": yaw_gap[:, -1].numpy(),
        "endpoint_se2_gap": se2_gap[:, -1].numpy(),
        "path_translation_gap": xy_gap.mean(dim=1).numpy(),
        "path_yaw_gap": yaw_gap.mean(dim=1).numpy(),
        "path_se2_gap": se2_gap.mean(dim=1).numpy(),
    }


def wrap_angle(angle: torch.Tensor) -> torch.Tensor:
    return torch.atan2(torch.sin(angle), torch.cos(angle))


def concatenate_metric_rows(rows: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    return {key: np.concatenate([row[key] for row in rows], axis=0) for key in rows[0]}


def reverse_geometry_thresholds(reverse: dict[str, np.ndarray], top_fraction: float) -> dict[str, float]:
    quantile = 1.0 - top_fraction
    return {
        "top_20_reverse_endpoint_se2_gap_threshold": float(np.quantile(reverse["endpoint_se2_gap"], quantile)),
        "top_20_reverse_path_se2_gap_threshold": float(np.quantile(reverse["path_se2_gap"], quantile)),
        "top_20_reverse_endpoint_yaw_gap_threshold": float(np.quantile(reverse["endpoint_yaw_gap"], quantile)),
        "top_20_reverse_path_yaw_gap_threshold": float(np.quantile(reverse["path_yaw_gap"], quantile)),
        "top_20_reverse_endpoint_translation_gap_threshold": float(np.quantile(reverse["endpoint_translation_gap"], quantile)),
        "top_20_reverse_path_translation_gap_threshold": float(np.quantile(reverse["path_translation_gap"], quantile)),
    }


def make_geometry_masks(reverse: dict[str, np.ndarray], thresholds: dict[str, float]) -> dict[str, np.ndarray]:
    return {
        "all": np.ones(len(reverse["endpoint_se2_gap"]), dtype=bool),
        "top_20_reverse_endpoint_se2_gap": reverse["endpoint_se2_gap"] >= thresholds["top_20_reverse_endpoint_se2_gap_threshold"],
        "top_20_reverse_path_se2_gap": reverse["path_se2_gap"] >= thresholds["top_20_reverse_path_se2_gap_threshold"],
        "top_20_reverse_endpoint_yaw_gap": reverse["endpoint_yaw_gap"] >= thresholds["top_20_reverse_endpoint_yaw_gap_threshold"],
        "top_20_reverse_path_yaw_gap": reverse["path_yaw_gap"] >= thresholds["top_20_reverse_path_yaw_gap_threshold"],
        "top_20_reverse_endpoint_translation_gap": (
            reverse["endpoint_translation_gap"] >= thresholds["top_20_reverse_endpoint_translation_gap_threshold"]
        ),
        "top_20_reverse_path_translation_gap": reverse["path_translation_gap"] >= thresholds["top_20_reverse_path_translation_gap_threshold"],
    }


def summarize_geometry_subset(arrays: dict[str, np.ndarray], mask: np.ndarray) -> dict[str, Any]:
    if not bool(mask.any()):
        return {"count": 0}
    out: dict[str, Any] = {"count": int(mask.sum())}
    for key in GEOMETRY_GAP_KEYS:
        out[key] = stats(arrays[key][mask])
    out["step_translation_gap_mean"] = list_mean(arrays["step_translation_gap"][mask])
    out["step_yaw_gap_mean"] = list_mean(arrays["step_yaw_gap"][mask])
    out["step_se2_gap_mean"] = list_mean(arrays["step_se2_gap"][mask])
    return out


@torch.inference_mode()
def evaluate_checkpoint_reverse(
    record: dict[str, Any],
    dataset: CachedLatentWindowDataset,
    geometry_arrays: dict[str, dict[str, np.ndarray]],
    geometry_masks: dict[str, np.ndarray],
    args: argparse.Namespace,
    device: str,
) -> dict[str, Any]:
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    rng = np.random.default_rng(args.seed)
    rows: list[dict[str, np.ndarray]] = []
    for batch in loader:
        z_t = batch["z_t"].to(device=device, dtype=torch.float32)
        target = batch["z_future"].to(device=device, dtype=torch.float32)
        raw_actions = batch["actions"].to(device=device, dtype=torch.float32)
        true_actions = record["normalizer"].transform(select_action_dims(raw_actions, record["spec"].action_preset))
        reversed_raw = transform_raw_actions(raw_actions, "reversed_action_sequence", record["normalizer"], rng)
        reversed_actions = record["normalizer"].transform(select_action_dims(reversed_raw, record["spec"].action_preset))
        true_pred = record["model"].rollout(z_t, true_actions)
        reversed_pred = record["model"].rollout(z_t, reversed_actions)
        true_metrics = window_metrics(true_pred, target, z_t)
        reversed_metrics = window_metrics(reversed_pred, target, z_t)
        rows.append(
            {
                "h8_latent_reverse_gap": (
                    reversed_metrics["stepwise_nmse"][:, -1] - true_metrics["stepwise_nmse"][:, -1]
                )
                .detach()
                .cpu()
                .numpy(),
                "path_latent_reverse_gap": (
                    reversed_metrics["stepwise_nmse"].mean(dim=1) - true_metrics["stepwise_nmse"].mean(dim=1)
                )
                .detach()
                .cpu()
                .numpy(),
                "path_delta_cosine_reverse_gap": (
                    reversed_metrics["delta_stepwise_cosine_distance"].mean(dim=1)
                    - true_metrics["delta_stepwise_cosine_distance"].mean(dim=1)
                )
                .detach()
                .cpu()
                .numpy(),
            }
        )

    arrays = concatenate_metric_rows(rows)
    subset_summaries = {
        subset: summarize_latent_subset(arrays, mask)
        for subset, mask in geometry_masks.items()
    }
    correlations = geometry_latent_correlations(geometry_arrays["reversed_action_sequence"], arrays)
    return {
        "checkpoint_path": record["checkpoint_path"],
        "parameter_count": int(record["parameter_count"]),
        "geometry_subset_reverse_gap_summaries": subset_summaries,
        "geometry_latent_gap_correlations": correlations,
        "_arrays": arrays,
    }


def summarize_latent_subset(arrays: dict[str, np.ndarray], mask: np.ndarray) -> dict[str, Any]:
    if not bool(mask.any()):
        return {"count": 0}
    return {
        "count": int(mask.sum()),
        "h8_latent_reverse_gap": stats(arrays["h8_latent_reverse_gap"][mask]),
        "path_latent_reverse_gap": stats(arrays["path_latent_reverse_gap"][mask]),
        "path_delta_cosine_reverse_gap": stats(arrays["path_delta_cosine_reverse_gap"][mask]),
    }


def geometry_latent_correlations(
    geometry_arrays: dict[str, np.ndarray],
    latent_arrays: dict[str, np.ndarray],
) -> dict[str, dict[str, float | None]]:
    out: dict[str, dict[str, float | None]] = {}
    for geometry_key in GEOMETRY_GAP_KEYS:
        out[geometry_key] = {
            latent_key: pearson_corr(geometry_arrays[geometry_key], latent_arrays[latent_key])
            for latent_key in LATENT_GAP_KEYS
        }
    return out


def compare_geometry_and_model(report: dict[str, Any]) -> dict[str, Any]:
    reverse_all = report["geometry_mode_summaries"]["reversed_action_sequence"]["all"]
    endpoint_se2 = reverse_all["endpoint_se2_gap"]["mean"]
    path_se2 = reverse_all["path_se2_gap"]["mean"]
    path_over_endpoint = path_se2 / max(endpoint_se2, 1e-8)
    e1 = report["checkpoints"]["E1_mixed_h4_h8"]["geometry_subset_reverse_gap_summaries"]
    e1_all = e1["all"]
    e1_endpoint_gap = e1_all["h8_latent_reverse_gap"]["mean"]
    e1_path_gap = e1_all["path_latent_reverse_gap"]["mean"]
    endpoint_latent_neutral = abs(e1_endpoint_gap) <= report["thresholds"]["latent_endpoint_neutral_threshold"]
    endpoint_geometry_small = path_over_endpoint >= report["thresholds"]["path_over_endpoint_explains_ratio"]
    path_geometry_large = path_se2 >= report["thresholds"]["large_path_se2_threshold"]
    endpoint_geometry_large = endpoint_se2 >= report["thresholds"]["large_endpoint_se2_threshold"]
    stress_endpoint_weak = {
        subset: (
            report["geometry_mode_summaries"]["reversed_action_sequence"][subset]["endpoint_se2_gap"]["mean"]
            >= report["thresholds"]["large_endpoint_se2_threshold"]
            and abs(e1[subset]["h8_latent_reverse_gap"]["mean"]) <= report["thresholds"]["latent_endpoint_neutral_threshold"]
        )
        for subset in GEOMETRY_STRESS_SUBSETS
    }
    script_issue = bool(report["geometry_checks"]["script_or_geometry_issue_found"])

    if script_issue:
        decision = "SCRIPT_OR_GEOMETRY_ISSUE"
        explanation = "The raw action shape, finite-value, or SE(2) metric checks failed."
    elif endpoint_latent_neutral and endpoint_geometry_small and path_geometry_large:
        decision = "GEOMETRY_EXPLAINS_ENDPOINT_NEUTRAL"
        explanation = "Reversed actions have a much smaller H8 endpoint pose gap than path pose gap, matching endpoint-neutral latent behavior."
    elif endpoint_latent_neutral and endpoint_geometry_large:
        if any(stress_endpoint_weak.values()) and not all(stress_endpoint_weak.values()):
            decision = "MIXED_GEOMETRY_MODEL_EFFECT"
            explanation = "Some high-geometry-gap subsets show neutral latent H8 gaps, but the effect is not uniform."
        else:
            decision = "MODEL_ENDPOINT_ORDER_WEAK"
            explanation = "Reversed actions have a large H8 endpoint pose gap, but the E1 latent H8 reverse gap remains near zero."
    else:
        decision = "MIXED_GEOMETRY_MODEL_EFFECT"
        explanation = "Geometry and latent counterfactual gaps do not support a single endpoint-only explanation."

    return {
        "decision": decision,
        "explanation": explanation,
        "script_or_geometry_issue_found": script_issue,
        "reverse_endpoint_se2_gap_mean": endpoint_se2,
        "reverse_path_se2_gap_mean": path_se2,
        "reverse_path_over_endpoint_se2_ratio": path_over_endpoint,
        "e1_h8_latent_reverse_gap_mean": e1_endpoint_gap,
        "e1_path_latent_reverse_gap_mean": e1_path_gap,
        "endpoint_latent_neutral": endpoint_latent_neutral,
        "endpoint_geometry_small_relative_to_path": endpoint_geometry_small,
        "path_geometry_large": path_geometry_large,
        "endpoint_geometry_large": endpoint_geometry_large,
        "stress_endpoint_weak": stress_endpoint_weak,
    }


def read_previous_report(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    comparison = payload.get("comparison", {})
    return {
        "path": str(path),
        "decision": comparison.get("decision"),
        "e1_reverse_gap_overall": comparison.get("e1_reverse_gap_overall"),
        "e1_reverse_path_gap_overall": comparison.get("e1_reverse_path_gap_overall"),
        "script_bug_found": comparison.get("script_bug_found"),
    }


def strip_internal_arrays(report: dict[str, Any]) -> dict[str, Any]:
    out = dict(report)
    out["checkpoints"] = {
        name: {key: value for key, value in checkpoint.items() if key != "_arrays"}
        for name, checkpoint in report["checkpoints"].items()
    }
    return out


def stats(values: np.ndarray) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std()),
        "min": float(arr.min()),
        "p50": float(np.quantile(arr, 0.50)),
        "p90": float(np.quantile(arr, 0.90)),
        "max": float(arr.max()),
    }


def list_mean(values: np.ndarray) -> list[float]:
    arr = np.asarray(values, dtype=np.float64)
    return [float(value) for value in arr.mean(axis=0)]


def pearson_corr(x: np.ndarray, y: np.ndarray) -> float | None:
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    if len(x_arr) != len(y_arr) or len(x_arr) < 2:
        return None
    x_std = float(x_arr.std())
    y_std = float(y_arr.std())
    if x_std <= 1e-12 or y_std <= 1e-12:
        return None
    return float(np.corrcoef(x_arr, y_arr)[0, 1])


def render_markdown(report: dict[str, Any]) -> str:
    comparison = report["comparison"]
    lines = [
        "# AWR-WM H8 Action Geometry Audit",
        "",
        "Scope: H8 action-conditioned latent world model diagnostics only. No training, DINOv2 re-encoding, H12 gate, checkpoint edits, planner, ranking, CEM, or MPC changes were made.",
        "",
        f"Split: `{report['split']}`",
        f"Device: `{report['device']}`",
        f"Windows: `{report['geometry_checks']['num_windows']}`",
        "",
        "## Geometry Checks",
        "",
        geometry_check_table(report),
        "",
        "## SE(2) Integration",
        "",
        f"- Convention: {report['integration']['convention']}",
        f"- SE2 gap: `{report['integration']['se2_gap']}`",
        f"- Gaussian noise source: `{report['integration']['noise_std_source']}`",
        "",
        "## Overall Action Geometry Gaps",
        "",
        overall_geometry_table(report),
        "",
        "## Geometry Stress Subsets",
        "",
        geometry_subset_table(report),
        "",
        degenerate_geometry_note(report),
        "",
        "## Latent Reverse Gaps On Geometry Subsets",
        "",
        latent_subset_table(report),
        "",
        "## Geometry-Latent Correlations",
        "",
        correlation_table(report),
        "",
        "## Previous Path Diagnostic",
        "",
        previous_report_block(report),
        "",
        "## Interpretation",
        "",
        f"- Reversed-action endpoint SE2 gap mean: `{comparison['reverse_endpoint_se2_gap_mean']:.6f}`.",
        f"- Reversed-action path SE2 gap mean: `{comparison['reverse_path_se2_gap_mean']:.6f}`.",
        f"- Path/endpoint SE2 ratio: `{comparison['reverse_path_over_endpoint_se2_ratio']:.3f}`.",
        f"- E1 H8 latent reverse gap mean: `{comparison['e1_h8_latent_reverse_gap_mean']:+.6f}`.",
        f"- E1 path latent reverse gap mean: `{comparison['e1_path_latent_reverse_gap_mean']:+.6f}`.",
        f"- Geometry/model conclusion: {comparison['explanation']}",
        "",
        "## Decision",
        "",
        f"Final decision: **{comparison['decision']}**.",
    ]
    return "\n".join(lines) + "\n"


def geometry_check_table(report: dict[str, Any]) -> str:
    checks = report["geometry_checks"]
    lines = ["| item | value |", "|---|---|"]
    for key, value in checks.items():
        lines.append(f"| {key} | `{value}` |")
    return "\n".join(lines)


def overall_geometry_table(report: dict[str, Any]) -> str:
    lines = [
        "| action mode | endpoint trans | endpoint yaw | endpoint SE2 | path trans | path yaw | path SE2 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for mode in GEOMETRY_ACTION_MODES:
        row = report["geometry_mode_summaries"][mode]["all"]
        lines.append(
            f"| {mode} | {row['endpoint_translation_gap']['mean']:.6f} | {row['endpoint_yaw_gap']['mean']:.6f} | "
            f"{row['endpoint_se2_gap']['mean']:.6f} | {row['path_translation_gap']['mean']:.6f} | "
            f"{row['path_yaw_gap']['mean']:.6f} | {row['path_se2_gap']['mean']:.6f} |"
        )
    return "\n".join(lines)


def geometry_subset_table(report: dict[str, Any]) -> str:
    reverse = report["geometry_mode_summaries"]["reversed_action_sequence"]
    lines = [
        "| subset | count | threshold | endpoint trans | endpoint yaw | endpoint SE2 | path trans | path yaw | path SE2 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    thresholds = report["geometry_thresholds"]
    threshold_by_subset = {
        "all": None,
        "top_20_reverse_endpoint_se2_gap": thresholds["top_20_reverse_endpoint_se2_gap_threshold"],
        "top_20_reverse_path_se2_gap": thresholds["top_20_reverse_path_se2_gap_threshold"],
        "top_20_reverse_endpoint_yaw_gap": thresholds["top_20_reverse_endpoint_yaw_gap_threshold"],
        "top_20_reverse_path_yaw_gap": thresholds["top_20_reverse_path_yaw_gap_threshold"],
        "top_20_reverse_endpoint_translation_gap": thresholds["top_20_reverse_endpoint_translation_gap_threshold"],
        "top_20_reverse_path_translation_gap": thresholds["top_20_reverse_path_translation_gap_threshold"],
    }
    for subset in GEOMETRY_SUBSETS:
        row = reverse[subset]
        lines.append(
            f"| {subset} | {row['count']} | {fmt_optional(threshold_by_subset[subset])} | "
            f"{row['endpoint_translation_gap']['mean']:.6f} | {row['endpoint_yaw_gap']['mean']:.6f} | "
            f"{row['endpoint_se2_gap']['mean']:.6f} | {row['path_translation_gap']['mean']:.6f} | "
            f"{row['path_yaw_gap']['mean']:.6f} | {row['path_se2_gap']['mean']:.6f} |"
        )
    return "\n".join(lines)


def degenerate_geometry_note(report: dict[str, Any]) -> str:
    degenerate = [key for key, value in report["geometry_degenerate_gaps"].items() if value]
    if not degenerate:
        return "No reversed geometry gap was degenerate across the H8 test windows."
    note = "Degenerate reversed geometry gaps: `" + "`, `".join(degenerate) + "`."
    if "endpoint_yaw_gap" in degenerate:
        note += " Endpoint yaw gap is zero because reversing the order of dyaw increments preserves their H8 sum."
    return note


def latent_subset_table(report: dict[str, Any]) -> str:
    lines = [
        "| model | subset | count | H8 latent reverse gap | path latent reverse gap | path delta cosine reverse gap |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for model_name in ["current_best", "E1_mixed_h4_h8"]:
        subsets = report["checkpoints"][model_name]["geometry_subset_reverse_gap_summaries"]
        for subset in GEOMETRY_SUBSETS:
            row = subsets[subset]
            lines.append(
                f"| {model_name} | {subset} | {row['count']} | "
                f"{row['h8_latent_reverse_gap']['mean']:+.6f} | "
                f"{row['path_latent_reverse_gap']['mean']:+.6f} | "
                f"{row['path_delta_cosine_reverse_gap']['mean']:+.6f} |"
            )
    return "\n".join(lines)


def correlation_table(report: dict[str, Any]) -> str:
    lines = [
        "| model | geometry gap | corr H8 latent gap | corr path latent gap | corr path delta cosine gap |",
        "|---|---|---:|---:|---:|",
    ]
    for model_name in ["current_best", "E1_mixed_h4_h8"]:
        correlations = report["checkpoints"][model_name]["geometry_latent_gap_correlations"]
        for geometry_key in GEOMETRY_GAP_KEYS:
            row = correlations[geometry_key]
            lines.append(
                f"| {model_name} | {geometry_key} | {fmt_optional(row['h8_latent_reverse_gap'])} | "
                f"{fmt_optional(row['path_latent_reverse_gap'])} | {fmt_optional(row['path_delta_cosine_reverse_gap'])} |"
            )
    return "\n".join(lines)


def previous_report_block(report: dict[str, Any]) -> str:
    previous = report["previous_path_temporal_order_report"]
    if previous is None:
        return "No previous path temporal-order report was found."
    return "\n".join(
        [
            f"- Path: `{previous['path']}`",
            f"- Decision: `{previous['decision']}`",
            f"- E1 H8 reverse gap: `{previous['e1_reverse_gap_overall']:+.6f}`",
            f"- E1 path reverse gap: `{previous['e1_reverse_path_gap_overall']:+.6f}`",
            f"- Script bug found: `{previous['script_bug_found']}`",
        ]
    )


def fmt_optional(value: float | None) -> str:
    if value is None:
        return "n/a"
    if not math.isfinite(float(value)):
        return "n/a"
    return f"{float(value):.6f}"


def print_summary(report: dict[str, Any], json_path: Path, md_path: Path) -> None:
    comparison = report["comparison"]
    print("AWR-WM H8 action geometry audit")
    print("  script/geometry issue found:", comparison["script_or_geometry_issue_found"])
    print(f"  reversed endpoint SE2 gap mean: {comparison['reverse_endpoint_se2_gap_mean']:.6f}")
    print(f"  reversed path SE2 gap mean: {comparison['reverse_path_se2_gap_mean']:.6f}")
    print(f"  E1 H8 latent reverse gap: {comparison['e1_h8_latent_reverse_gap_mean']:+.6f}")
    print(f"  E1 path latent reverse gap: {comparison['e1_path_latent_reverse_gap_mean']:+.6f}")
    print("  decision:", comparison["decision"])
    print(f"  wrote JSON: {json_path}")
    print(f"  wrote Markdown: {md_path}")


if __name__ == "__main__":
    main()
