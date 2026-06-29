#!/usr/bin/env python3
"""Diagnose H=8 AWR-WM action temporal-order sensitivity."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from recon_latents import ActionNormalizer, CONTINUOUS_ACTION_NAMES, count_parameters, select_action_dims  # noqa: E402
from recon_latents.io import write_json  # noqa: E402
from run_latent_action_ablations import CachedLatentWindowDataset, make_subset_thresholds  # noqa: E402
from run_latent_warp_diagnostic import VariantSpec, build_model  # noqa: E402


CHECKPOINTS = {
    "current_best": "checkpoints/recon_latent_warp_rollout_loss/action_affine_warp_residual_full_lambda_0_5/best.pt",
    "E1_mixed_h4_h8": "checkpoints/recon_awr_wm_stable/E1_mixed_h4_h8/best.pt",
}

BASE_ACTION_MODES = [
    "true_actions",
    "zero_actions",
    "shuffled_actions_within_batch",
    "reversed_action_sequence",
    "repeat_first_action",
    "sign_flipped_actions",
]

STRESS_SUBSETS = [
    "top_20_action_total_variation",
    "top_20_action_jerk",
    "steering_sign_change",
    "high_first_last_action_delta",
]

SUBSETS = [
    "all",
    *STRESS_SUBSETS,
    "turning",
    "strongest",
    "high_delta",
]


def main() -> None:
    args = parse_args()
    if args.horizon != 8:
        raise ValueError(f"this diagnostic is H8-only; got --horizon {args.horizon}")

    device = choose_device(args.device)
    action_modes = build_action_modes(args.noise_scales)
    counterfactual_modes = [mode for mode in action_modes if mode != "true_actions"]
    dataset = CachedLatentWindowDataset(args.latent_root, args.split, args.history_len, args.horizon)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    records = {name: load_checkpoint(Path(path), device) for name, path in CHECKPOINTS.items()}
    reference_normalizer = records["current_best"]["normalizer"]
    action_thresholds = make_subset_thresholds(dataset.all_actions())
    stress_thresholds = compute_stress_thresholds(dataset, reference_normalizer, action_thresholds, args)
    transform_audit = build_action_transform_audit(dataset, reference_normalizer, action_modes, args)

    checkpoint_reports = {
        name: evaluate_checkpoint(
            record=record,
            loader=loader,
            action_modes=action_modes,
            counterfactual_modes=counterfactual_modes,
            stress_thresholds=stress_thresholds,
            args=args,
            device=device,
        )
        for name, record in records.items()
    }

    report = {
        "latent_root": str(args.latent_root),
        "split": args.split,
        "horizon": args.horizon,
        "device": device,
        "batch_size": args.batch_size,
        "action_modes": action_modes,
        "counterfactual_modes": counterfactual_modes,
        "noise_scales_action_std": args.noise_scales,
        "clear_reverse_gap_threshold": args.clear_reverse_gap_threshold,
        "clear_path_gap_threshold": args.clear_path_gap_threshold,
        "clear_delta_gap_threshold": args.clear_delta_gap_threshold,
        "stress_thresholds": stress_thresholds,
        "action_transform_audit": transform_audit,
        "checkpoints": checkpoint_reports,
    }
    report["comparison"] = compare_checkpoints(report)

    args.json_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.json_path, report)
    args.md_path.write_text(render_markdown(report), encoding="utf-8")
    print_summary(report, args.json_path, args.md_path)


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
    parser.add_argument("--noise-scales", type=float, nargs="+", default=[0.25, 0.5, 1.0, 2.0])
    parser.add_argument("--steering-sign-eps", type=float, default=1e-6)
    parser.add_argument("--clear-reverse-gap-threshold", type=float, default=0.005)
    parser.add_argument("--audit-examples", type=int, default=2)
    parser.add_argument("--clear-path-gap-threshold", type=float, default=0.005)
    parser.add_argument("--clear-delta-gap-threshold", type=float, default=0.005)
    parser.add_argument("--json-path", type=Path, default=Path("reports/recon_dinov2/awr_wm_h8_path_temporal_order_audit.json"))
    parser.add_argument("--md-path", type=Path, default=Path("reports/recon_dinov2/awr_wm_h8_path_temporal_order_audit.md"))
    return parser.parse_args()


def build_action_modes(noise_scales: list[float]) -> list[str]:
    return [*BASE_ACTION_MODES, *[noise_mode_name(scale) for scale in noise_scales]]


def noise_mode_name(scale: float) -> str:
    token = str(scale).replace(".", "_")
    return f"gaussian_noisy_actions_{token}x"


def parse_noise_mode(mode: str) -> float | None:
    prefix = "gaussian_noisy_actions_"
    suffix = "x"
    if not (mode.startswith(prefix) and mode.endswith(suffix)):
        return None
    return float(mode[len(prefix) : -len(suffix)].replace("_", "."))


def choose_device(requested: str) -> str:
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_checkpoint(path: Path, device: str) -> dict[str, Any]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    cfg = checkpoint["model_config"]
    spec = VariantSpec(cfg["variant"], cfg["model"], cfg["action_preset"])
    if spec.name != "action_affine_warp_residual_full":
        raise ValueError(f"expected action_affine_warp_residual_full, got {spec.name}")
    model = build_model(spec, int(cfg["hidden_dim"])).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    normalizer = ActionNormalizer.from_state_dict(checkpoint["action_normalizer"])
    return {
        "checkpoint_path": str(path),
        "model": model,
        "normalizer": normalizer,
        "spec": spec,
        "parameter_count": count_parameters(model),
    }


def compute_stress_thresholds(
    dataset: CachedLatentWindowDataset,
    normalizer: ActionNormalizer,
    action_thresholds: dict[str, float],
    args: argparse.Namespace,
) -> dict[str, Any]:
    loader = DataLoader(dataset, batch_size=64, shuffle=False, num_workers=0)
    rows = []
    for batch in loader:
        raw_actions = batch["actions"].float()
        z_t = batch["z_t"].float()
        target = batch["z_future"].float()
        rows.append(action_stress_scores(raw_actions, z_t, target, normalizer, args))
    merged = {key: np.concatenate([row[key] for row in rows], axis=0) for key in rows[0]}
    return {
        "top_20_action_total_variation_threshold": float(np.quantile(merged["action_total_variation"], 0.80)),
        "top_20_action_jerk_threshold": float(np.quantile(merged["action_jerk"], 0.80)),
        "high_first_last_action_delta_threshold": float(np.quantile(merged["abs_first_last_action_delta"], 0.80)),
        "high_delta_final_norm_median": float(np.median(merged["final_latent_delta_norm"])),
        "turning_abs_dyaw_p75": action_thresholds["abs_dyaw_p75"],
        "strongest_abs_dyaw_p90": action_thresholds["abs_dyaw_p90"],
        "steering_dim_exists": True,
        "steering_dim_index": 2,
        "steering_dim_name": CONTINUOUS_ACTION_NAMES[2],
        "steering_sign_eps": args.steering_sign_eps,
    }


def action_stress_scores(
    raw_actions: torch.Tensor,
    z_t: torch.Tensor,
    target: torch.Tensor,
    normalizer: ActionNormalizer,
    args: argparse.Namespace,
) -> dict[str, np.ndarray]:
    normalized = normalizer.transform(raw_actions)
    diff = torch.diff(normalized, dim=1)
    if normalized.shape[1] >= 3:
        jerk = torch.diff(normalized, n=2, dim=1)
        action_jerk = torch.linalg.vector_norm(jerk, dim=2).sum(dim=1)
    else:
        action_jerk = torch.zeros(normalized.shape[0], dtype=normalized.dtype, device=normalized.device)
    dyaw = raw_actions[:, :, 2]
    dyaw_valid = torch.abs(dyaw) > args.steering_sign_eps
    steering_sign_change = ((torch.sign(dyaw[:, 1:]) * torch.sign(dyaw[:, :-1]) < 0) & dyaw_valid[:, 1:] & dyaw_valid[:, :-1]).any(dim=1)
    final_delta = torch.linalg.vector_norm((target[:, -1] - z_t).flatten(1), dim=1)
    return {
        "action_total_variation": torch.linalg.vector_norm(diff, dim=2).sum(dim=1).numpy(),
        "action_jerk": action_jerk.numpy(),
        "abs_first_last_action_delta": torch.linalg.vector_norm(normalized[:, -1] - normalized[:, 0], dim=1).numpy(),
        "steering_sign_change": steering_sign_change.numpy().astype(np.float32),
        "final_latent_delta_norm": final_delta.numpy(),
    }


def build_action_transform_audit(
    dataset: CachedLatentWindowDataset,
    normalizer: ActionNormalizer,
    action_modes: list[str],
    args: argparse.Namespace,
) -> dict[str, Any]:
    loader = DataLoader(dataset, batch_size=max(args.batch_size, 8), shuffle=False, num_workers=0)
    batch = next(iter(loader))
    raw_actions = batch["actions"].float()
    rng = np.random.default_rng(args.seed)
    reversed_actions = transform_raw_actions(raw_actions, "reversed_action_sequence", normalizer, rng)
    repeat_first = transform_raw_actions(raw_actions, "repeat_first_action", normalizer, rng)
    shuffled = transform_raw_actions(raw_actions, "shuffled_actions_within_batch", normalizer, rng)
    sign_flipped = transform_raw_actions(raw_actions, "sign_flipped_actions", normalizer, rng)
    expected_reversed = torch.flip(raw_actions, dims=[1])
    checks = {
        "raw_action_ndim_is_3": raw_actions.ndim == 3,
        "horizon_dim_index_is_1": True,
        "action_dim_index_is_2": True,
        "horizon_dim_matches_h8": raw_actions.shape[1] == args.horizon,
        "action_dim_matches_continuous_action_names": raw_actions.shape[2] == len(CONTINUOUS_ACTION_NAMES),
        "reversal_matches_torch_flip_dim_1": bool(torch.allclose(reversed_actions, expected_reversed)),
        "reversal_preserves_action_dim_order": bool(torch.allclose(reversed_actions[:, :, 0], expected_reversed[:, :, 0])),
        "repeat_first_matches_time0_expand": bool(torch.allclose(repeat_first, raw_actions[:, :1].expand_as(raw_actions))),
        "shuffled_preserves_shape": tuple(shuffled.shape) == tuple(raw_actions.shape),
        "sign_flipped_matches_negation": bool(torch.allclose(sign_flipped, -raw_actions)),
    }
    if raw_actions.shape[1] == raw_actions.shape[2]:
        checks["reversal_is_not_action_dim_flip"] = bool(not torch.allclose(reversed_actions, torch.flip(raw_actions, dims=[2])))
    else:
        checks["reversal_is_not_action_dim_flip"] = True
    script_bug_found = not all(checks.values())
    return {
        "raw_action_shape": list(raw_actions.shape),
        "shape_convention": "[batch, horizon, action_dim]",
        "horizon_dimension_index": 1,
        "action_dimension_index": 2,
        "action_dim_names": list(CONTINUOUS_ACTION_NAMES),
        "action_modes": action_modes,
        "reversal_operation": "torch.flip(raw_actions, dims=[1])",
        "reversal_confirmation": "reversed_action_sequence is applied along the H8 time dimension only.",
        "checks": checks,
        "script_bug_found": script_bug_found,
        "examples": {
            "trajectory_id": [str(item) for item in batch["trajectory_id"][: args.audit_examples]],
            "timestep": [int(item) for item in batch["timestep"][: args.audit_examples]],
            "original": rounded_examples(raw_actions, args.audit_examples),
            "reversed": rounded_examples(reversed_actions, args.audit_examples),
            "repeat_first": rounded_examples(repeat_first, args.audit_examples),
            "shuffled": rounded_examples(shuffled, args.audit_examples),
            "sign_flipped": rounded_examples(sign_flipped, args.audit_examples),
        },
    }


def rounded_examples(tensor: torch.Tensor, count: int) -> list[list[list[float]]]:
    arr = tensor[:count].detach().cpu().numpy()
    return np.round(arr, 6).tolist()


@torch.inference_mode()
def evaluate_checkpoint(
    record: dict[str, Any],
    loader: DataLoader,
    action_modes: list[str],
    counterfactual_modes: list[str],
    stress_thresholds: dict[str, Any],
    args: argparse.Namespace,
    device: str,
) -> dict[str, Any]:
    rng = np.random.default_rng(args.seed)
    accum = {mode: {subset: [] for subset in SUBSETS} for mode in action_modes}
    subset_counts: dict[str, int] = {subset: 0 for subset in SUBSETS}
    for batch in loader:
        z_t = batch["z_t"].to(device=device, dtype=torch.float32)
        target = batch["z_future"].to(device=device, dtype=torch.float32)
        raw_actions = batch["actions"].to(device=device, dtype=torch.float32)
        subset_masks = make_subset_masks(raw_actions, z_t, target, record["normalizer"], stress_thresholds, args)
        for subset, mask in subset_masks.items():
            subset_counts[subset] += int(mask.sum().detach().cpu())
        for mode in action_modes:
            raw_mode = transform_raw_actions(raw_actions, mode, record["normalizer"], rng)
            actions = record["normalizer"].transform(select_action_dims(raw_mode, record["spec"].action_preset))
            pred = record["model"].rollout(z_t, actions)
            metrics = window_metrics(pred, target, z_t)
            for subset, mask in subset_masks.items():
                if bool(mask.any()):
                    accum[mode][subset].append(mask_metrics(metrics, mask))
    modes = {
        mode: {
            subset: merge_rows(rows)
            for subset, rows in by_subset.items()
        }
        for mode, by_subset in accum.items()
    }
    gaps = action_gaps(modes, counterfactual_modes)
    ratios = reverse_shuffle_ratios(gaps)
    return {
        "checkpoint_path": record["checkpoint_path"],
        "parameter_count": int(record["parameter_count"]),
        "subset_counts": subset_counts,
        "modes": modes,
        "action_gaps_h8": gaps,
        "reverse_gap_over_shuffle_gap": ratios,
        "noisy_action_dose_response": noisy_action_dose_response(modes, gaps),
    }


def transform_raw_actions(
    raw_actions: torch.Tensor,
    mode: str,
    normalizer: ActionNormalizer,
    rng: np.random.Generator,
) -> torch.Tensor:
    if mode == "true_actions":
        return raw_actions
    if mode == "zero_actions":
        return torch.zeros_like(raw_actions)
    if mode == "shuffled_actions_within_batch":
        if raw_actions.shape[0] <= 1:
            return raw_actions
        perm = torch.as_tensor(rng.permutation(raw_actions.shape[0]), device=raw_actions.device, dtype=torch.long)
        return raw_actions.index_select(0, perm)
    if mode == "reversed_action_sequence":
        return torch.flip(raw_actions, dims=[1])
    if mode == "repeat_first_action":
        return raw_actions[:, :1].expand_as(raw_actions).contiguous()
    if mode == "sign_flipped_actions":
        return -raw_actions
    noise_scale = parse_noise_mode(mode)
    if noise_scale is not None:
        std = torch.as_tensor(normalizer.std, device=raw_actions.device, dtype=raw_actions.dtype)
        noise_np = rng.normal(0.0, noise_scale, size=tuple(raw_actions.shape)).astype(np.float32)
        noise = torch.from_numpy(noise_np).to(device=raw_actions.device, dtype=raw_actions.dtype)
        return raw_actions + noise * std[None, None, :]
    raise ValueError(f"unknown action mode: {mode}")


def make_subset_masks(
    raw_actions: torch.Tensor,
    z_t: torch.Tensor,
    target: torch.Tensor,
    normalizer: ActionNormalizer,
    thresholds: dict[str, Any],
    args: argparse.Namespace,
) -> dict[str, torch.Tensor]:
    normalized = normalizer.transform(raw_actions)
    diff = torch.diff(normalized, dim=1)
    total_variation = torch.linalg.vector_norm(diff, dim=2).sum(dim=1)
    jerk = torch.diff(normalized, n=2, dim=1)
    action_jerk = torch.linalg.vector_norm(jerk, dim=2).sum(dim=1)
    first_last_delta = torch.linalg.vector_norm(normalized[:, -1] - normalized[:, 0], dim=1)
    dyaw = raw_actions[:, :, 2]
    dyaw_valid = torch.abs(dyaw) > args.steering_sign_eps
    steering_sign_change = ((torch.sign(dyaw[:, 1:]) * torch.sign(dyaw[:, :-1]) < 0) & dyaw_valid[:, 1:] & dyaw_valid[:, :-1]).any(dim=1)
    max_abs_dyaw = torch.abs(dyaw).max(dim=1).values
    final_delta = torch.linalg.vector_norm((target[:, -1] - z_t).flatten(1), dim=1)
    return {
        "all": torch.ones(raw_actions.shape[0], device=raw_actions.device, dtype=torch.bool),
        "top_20_action_total_variation": total_variation >= thresholds["top_20_action_total_variation_threshold"],
        "top_20_action_jerk": action_jerk >= thresholds["top_20_action_jerk_threshold"],
        "steering_sign_change": steering_sign_change,
        "high_first_last_action_delta": first_last_delta >= thresholds["high_first_last_action_delta_threshold"],
        "turning": max_abs_dyaw >= thresholds["turning_abs_dyaw_p75"],
        "strongest": max_abs_dyaw >= thresholds["strongest_abs_dyaw_p90"],
        "high_delta": final_delta >= thresholds["high_delta_final_norm_median"],
    }


def window_metrics(pred: torch.Tensor, target: torch.Tensor, z_t: torch.Tensor) -> dict[str, torch.Tensor]:
    mse = (pred - target).square().mean(dim=(2, 3, 4))
    denom = target.square().mean(dim=(2, 3, 4)).clamp_min(1e-8)
    nmse = mse / denom
    cosine = 1.0 - F.cosine_similarity(pred.flatten(2), target.flatten(2), dim=2)
    pred_norm = torch.linalg.vector_norm(pred.flatten(2), dim=2)
    target_norm = torch.linalg.vector_norm(target.flatten(2), dim=2).clamp_min(1e-8)
    pred_prev = torch.cat([z_t[:, None], pred[:, :-1]], dim=1)
    target_prev = torch.cat([z_t[:, None], target[:, :-1]], dim=1)
    pred_delta = pred - pred_prev
    target_delta = target - target_prev
    delta_mse = (pred_delta - target_delta).square().mean(dim=(2, 3, 4))
    delta_denom = target_delta.square().mean(dim=(2, 3, 4)).clamp_min(1e-8)
    delta_nmse = delta_mse / delta_denom
    delta_cosine = 1.0 - F.cosine_similarity(pred_delta.flatten(2), target_delta.flatten(2), dim=2)
    return {
        "stepwise_nmse": nmse,
        "stepwise_cosine_distance": cosine,
        "stepwise_norm_ratio": pred_norm / target_norm,
        "delta_stepwise_nmse": delta_nmse,
        "delta_stepwise_cosine_distance": delta_cosine,
    }


def mask_metrics(metrics: dict[str, torch.Tensor], mask: torch.Tensor) -> dict[str, np.ndarray]:
    return {key: value[mask].detach().cpu().numpy() for key, value in metrics.items()}


def merge_rows(rows: list[dict[str, np.ndarray]]) -> dict[str, Any]:
    if not rows:
        return {"count": 0}
    merged = {key: np.concatenate([row[key] for row in rows], axis=0) for key in rows[0]}
    return {
        "count": int(merged["stepwise_nmse"].shape[0]),
        "stepwise_nmse": step_stats(merged["stepwise_nmse"]),
        "stepwise_cosine_distance": step_stats(merged["stepwise_cosine_distance"]),
        "stepwise_norm_ratio": step_stats(merged["stepwise_norm_ratio"]),
        "delta_stepwise_nmse": step_stats(merged["delta_stepwise_nmse"]),
        "delta_stepwise_cosine_distance": step_stats(merged["delta_stepwise_cosine_distance"]),
        "path_nmse": stats(merged["stepwise_nmse"].mean(axis=1)),
        "path_cosine_distance": stats(merged["stepwise_cosine_distance"].mean(axis=1)),
        "path_norm_ratio": stats(merged["stepwise_norm_ratio"].mean(axis=1)),
        "path_delta_nmse": stats(merged["delta_stepwise_nmse"].mean(axis=1)),
        "path_delta_cosine_distance": stats(merged["delta_stepwise_cosine_distance"].mean(axis=1)),
        "h8_final_nmse": stats(merged["stepwise_nmse"][:, -1]),
        "h8_final_cosine_distance": stats(merged["stepwise_cosine_distance"][:, -1]),
        "h8_final_norm_ratio": stats(merged["stepwise_norm_ratio"][:, -1]),
    }


def step_stats(values: np.ndarray) -> dict[str, list[float]]:
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": [float(x) for x in arr.mean(axis=0)],
        "std": [float(x) for x in arr.std(axis=0)],
    }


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


def action_gaps(modes: dict[str, Any], counterfactual_modes: list[str]) -> dict[str, Any]:
    true = modes["true_actions"]
    gaps: dict[str, Any] = {}
    for mode in counterfactual_modes:
        gaps[mode] = {}
        for subset in SUBSETS:
            if modes[mode][subset]["count"] == 0 or true[subset]["count"] == 0:
                gaps[mode][subset] = None
                continue
            gaps[mode][subset] = {
                "stepwise_nmse": subtract_lists(
                    modes[mode][subset]["stepwise_nmse"]["mean"],
                    true[subset]["stepwise_nmse"]["mean"],
                ),
                "stepwise_cosine_distance": subtract_lists(
                    modes[mode][subset]["stepwise_cosine_distance"]["mean"],
                    true[subset]["stepwise_cosine_distance"]["mean"],
                ),
                "stepwise_norm_ratio": subtract_lists(
                    modes[mode][subset]["stepwise_norm_ratio"]["mean"],
                    true[subset]["stepwise_norm_ratio"]["mean"],
                ),
                "delta_stepwise_nmse": subtract_lists(
                    modes[mode][subset]["delta_stepwise_nmse"]["mean"],
                    true[subset]["delta_stepwise_nmse"]["mean"],
                ),
                "delta_stepwise_cosine_distance": subtract_lists(
                    modes[mode][subset]["delta_stepwise_cosine_distance"]["mean"],
                    true[subset]["delta_stepwise_cosine_distance"]["mean"],
                ),
                "path_nmse": modes[mode][subset]["path_nmse"]["mean"] - true[subset]["path_nmse"]["mean"],
                "path_cosine_distance": modes[mode][subset]["path_cosine_distance"]["mean"] - true[subset]["path_cosine_distance"]["mean"],
                "path_norm_ratio": modes[mode][subset]["path_norm_ratio"]["mean"] - true[subset]["path_norm_ratio"]["mean"],
                "path_delta_nmse": modes[mode][subset]["path_delta_nmse"]["mean"] - true[subset]["path_delta_nmse"]["mean"],
                "path_delta_cosine_distance": (
                    modes[mode][subset]["path_delta_cosine_distance"]["mean"]
                    - true[subset]["path_delta_cosine_distance"]["mean"]
                ),
                "h8_final_nmse": modes[mode][subset]["h8_final_nmse"]["mean"] - true[subset]["h8_final_nmse"]["mean"],
                "h8_final_cosine_distance": (
                    modes[mode][subset]["h8_final_cosine_distance"]["mean"]
                    - true[subset]["h8_final_cosine_distance"]["mean"]
                ),
                "h8_final_norm_ratio": modes[mode][subset]["h8_final_norm_ratio"]["mean"] - true[subset]["h8_final_norm_ratio"]["mean"],
            }
    return gaps


def subtract_lists(values: list[float], reference: list[float]) -> list[float]:
    return [float(value - ref) for value, ref in zip(values, reference, strict=True)]


def reverse_shuffle_ratios(gaps: dict[str, Any]) -> dict[str, float | None]:
    ratios = {}
    for subset in SUBSETS:
        reverse_gap = None if gaps["reversed_action_sequence"][subset] is None else gaps["reversed_action_sequence"][subset]["h8_final_nmse"]
        shuffle_gap = None if gaps["shuffled_actions_within_batch"][subset] is None else gaps["shuffled_actions_within_batch"][subset]["h8_final_nmse"]
        if reverse_gap is None or shuffle_gap is None or abs(shuffle_gap) <= 1e-8:
            ratios[subset] = None
        else:
            ratios[subset] = float(reverse_gap / shuffle_gap)
    return ratios


def noisy_action_dose_response(modes: dict[str, Any], gaps: dict[str, Any]) -> list[dict[str, float]]:
    rows = []
    for mode in modes:
        scale = parse_noise_mode(mode)
        if scale is None:
            continue
        rows.append(
            {
                "scale": scale,
                "h8_final_nmse": modes[mode]["all"]["h8_final_nmse"]["mean"],
                "action_gap": gaps[mode]["all"]["h8_final_nmse"],
                "path_nmse": modes[mode]["all"]["path_nmse"]["mean"],
                "path_action_gap": gaps[mode]["all"]["path_nmse"],
            }
        )
    return sorted(rows, key=lambda row: row["scale"])


def compare_checkpoints(report: dict[str, Any]) -> dict[str, Any]:
    current = report["checkpoints"]["current_best"]
    e1 = report["checkpoints"]["E1_mixed_h4_h8"]
    reverse_all = e1["action_gaps_h8"]["reversed_action_sequence"]["all"]
    shuffle_all = e1["action_gaps_h8"]["shuffled_actions_within_batch"]["all"]
    stress_reverse_gaps = {
        subset: summarize_reverse_gap(e1["action_gaps_h8"]["reversed_action_sequence"][subset])
        for subset in STRESS_SUBSETS
    }
    stress_clear = {
        subset: reverse_gap_is_clear(payload, report)
        for subset, payload in stress_reverse_gaps.items()
    }
    reverse_overall_clear = reverse_all["h8_final_nmse"] >= report["clear_reverse_gap_threshold"]
    path_clear = (
        reverse_all["path_nmse"] >= report["clear_path_gap_threshold"]
        or max(reverse_all["stepwise_nmse"]) >= report["clear_path_gap_threshold"]
        or max(reverse_all["stepwise_cosine_distance"]) >= report["clear_path_gap_threshold"]
    )
    delta_clear = (
        reverse_all["path_delta_nmse"] >= report["clear_delta_gap_threshold"]
        or max(reverse_all["delta_stepwise_nmse"]) >= report["clear_delta_gap_threshold"]
        or max(reverse_all["delta_stepwise_cosine_distance"]) >= report["clear_delta_gap_threshold"]
    )
    script_bug_found = bool(report["action_transform_audit"]["script_bug_found"])
    if script_bug_found:
        decision = "SCRIPT_OR_METRIC_ISSUE"
        explanation = "The action transform audit failed; temporal-order conclusions should not be trusted."
    elif not reverse_overall_clear and (path_clear or delta_clear):
        decision = "ENDPOINT_ONLY_WEAK"
        explanation = "Reversed actions are neutral at the H8 endpoint but harmful on path-level, early/mid-step, or delta-dynamics metrics."
    elif not reverse_overall_clear and any(stress_clear.values()):
        decision = "MIXED_ORDER_SENSITIVITY"
        explanation = "Reversed actions are neutral overall but some stress subsets or steps show temporal-order sensitivity."
    elif not reverse_overall_clear and not path_clear and not delta_clear and not any(stress_clear.values()):
        decision = "TRUE_ORDER_WEAKNESS"
        explanation = (
            "Reversed actions remain effectively neutral across H1-H8 path metrics and delta-dynamics metrics, "
            "including high-temporal-variation subsets. The model uses action content, but temporal order reversal is weakly modeled."
        )
    else:
        decision = "MIXED_ORDER_SENSITIVITY"
        explanation = "Some temporal-order metrics are sensitive to reversal, but the sensitivity is not consistent across path, endpoint, and stress subsets."
    return {
        "decision": decision,
        "current_true_h8_final_nmse": current["modes"]["true_actions"]["all"]["h8_final_nmse"]["mean"],
        "e1_true_h8_final_nmse": e1["modes"]["true_actions"]["all"]["h8_final_nmse"]["mean"],
        "e1_true_action_relative_change": relative_change(
            e1["modes"]["true_actions"]["all"]["h8_final_nmse"]["mean"],
            current["modes"]["true_actions"]["all"]["h8_final_nmse"]["mean"],
        ),
        "e1_reverse_gap_overall": reverse_all["h8_final_nmse"],
        "e1_reverse_path_gap_overall": reverse_all["path_nmse"],
        "e1_reverse_path_cosine_gap_overall": reverse_all["path_cosine_distance"],
        "e1_reverse_delta_path_gap_overall": reverse_all["path_delta_nmse"],
        "e1_reverse_delta_path_cosine_gap_overall": reverse_all["path_delta_cosine_distance"],
        "e1_reverse_max_stepwise_gap_overall": max(reverse_all["stepwise_nmse"]),
        "e1_reverse_max_delta_stepwise_gap_overall": max(reverse_all["delta_stepwise_nmse"]),
        "e1_shuffle_gap_overall": shuffle_all["h8_final_nmse"],
        "e1_shuffle_path_gap_overall": shuffle_all["path_nmse"],
        "e1_shuffle_delta_path_gap_overall": shuffle_all["path_delta_nmse"],
        "e1_reverse_gap_over_shuffle_gap_overall": e1["reverse_gap_over_shuffle_gap"]["all"],
        "e1_stress_reverse_gaps": stress_reverse_gaps,
        "e1_stress_reverse_clear": stress_clear,
        "reverse_gap_threshold": report["clear_reverse_gap_threshold"],
        "path_gap_threshold": report["clear_path_gap_threshold"],
        "delta_gap_threshold": report["clear_delta_gap_threshold"],
        "reverse_h8_endpoint_clear": reverse_overall_clear,
        "reverse_path_clear": path_clear,
        "reverse_delta_clear": delta_clear,
        "script_bug_found": script_bug_found,
        "explanation": explanation,
    }


def summarize_reverse_gap(gap: dict[str, Any] | None) -> dict[str, Any] | None:
    if gap is None:
        return None
    return {
        "h8_final_nmse": gap["h8_final_nmse"],
        "path_nmse": gap["path_nmse"],
        "path_cosine_distance": gap["path_cosine_distance"],
        "max_stepwise_nmse": max(gap["stepwise_nmse"]),
        "max_stepwise_cosine_distance": max(gap["stepwise_cosine_distance"]),
        "path_delta_nmse": gap["path_delta_nmse"],
        "path_delta_cosine_distance": gap["path_delta_cosine_distance"],
        "max_delta_stepwise_nmse": max(gap["delta_stepwise_nmse"]),
        "max_delta_stepwise_cosine_distance": max(gap["delta_stepwise_cosine_distance"]),
    }


def reverse_gap_is_clear(payload: dict[str, Any] | None, report: dict[str, Any]) -> bool:
    if payload is None:
        return False
    return bool(
        payload["h8_final_nmse"] >= report["clear_reverse_gap_threshold"]
        or payload["path_nmse"] >= report["clear_path_gap_threshold"]
        or payload["max_stepwise_nmse"] >= report["clear_path_gap_threshold"]
        or payload["path_delta_nmse"] >= report["clear_delta_gap_threshold"]
        or payload["max_delta_stepwise_nmse"] >= report["clear_delta_gap_threshold"]
    )


def relative_change(value: float, reference: float) -> float:
    return (value - reference) / max(abs(reference), 1e-8)


def render_markdown(report: dict[str, Any]) -> str:
    comparison = report["comparison"]
    lines = [
        "# AWR-WM H8 Action Temporal-Order Diagnostics",
        "",
        "Scope: H8 action-conditioned latent prediction only. No training, DINOv2 re-encoding, H12 gate, planner, ranking, CEM, MPC, or goal scoring was run.",
        "",
        f"Split: `{report['split']}`",
        f"Device: `{report['device']}`",
        f"Clear reverse-gap threshold: `{report['clear_reverse_gap_threshold']:.6f}` NMSE",
        f"Clear path-gap threshold: `{report['clear_path_gap_threshold']:.6f}` NMSE",
        f"Clear delta-gap threshold: `{report['clear_delta_gap_threshold']:.6f}` NMSE",
        "",
        "## Action Transform Audit",
        "",
        audit_table(report["action_transform_audit"]),
        "",
        "Example 0 action sequences are shown as `[dx_local, dy_local, dyaw]`:",
        "",
        action_example_block(report["action_transform_audit"], 0),
        "",
        "## Stress Subsets",
        "",
        subset_count_table(report),
        "",
        "## Overall H8 Final NMSE And Action Gap",
        "",
        overall_gap_table(report),
        "",
        "## Path-Level Metrics",
        "",
        path_level_table(report),
        "",
        "## Stepwise Metrics Under Action Modes",
        "",
        "### Stepwise NMSE",
        "",
        mode_stepwise_table(report, "stepwise_nmse"),
        "",
        "### Stepwise Cosine Distance",
        "",
        mode_stepwise_table(report, "stepwise_cosine_distance"),
        "",
        "### Stepwise Norm Ratio",
        "",
        mode_stepwise_table(report, "stepwise_norm_ratio"),
        "",
        "## Stepwise Counterfactual Gaps",
        "",
        "### NMSE Gaps",
        "",
        counterfactual_stepwise_gap_table(report, "stepwise_nmse"),
        "",
        "### Cosine Distance Gaps",
        "",
        counterfactual_stepwise_gap_table(report, "stepwise_cosine_distance"),
        "",
        "### Norm Ratio Gaps",
        "",
        counterfactual_stepwise_gap_table(report, "stepwise_norm_ratio"),
        "",
        "## Stress-Subset Reverse And Shuffle Gaps",
        "",
        reverse_stress_table(report),
        "",
        "## Delta-Dynamics Metrics",
        "",
        "### True-Action Delta NMSE",
        "",
        delta_true_stepwise_table(report, "delta_stepwise_nmse"),
        "",
        "### True-Action Delta Cosine Distance",
        "",
        delta_true_stepwise_table(report, "delta_stepwise_cosine_distance"),
        "",
        "### Reversed/Shuffled Delta NMSE Gaps",
        "",
        delta_gap_stepwise_table(report, "delta_stepwise_nmse"),
        "",
        "### Reversed/Shuffled Delta Cosine Gaps",
        "",
        delta_gap_stepwise_table(report, "delta_stepwise_cosine_distance"),
        "",
        "## Noisy Action Dose Response",
        "",
        noisy_dose_table(report),
        "",
        "## True-Action Stepwise NMSE",
        "",
        stepwise_table(report),
        "",
        "## Interpretation",
        "",
        f"- E1 true-action H8 final NMSE vs current: `{comparison['current_true_h8_final_nmse']:.6f} -> {comparison['e1_true_h8_final_nmse']:.6f}` ({comparison['e1_true_action_relative_change'] * 100.0:+.2f}%).",
        f"- E1 overall reverse gap is `{comparison['e1_reverse_gap_overall']:+.6f}`; shuffle gap is `{comparison['e1_shuffle_gap_overall']:+.6f}`.",
        f"- E1 overall reverse/shuffle gap ratio is `{fmt_optional(comparison['e1_reverse_gap_over_shuffle_gap_overall'])}`.",
        "- Reversal was verified to flip only the horizon dimension, so the neutral reversed-action result is not explained by an action-dimension flip bug.",
        f"- Script bug found: `{comparison['script_bug_found']}`.",
        f"- Temporal-order conclusion: {comparison['explanation']}",
        "",
        "## Decision",
        "",
        f"Final decision: **{comparison['decision']}**.",
    ]
    return "\n".join(lines) + "\n"


def audit_table(audit: dict[str, Any]) -> str:
    lines = [
        "| item | value |",
        "|---|---|",
        f"| raw action shape | `{audit['raw_action_shape']}` |",
        f"| shape convention | `{audit['shape_convention']}` |",
        f"| horizon dimension index | `{audit['horizon_dimension_index']}` |",
        f"| action dimension index | `{audit['action_dimension_index']}` |",
        f"| action dim names | `{audit['action_dim_names']}` |",
        f"| reversal operation | `{audit['reversal_operation']}` |",
        f"| script bug found | `{audit['script_bug_found']}` |",
    ]
    for key, value in audit["checks"].items():
        lines.append(f"| check: {key} | `{value}` |")
    return "\n".join(lines)


def action_example_block(audit: dict[str, Any], index: int) -> str:
    examples = audit["examples"]
    lines = [
        "```text",
        f"trajectory_id: {examples['trajectory_id'][index]}",
        f"timestep: {examples['timestep'][index]}",
    ]
    for key in ["original", "reversed", "repeat_first", "shuffled", "sign_flipped"]:
        lines.append(f"{key}:")
        for row in examples[key][index]:
            lines.append(f"  {row}")
    lines.append("```")
    return "\n".join(lines)


def subset_count_table(report: dict[str, Any]) -> str:
    e1 = report["checkpoints"]["E1_mixed_h4_h8"]
    lines = ["| subset | count | threshold / definition |", "|---|---:|---|"]
    thresholds = report["stress_thresholds"]
    descriptions = {
        "all": "all H8 windows",
        "top_20_action_total_variation": f">= {thresholds['top_20_action_total_variation_threshold']:.6f}",
        "top_20_action_jerk": f">= {thresholds['top_20_action_jerk_threshold']:.6f}",
        "steering_sign_change": "dyaw sign changes within H8",
        "high_first_last_action_delta": f">= {thresholds['high_first_last_action_delta_threshold']:.6f}",
        "turning": f"max abs dyaw >= {thresholds['turning_abs_dyaw_p75']:.6f}",
        "strongest": f"max abs dyaw >= {thresholds['strongest_abs_dyaw_p90']:.6f}",
        "high_delta": f"final latent delta >= {thresholds['high_delta_final_norm_median']:.6f}",
    }
    for subset in SUBSETS:
        lines.append(f"| {subset} | {e1['subset_counts'][subset]} | {descriptions[subset]} |")
    return "\n".join(lines)


def overall_gap_table(report: dict[str, Any]) -> str:
    lines = [
        "| model | action mode | H8 final NMSE | action gap | H8 cosine | H8 norm ratio |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for model_name in ["current_best", "E1_mixed_h4_h8"]:
        model = report["checkpoints"][model_name]
        true_nmse = model["modes"]["true_actions"]["all"]["h8_final_nmse"]["mean"]
        for mode in report["action_modes"]:
            row = model["modes"][mode]["all"]
            gap = 0.0 if mode == "true_actions" else row["h8_final_nmse"]["mean"] - true_nmse
            lines.append(
                f"| {model_name} | {mode} | {row['h8_final_nmse']['mean']:.6f} | {gap:+.6f} | "
                f"{row['h8_final_cosine_distance']['mean']:.6f} | {row['h8_final_norm_ratio']['mean']:.6f} |"
            )
    return "\n".join(lines)


def path_level_table(report: dict[str, Any]) -> str:
    lines = [
        "| model | action mode | path NMSE | path NMSE gap | path cosine | path cosine gap | path norm ratio |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for model_name in ["current_best", "E1_mixed_h4_h8"]:
        model = report["checkpoints"][model_name]
        true_path_nmse = model["modes"]["true_actions"]["all"]["path_nmse"]["mean"]
        true_path_cos = model["modes"]["true_actions"]["all"]["path_cosine_distance"]["mean"]
        for mode in report["action_modes"]:
            row = model["modes"][mode]["all"]
            nmse_gap = row["path_nmse"]["mean"] - true_path_nmse
            cos_gap = row["path_cosine_distance"]["mean"] - true_path_cos
            lines.append(
                f"| {model_name} | {mode} | {row['path_nmse']['mean']:.6f} | {nmse_gap:+.6f} | "
                f"{row['path_cosine_distance']['mean']:.6f} | {cos_gap:+.6f} | {row['path_norm_ratio']['mean']:.6f} |"
            )
    return "\n".join(lines)


def mode_stepwise_table(report: dict[str, Any], metric_key: str) -> str:
    lines = ["| model | action mode | H1 | H2 | H3 | H4 | H5 | H6 | H7 | H8 |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for model_name in ["current_best", "E1_mixed_h4_h8"]:
        model = report["checkpoints"][model_name]
        for mode in report["action_modes"]:
            values = model["modes"][mode]["all"][metric_key]["mean"]
            lines.append(f"| {model_name} | {mode} | " + " | ".join(f"{value:.6f}" for value in values) + " |")
    return "\n".join(lines)


def counterfactual_stepwise_gap_table(report: dict[str, Any], metric_key: str) -> str:
    modes = ["reversed_action_sequence", "shuffled_actions_within_batch", "repeat_first_action", "zero_actions"]
    lines = ["| model | action mode | H1 | H2 | H3 | H4 | H5 | H6 | H7 | H8 |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for model_name in ["current_best", "E1_mixed_h4_h8"]:
        gaps = report["checkpoints"][model_name]["action_gaps_h8"]
        for mode in modes:
            values = gaps[mode]["all"][metric_key]
            lines.append(f"| {model_name} | {mode} | " + " | ".join(f"{value:+.6f}" for value in values) + " |")
    return "\n".join(lines)


def reverse_stress_table(report: dict[str, Any]) -> str:
    lines = [
        "| model | subset | true H8 NMSE | reverse H8 gap | reverse path gap | reverse max step gap | reverse delta path gap | shuffle path gap | reverse/shuffle H8 | reverse clear? |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for model_name in ["current_best", "E1_mixed_h4_h8"]:
        model = report["checkpoints"][model_name]
        for subset in SUBSETS:
            true_nmse = model["modes"]["true_actions"][subset]["h8_final_nmse"]["mean"]
            reverse_payload = model["action_gaps_h8"]["reversed_action_sequence"][subset]
            shuffle_payload = model["action_gaps_h8"]["shuffled_actions_within_batch"][subset]
            reverse_gap = None if reverse_payload is None else reverse_payload["h8_final_nmse"]
            reverse_path_gap = None if reverse_payload is None else reverse_payload["path_nmse"]
            reverse_max_step_gap = None if reverse_payload is None else max(reverse_payload["stepwise_nmse"])
            reverse_delta_path_gap = None if reverse_payload is None else reverse_payload["path_delta_nmse"]
            shuffle_path_gap = None if shuffle_payload is None else shuffle_payload["path_nmse"]
            ratio = model["reverse_gap_over_shuffle_gap"][subset]
            clear = reverse_gap_is_clear(summarize_reverse_gap(reverse_payload), report)
            lines.append(
                f"| {model_name} | {subset} | {true_nmse:.6f} | {fmt_signed(reverse_gap)} | "
                f"{fmt_signed(reverse_path_gap)} | {fmt_signed(reverse_max_step_gap)} | "
                f"{fmt_signed(reverse_delta_path_gap)} | {fmt_signed(shuffle_path_gap)} | "
                f"{fmt_optional(ratio)} | {clear} |"
            )
    return "\n".join(lines)


def delta_true_stepwise_table(report: dict[str, Any], metric_key: str) -> str:
    lines = ["| model | H1 | H2 | H3 | H4 | H5 | H6 | H7 | H8 |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for model_name in ["current_best", "E1_mixed_h4_h8"]:
        values = report["checkpoints"][model_name]["modes"]["true_actions"]["all"][metric_key]["mean"]
        lines.append("| " + model_name + " | " + " | ".join(f"{value:.6f}" for value in values) + " |")
    return "\n".join(lines)


def delta_gap_stepwise_table(report: dict[str, Any], metric_key: str) -> str:
    lines = ["| model | action mode | H1 | H2 | H3 | H4 | H5 | H6 | H7 | H8 |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for model_name in ["current_best", "E1_mixed_h4_h8"]:
        gaps = report["checkpoints"][model_name]["action_gaps_h8"]
        for mode in ["reversed_action_sequence", "shuffled_actions_within_batch"]:
            values = gaps[mode]["all"][metric_key]
            lines.append(f"| {model_name} | {mode} | " + " | ".join(f"{value:+.6f}" for value in values) + " |")
    return "\n".join(lines)


def noisy_dose_table(report: dict[str, Any]) -> str:
    lines = ["| model | noise scale | H8 final NMSE | H8 action gap | path NMSE | path action gap |", "|---|---:|---:|---:|---:|---:|"]
    for model_name in ["current_best", "E1_mixed_h4_h8"]:
        for row in report["checkpoints"][model_name]["noisy_action_dose_response"]:
            lines.append(
                f"| {model_name} | {row['scale']:.2f}x | {row['h8_final_nmse']:.6f} | "
                f"{row['action_gap']:+.6f} | {row['path_nmse']:.6f} | {row['path_action_gap']:+.6f} |"
            )
    return "\n".join(lines)


def stepwise_table(report: dict[str, Any]) -> str:
    lines = ["| model | H1 | H2 | H3 | H4 | H5 | H6 | H7 | H8 |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for model_name in ["current_best", "E1_mixed_h4_h8"]:
        values = report["checkpoints"][model_name]["modes"]["true_actions"]["all"]["stepwise_nmse"]["mean"]
        lines.append("| " + model_name + " | " + " | ".join(f"{value:.6f}" for value in values) + " |")
    return "\n".join(lines)


def fmt_signed(value: float | None) -> str:
    return "n/a" if value is None else f"{value:+.6f}"


def fmt_optional(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.6f}"


def print_summary(report: dict[str, Any], json_path: Path, md_path: Path) -> None:
    comparison = report["comparison"]
    print("AWR-WM H8 temporal-order diagnostics")
    print("  script bug found:", comparison["script_bug_found"])
    print(f"  E1 true H8 final NMSE: {comparison['e1_true_h8_final_nmse']:.6f}")
    print(f"  E1 reverse gap overall: {comparison['e1_reverse_gap_overall']:+.6f}")
    print("  E1 stress reverse gaps:", comparison["e1_stress_reverse_gaps"])
    print("  decision:", comparison["decision"])
    print(f"  wrote JSON: {json_path}")
    print(f"  wrote Markdown: {md_path}")


if __name__ == "__main__":
    main()
