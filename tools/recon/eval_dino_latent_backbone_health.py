#!/usr/bin/env python3
"""Evaluate DINOv2 patch-latent backbone health for AWR-WM checkpoints."""

from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[2]
LEGACY_TOOLS = Path(__file__).resolve().parent / "legacy"
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(LEGACY_TOOLS))

from recon_latents import (  # noqa: E402
    ActionAffineWarpResidualActionCondV1A0Split,
    ActionAffineWarpResidualActionCondV1A3Small,
    ActionAffineWarpResidualActionCondV1A3TokenLite,
    ActionNormalizer,
    build_actioncond_v1_features,
    count_parameters,
)
from latent_window_utils import CachedLatentWindowDataset  # noqa: E402
from run_latent_warp_diagnostic import VariantSpec, build_model  # noqa: E402


EPS = 1e-8
ACTION_MODES = [
    "true_actions",
    "zero_actions",
    "shuffled_action",
    "repeat_first_action",
    "noisy_action",
]


@dataclass(frozen=True)
class BackboneRecord:
    name: str
    model: torch.nn.Module
    action_kind: str
    normalizer: ActionNormalizer
    checkpoint_path: Path
    model_config: dict[str, Any]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=None, help="Optional JSON/YAML config snapshot to copy into out-dir.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--latent-root", type=Path, default=Path("data/processed/recon_dinov2_vits14_224"))
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--history-len", type=int, default=1)
    parser.add_argument("--horizon", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument("--save-heatmaps", action="store_true")
    parser.add_argument("--action-ablation", action="store_true")
    parser.add_argument("--base-norm-blend-gamma", type=float, default=None)
    parser.add_argument("--latency-warmup-iters", type=int, default=5)
    parser.add_argument("--latency-timed-iters", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.horizon < 1:
        raise ValueError("--horizon must be >= 1")
    set_seed(args.seed)
    device = choose_device(args.device)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.config is not None and args.config.exists():
        shutil.copy2(args.config, args.out_dir / args.config.name)

    dataset = CachedLatentWindowDataset(args.latent_root, args.split, args.history_len, args.horizon)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    record = load_record(args.checkpoint, device)
    if record.name == "A3_tokenlite" and args.base_norm_blend_gamma is not None:
        record.model.base_norm_blend_gamma = float(args.base_norm_blend_gamma)
    context = build_subset_context(dataset, args)
    raw_action_std = dataset.all_actions().std(axis=0).astype(np.float32)
    metrics = evaluate(record, loader, context, raw_action_std, args, device)
    metrics["meta"] = {
        "checkpoint": str(args.checkpoint),
        "latent_root": str(args.latent_root),
        "split": args.split,
        "history_len": args.history_len,
        "horizon": args.horizon,
        "batch_size": args.batch_size,
        "device": device,
        "model_name": record.name,
        "parameter_count": count_parameters(record.model),
        "model_config": record.model_config,
        "subset_counts": {name: int(mask.sum()) for name, mask in context["masks"].items()},
    }
    write_json(args.out_dir / "metrics.json", metrics)
    write_metrics_csv(args.out_dir / "metrics.csv", metrics)
    if args.save_heatmaps:
        save_heatmap_outputs(args.out_dir, metrics["per_patch"])
    print(json.dumps(metrics["summary"], indent=2))
    print(f"wrote {args.out_dir / 'metrics.json'}")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def choose_device(requested: str) -> str:
    if requested != "auto":
        if requested == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("requested CUDA but torch.cuda.is_available() is False")
        if requested == "mps" and not (getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()):
            raise RuntimeError("requested MPS but torch.backends.mps.is_available() is False")
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_record(path: Path, device: str) -> BackboneRecord:
    if not path.exists():
        raise FileNotFoundError(f"missing checkpoint: {path}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    cfg = dict(checkpoint.get("model_config", {}))
    variant = str(cfg.get("variant") or checkpoint.get("variant") or cfg.get("model") or "")
    if "a3_tokenlite" in variant:
        model = ActionAffineWarpResidualActionCondV1A3TokenLite(
            hidden_dim=int(cfg["hidden_dim"]),
            residual_depth=int(cfg.get("residual_depth", 2)),
            adapter_dim=int(cfg.get("adapter_dim", 128)),
            adapter_blocks=int(cfg.get("adapter_blocks", 2)),
            warp_action_dim=int(cfg.get("warp_action_dim", 3)),
            film_action_dim=int(cfg.get("film_action_dim", 9)),
            base_norm_blend_gamma=float(cfg.get("base_norm_blend_gamma", 0.0)),
        )
        action_kind = "actioncond_v1"
        normalizer = ActionNormalizer.from_state_dict(checkpoint["action_feature_normalizer"])
        name = "A3_tokenlite"
    elif "a3_small" in variant:
        model = ActionAffineWarpResidualActionCondV1A3Small(
            hidden_dim=int(cfg["hidden_dim"]),
            residual_depth=int(cfg.get("residual_depth", 2)),
            warp_action_dim=int(cfg.get("warp_action_dim", 3)),
            film_action_dim=int(cfg.get("film_action_dim", 9)),
        )
        action_kind = "actioncond_v1"
        normalizer = ActionNormalizer.from_state_dict(checkpoint["action_feature_normalizer"])
        name = "A3_small_residual"
    elif "a0_split" in variant:
        model = ActionAffineWarpResidualActionCondV1A0Split(
            hidden_dim=int(cfg["hidden_dim"]),
            warp_action_dim=int(cfg.get("warp_action_dim", 3)),
            film_action_dim=int(cfg.get("film_action_dim", 9)),
        )
        action_kind = "actioncond_v1"
        normalizer = ActionNormalizer.from_state_dict(checkpoint["action_feature_normalizer"])
        name = "A0_split"
    else:
        spec = VariantSpec(cfg["variant"], cfg["model"], cfg["action_preset"])
        model = build_model(spec, int(cfg["hidden_dim"]))
        action_kind = "raw_normalized"
        normalizer = ActionNormalizer.from_state_dict(checkpoint["action_normalizer"])
        name = str(cfg.get("objective_variant") or cfg.get("variant") or "E1_or_legacy")
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)
    model.eval()
    return BackboneRecord(name=name, model=model, action_kind=action_kind, normalizer=normalizer, checkpoint_path=path, model_config=cfg)


def build_subset_context(dataset: CachedLatentWindowDataset, args: argparse.Namespace) -> dict[str, Any]:
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
    raw_actions = []
    delta_energy = []
    for batch_index, batch in enumerate(loader):
        if args.max_batches is not None and batch_index >= args.max_batches:
            break
        actions = batch["actions"].numpy().astype(np.float32)
        raw_actions.append(actions)
        z_t = batch["z_t"].float()
        z_h = batch["z_future"][:, -1].float()
        delta_energy.append(torch.linalg.vector_norm((z_h - z_t).flatten(1), dim=1).numpy())
    actions_np = np.concatenate(raw_actions, axis=0)
    delta_np = np.concatenate(delta_energy, axis=0)
    # Match the existing ActionCond-v1 H8 diagnostics in
    # run_awr_wm_actioncond_v1_a0_split.py for clean historical comparison.
    turning_score = np.max(np.abs(actions_np[:, :, 2]), axis=1)
    strongest_score = np.max(np.abs(actions_np[:, :, 2]), axis=1)
    thresholds = {
        "turning_p75": float(np.quantile(turning_score, 0.75)),
        "strongest_p90": float(np.quantile(strongest_score, 0.90)),
        "high_delta_median": float(np.median(delta_np)),
    }
    masks = {
        "all": np.ones(len(actions_np), dtype=bool),
        "turning": turning_score >= thresholds["turning_p75"],
        "strongest": strongest_score >= thresholds["strongest_p90"],
        "high_delta": delta_np >= thresholds["high_delta_median"],
    }
    return {"masks": masks, "thresholds": thresholds}


@torch.no_grad()
def evaluate(
    record: BackboneRecord,
    loader: DataLoader,
    context: dict[str, Any],
    raw_action_std: np.ndarray,
    args: argparse.Namespace,
    device: str,
) -> dict[str, Any]:
    modes = ACTION_MODES if args.action_ablation else ["true_actions"]
    rows: dict[str, list[dict[str, np.ndarray]]] = {mode: [] for mode in modes}
    per_patch = init_per_patch(args.horizon)
    finite_count = 0
    total_count = 0
    rng = np.random.default_rng(args.seed)
    start = time.perf_counter()
    for batch_index, batch in enumerate(loader):
        if args.max_batches is not None and batch_index >= args.max_batches:
            break
        z_t = batch["z_t"].to(device=device, dtype=torch.float32)
        target = batch["z_future"].to(device=device, dtype=torch.float32)
        raw_actions = batch["actions"].to(device=device, dtype=torch.float32)
        for mode in modes:
            mode_actions = transform_actions(raw_actions, mode, raw_action_std, rng)
            actions = prepare_actions(record, mode_actions, args.horizon)
            if record.name == "A3_tokenlite" and mode == "true_actions":
                pred, diag = rollout_tokenlite_with_diagnostics(record.model, z_t, actions, record.model.base_norm_blend_gamma)
            else:
                pred = record.model.rollout(z_t, actions)
                diag = None
            if mode == "true_actions":
                update_per_patch(per_patch, pred, target)
                if diag is not None:
                    rows.setdefault("base_pred", []).append(window_metrics(diag["base_pred"], target))
                    rows.setdefault("raw_pred", []).append(window_metrics(diag["raw_pred"], target))
                    rows.setdefault("rescaled_to_base_norm", []).append(window_metrics(diag["rescaled_to_base_norm"], target))
                    rows.setdefault("tokenlite_diagnostics", []).append(tokenlite_delta_metrics(diag["base_pred"], diag["raw_pred"]))
                    rows.setdefault("blend_scale", []).append({"scale": diag["raw_to_blend_scale"].detach().cpu().numpy()})
            finite_count += int(torch.isfinite(pred).flatten(1).all(dim=1).sum().item())
            total_count += int(pred.shape[0])
            rows[mode].append(window_metrics(pred, target))
    elapsed = time.perf_counter() - start
    arrays = {mode: concat_rows(mode_rows) for mode, mode_rows in rows.items()}
    mode_arrays = {mode: arr for mode, arr in arrays.items() if mode in modes or mode in {"base_pred", "raw_pred", "rescaled_to_base_norm"}}
    subset_metrics = {
        mode: {subset: summarize_subset(metric_arrays, mask) for subset, mask in context["masks"].items()}
        for mode, metric_arrays in mode_arrays.items()
    }
    true_all = subset_metrics["true_actions"]["all"]
    summary = flatten_summary(true_all, subset_metrics)
    summary["finite_ratio"] = float(finite_count / max(total_count, 1))
    summary["eval_wall_sec"] = float(elapsed)
    summary["examples_per_sec"] = float(total_count / max(elapsed, EPS))
    summary.update(benchmark_latency(record, loader.dataset, args, device))
    if "base_pred" in subset_metrics:
        summary["base_norm_ratio"] = subset_metrics["base_pred"]["all"]["h8_norm_ratio"]["mean"]
        summary["tokenlite_norm_ratio"] = true_all["h8_norm_ratio"]["mean"]
        summary["base_h8_nmse"] = subset_metrics["base_pred"]["all"]["h8_nmse"]["mean"]
        summary["raw_h8_nmse"] = subset_metrics["raw_pred"]["all"]["h8_nmse"]["mean"]
        summary["blend_h8_nmse"] = true_all["h8_nmse"]["mean"]
        summary["base_h8_norm_ratio"] = subset_metrics["base_pred"]["all"]["h8_norm_ratio"]["mean"]
        summary["raw_h8_norm_ratio"] = subset_metrics["raw_pred"]["all"]["h8_norm_ratio"]["mean"]
        summary["blend_h8_norm_ratio"] = true_all["h8_norm_ratio"]["mean"]
        summary["tokenlite_rescaled_to_base_norm_nmse"] = subset_metrics["rescaled_to_base_norm"]["all"]["h8_nmse"]["mean"]
        summary["tokenlite_rescaled_to_base_norm_path_nmse"] = subset_metrics["rescaled_to_base_norm"]["all"]["path_nmse"]["mean"]
        summary["tokenlite_rescaled_to_base_norm_h8_norm_ratio"] = subset_metrics["rescaled_to_base_norm"]["all"]["h8_norm_ratio"]["mean"]
        summary["raw_cosine_vs_target"] = subset_metrics["raw_pred"]["all"]["h8_cosine_similarity"]["mean"]
        summary["blend_cosine_vs_target"] = true_all["h8_cosine_similarity"]["mean"]
        summary["base_cosine_vs_target"] = subset_metrics["base_pred"]["all"]["h8_cosine_similarity"]["mean"]
        diag_arrays = concat_tokenlite_delta_rows(rows["tokenlite_diagnostics"])
        summary["tokenlite_minus_base_delta_norm"] = float(diag_arrays["delta_norm"].mean())
        summary["tokenlite_delta_base_cosine"] = float(diag_arrays["delta_base_cosine"].mean())
        scale = np.concatenate([row["scale"] for row in rows["blend_scale"]], axis=0).reshape(-1)
        summary["raw_to_blend_scale_mean"] = float(scale.mean())
        summary["raw_to_blend_scale_p10"] = float(np.quantile(scale, 0.10))
        summary["raw_to_blend_scale_p50"] = float(np.quantile(scale, 0.50))
        summary["raw_to_blend_scale_p90"] = float(np.quantile(scale, 0.90))
    return {
        "summary": summary,
        "subsets": subset_metrics,
        "per_patch": finalize_per_patch(per_patch),
        "thresholds": context["thresholds"],
    }


def prepare_actions(record: BackboneRecord, raw_actions: torch.Tensor, horizon: int) -> torch.Tensor:
    if record.action_kind == "raw_normalized":
        return record.normalizer.transform(raw_actions)
    features = build_actioncond_v1_features(raw_actions, horizon=horizon, validate=False)
    return record.normalizer.transform(features)


def transform_actions(raw_actions: torch.Tensor, mode: str, raw_action_std: np.ndarray, rng: np.random.Generator) -> torch.Tensor:
    if mode == "true_actions":
        return raw_actions
    if mode == "zero_actions":
        return torch.zeros_like(raw_actions)
    if mode == "shuffled_action":
        if raw_actions.shape[0] <= 1:
            return raw_actions
        perm = torch.as_tensor(rng.permutation(raw_actions.shape[0]), device=raw_actions.device, dtype=torch.long)
        return raw_actions.index_select(0, perm)
    if mode == "repeat_first_action":
        return raw_actions[:, :1].expand_as(raw_actions).contiguous()
    if mode == "noisy_action":
        std = torch.as_tensor(raw_action_std, device=raw_actions.device, dtype=raw_actions.dtype)
        noise = torch.randn_like(raw_actions) * std[None, None, :] * 0.5
        return raw_actions + noise
    raise ValueError(f"unknown action mode: {mode}")


def rollout_tokenlite_with_diagnostics(
    model: torch.nn.Module,
    z_t: torch.Tensor,
    actions: torch.Tensor,
    gamma: float,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    old_gamma = float(model.base_norm_blend_gamma)
    model.base_norm_blend_gamma = float(gamma)
    current = z_t
    preds = []
    raw_preds = []
    base_preds = []
    rescaled_preds = []
    blend_scales = []
    try:
        for step in range(actions.shape[1]):
            details = model.forward_with_diagnostics(current, actions[:, step])
            pred = details["pred"]
            raw = details["raw_pred"]
            base = details["base_pred"]
            raw_norm = torch.linalg.vector_norm(raw, dim=1, keepdim=True).clamp_min(EPS)
            base_norm = torch.linalg.vector_norm(base, dim=1, keepdim=True)
            gamma_scale = torch.clamp(((1.0 - float(gamma)) * raw_norm + float(gamma) * base_norm) / raw_norm, min=0.75, max=1.50)
            scale = torch.clamp(base_norm / raw_norm, min=0.75, max=1.50)
            preds.append(pred)
            raw_preds.append(raw)
            base_preds.append(base)
            rescaled_preds.append(raw * scale)
            blend_scales.append(gamma_scale.squeeze(1))
            current = pred
    finally:
        model.base_norm_blend_gamma = old_gamma
    return torch.stack(preds, dim=1), {
        "raw_pred": torch.stack(raw_preds, dim=1),
        "base_pred": torch.stack(base_preds, dim=1),
        "rescaled_to_base_norm": torch.stack(rescaled_preds, dim=1),
        "raw_to_blend_scale": torch.stack(blend_scales, dim=1),
    }


def tokenlite_delta_metrics(base: torch.Tensor, raw: torch.Tensor) -> dict[str, np.ndarray]:
    delta = raw - base
    delta_norm = torch.linalg.vector_norm(delta.flatten(2), dim=2)
    base_flat = base.flatten(2)
    delta_base_cosine = F.cosine_similarity(delta.flatten(2), base_flat, dim=2)
    return {
        "delta_norm": delta_norm.detach().cpu().numpy(),
        "delta_base_cosine": delta_base_cosine.detach().cpu().numpy(),
    }


def concat_tokenlite_delta_rows(rows: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    return {key: np.concatenate([row[key] for row in rows], axis=0) for key in rows[0]}


def window_metrics(pred: torch.Tensor, target: torch.Tensor) -> dict[str, np.ndarray]:
    mse = (pred - target).square().mean(dim=(2, 3, 4))
    denom = target.square().mean(dim=(2, 3, 4)).clamp_min(EPS)
    nmse = mse / denom
    cosine_similarity = F.cosine_similarity(pred.flatten(2), target.flatten(2), dim=2)
    cosine = 1.0 - cosine_similarity
    pred_norm = torch.linalg.vector_norm(pred.flatten(2), dim=2)
    target_norm = torch.linalg.vector_norm(target.flatten(2), dim=2).clamp_min(EPS)
    pred_token_norm = torch.linalg.vector_norm(pred, dim=2)
    target_token_norm = torch.linalg.vector_norm(target, dim=2).clamp_min(EPS)
    target_norm2 = target.square().sum(dim=2).clamp_min(EPS)
    alpha = (pred * target).sum(dim=2) / target_norm2
    parallel = alpha[:, :, None] * target
    tangent = pred - parallel
    parallel_mse = (parallel - target).square().mean(dim=(2, 3, 4))
    parallel_nmse = parallel_mse / denom
    tangent_energy_ratio = tangent.square().mean(dim=(2, 3, 4)) / denom
    log_norm_error = torch.abs(torch.log(pred_token_norm.clamp_min(EPS)) - torch.log(target_token_norm))
    token_norm_mse = ((pred_token_norm / target_token_norm) - 1.0).square()
    return {
        "nmse": nmse.detach().cpu().numpy(),
        "cosine": cosine.detach().cpu().numpy(),
        "cosine_similarity": cosine_similarity.detach().cpu().numpy(),
        "norm_ratio": (pred_norm / target_norm).detach().cpu().numpy(),
        "pred_norm": pred_norm.detach().cpu().numpy(),
        "target_norm": target_norm.detach().cpu().numpy(),
        "radial_alpha": alpha.mean(dim=(2, 3)).detach().cpu().numpy(),
        "radial_alpha_tokens": alpha.detach().flatten(2).cpu().numpy(),
        "parallel_nmse": parallel_nmse.detach().cpu().numpy(),
        "tangent_energy_ratio": tangent_energy_ratio.detach().cpu().numpy(),
        "log_norm_error": log_norm_error.mean(dim=(2, 3)).detach().cpu().numpy(),
        "token_norm_mse": token_norm_mse.mean(dim=(2, 3)).detach().cpu().numpy(),
    }


def concat_rows(rows: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    if not rows:
        raise RuntimeError("no evaluation rows collected")
    return {key: np.concatenate([row[key] for row in rows], axis=0) for key in rows[0]}


def summarize_subset(arrays: dict[str, np.ndarray], mask: np.ndarray) -> dict[str, Any]:
    mask = mask[: arrays["nmse"].shape[0]]
    return {
        "count": int(mask.sum()),
        "stepwise_nmse": stats_by_step(arrays["nmse"][mask]),
        "stepwise_cosine": stats_by_step(arrays["cosine"][mask]),
        "stepwise_norm_ratio": stats_by_step(arrays["norm_ratio"][mask]),
        "h1_nmse": scalar_stats(arrays["nmse"][mask, 0]),
        "h2_nmse": scalar_stats(arrays["nmse"][mask, min(1, arrays["nmse"].shape[1] - 1)]),
        "h3_nmse": scalar_stats(arrays["nmse"][mask, min(2, arrays["nmse"].shape[1] - 1)]),
        "h4_nmse": scalar_stats(arrays["nmse"][mask, min(3, arrays["nmse"].shape[1] - 1)]),
        "h5_nmse": scalar_stats(arrays["nmse"][mask, min(4, arrays["nmse"].shape[1] - 1)]),
        "h6_nmse": scalar_stats(arrays["nmse"][mask, min(5, arrays["nmse"].shape[1] - 1)]),
        "h7_nmse": scalar_stats(arrays["nmse"][mask, min(6, arrays["nmse"].shape[1] - 1)]),
        "h8_nmse": scalar_stats(arrays["nmse"][mask, -1]),
        "path_nmse": scalar_stats(arrays["nmse"][mask].mean(axis=1)),
        "h1_norm_ratio": scalar_stats(arrays["norm_ratio"][mask, 0]),
        "h2_norm_ratio": scalar_stats(arrays["norm_ratio"][mask, min(1, arrays["norm_ratio"].shape[1] - 1)]),
        "h3_norm_ratio": scalar_stats(arrays["norm_ratio"][mask, min(2, arrays["norm_ratio"].shape[1] - 1)]),
        "h4_norm_ratio": scalar_stats(arrays["norm_ratio"][mask, min(3, arrays["norm_ratio"].shape[1] - 1)]),
        "h5_norm_ratio": scalar_stats(arrays["norm_ratio"][mask, min(4, arrays["norm_ratio"].shape[1] - 1)]),
        "h6_norm_ratio": scalar_stats(arrays["norm_ratio"][mask, min(5, arrays["norm_ratio"].shape[1] - 1)]),
        "h7_norm_ratio": scalar_stats(arrays["norm_ratio"][mask, min(6, arrays["norm_ratio"].shape[1] - 1)]),
        "h8_norm_ratio": scalar_stats(arrays["norm_ratio"][mask, -1]),
        "h1_cosine": scalar_stats(arrays["cosine"][mask, 0]),
        "h4_cosine": scalar_stats(arrays["cosine"][mask, min(3, arrays["cosine"].shape[1] - 1)]),
        "h6_cosine": scalar_stats(arrays["cosine"][mask, min(5, arrays["cosine"].shape[1] - 1)]),
        "h8_cosine": scalar_stats(arrays["cosine"][mask, -1]),
        "h1_cosine_similarity": scalar_stats(arrays["cosine_similarity"][mask, 0]),
        "h4_cosine_similarity": scalar_stats(arrays["cosine_similarity"][mask, min(3, arrays["cosine_similarity"].shape[1] - 1)]),
        "h6_cosine_similarity": scalar_stats(arrays["cosine_similarity"][mask, min(5, arrays["cosine_similarity"].shape[1] - 1)]),
        "h8_cosine_similarity": scalar_stats(arrays["cosine_similarity"][mask, -1]),
        "h1_radial_alpha": scalar_stats(arrays["radial_alpha"][mask, 0]),
        "h4_radial_alpha": scalar_stats(arrays["radial_alpha"][mask, min(3, arrays["radial_alpha"].shape[1] - 1)]),
        "h6_radial_alpha": scalar_stats(arrays["radial_alpha"][mask, min(5, arrays["radial_alpha"].shape[1] - 1)]),
        "h8_radial_alpha": scalar_stats(arrays["radial_alpha"][mask, -1]),
        "h8_radial_alpha_quantiles": quantile_stats(arrays["radial_alpha_tokens"][mask, -1].reshape(-1)),
        "h8_parallel_nmse": scalar_stats(arrays["parallel_nmse"][mask, -1]),
        "h8_tangent_energy_ratio": scalar_stats(arrays["tangent_energy_ratio"][mask, -1]),
        "h8_angular_cosine_mean": scalar_stats(arrays["cosine_similarity"][mask, -1]),
        "h8_pred_to_target_norm_ratio_mean": scalar_stats(arrays["norm_ratio"][mask, -1]),
        "h8_log_norm_error": scalar_stats(arrays["log_norm_error"][mask, -1]),
        "h8_token_norm_mse": scalar_stats(arrays["token_norm_mse"][mask, -1]),
        "pred_norm_mean": float(arrays["pred_norm"][mask].mean()),
        "pred_norm_std": float(arrays["pred_norm"][mask].std()),
        "target_norm_mean": float(arrays["target_norm"][mask].mean()),
        "target_norm_std": float(arrays["target_norm"][mask].std()),
    }


def stats_by_step(values: np.ndarray) -> dict[str, list[float]]:
    return {"mean": values.mean(axis=0).astype(float).tolist(), "std": values.std(axis=0).astype(float).tolist()}


def scalar_stats(values: np.ndarray) -> dict[str, float]:
    return {"mean": float(values.mean()), "std": float(values.std())}


def quantile_stats(values: np.ndarray) -> dict[str, float]:
    return {
        "p10": float(np.quantile(values, 0.10)),
        "p50": float(np.quantile(values, 0.50)),
        "p90": float(np.quantile(values, 0.90)),
    }


def flatten_summary(true_all: dict[str, Any], subset_metrics: dict[str, dict[str, dict[str, Any]]]) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "h1_nmse": true_all["h1_nmse"]["mean"],
        "h2_nmse": true_all["h2_nmse"]["mean"],
        "h3_nmse": true_all["h3_nmse"]["mean"],
        "h4_nmse": true_all["h4_nmse"]["mean"],
        "h5_nmse": true_all["h5_nmse"]["mean"],
        "h6_nmse": true_all["h6_nmse"]["mean"],
        "h7_nmse": true_all["h7_nmse"]["mean"],
        "h8_nmse": true_all["h8_nmse"]["mean"],
        "path_nmse": true_all["path_nmse"]["mean"],
        "h1_norm_ratio": true_all["h1_norm_ratio"]["mean"],
        "h2_norm_ratio": true_all["h2_norm_ratio"]["mean"],
        "h3_norm_ratio": true_all["h3_norm_ratio"]["mean"],
        "h4_norm_ratio": true_all["h4_norm_ratio"]["mean"],
        "h5_norm_ratio": true_all["h5_norm_ratio"]["mean"],
        "h6_norm_ratio": true_all["h6_norm_ratio"]["mean"],
        "h7_norm_ratio": true_all["h7_norm_ratio"]["mean"],
        "h8_norm_ratio": true_all["h8_norm_ratio"]["mean"],
        "h1_cosine": true_all["h1_cosine"]["mean"],
        "h4_cosine": true_all["h4_cosine"]["mean"],
        "h6_cosine": true_all["h6_cosine"]["mean"],
        "h8_cosine": true_all["h8_cosine"]["mean"],
        "h1_cosine_similarity": true_all["h1_cosine_similarity"]["mean"],
        "h4_cosine_similarity": true_all["h4_cosine_similarity"]["mean"],
        "h6_cosine_similarity": true_all["h6_cosine_similarity"]["mean"],
        "h8_cosine_similarity": true_all["h8_cosine_similarity"]["mean"],
        "h1_radial_alpha_mean": true_all["h1_radial_alpha"]["mean"],
        "h4_radial_alpha_mean": true_all["h4_radial_alpha"]["mean"],
        "h6_radial_alpha_mean": true_all["h6_radial_alpha"]["mean"],
        "h8_radial_alpha_mean": true_all["h8_radial_alpha"]["mean"],
        "h8_radial_alpha_std": true_all["h8_radial_alpha"]["std"],
        "h8_radial_alpha_p10": true_all["h8_radial_alpha_quantiles"]["p10"],
        "h8_radial_alpha_p50": true_all["h8_radial_alpha_quantiles"]["p50"],
        "h8_radial_alpha_p90": true_all["h8_radial_alpha_quantiles"]["p90"],
        "h8_parallel_nmse": true_all["h8_parallel_nmse"]["mean"],
        "h8_tangent_energy_ratio": true_all["h8_tangent_energy_ratio"]["mean"],
        "h8_angular_cosine_mean": true_all["h8_angular_cosine_mean"]["mean"],
        "h8_pred_to_target_norm_ratio_mean": true_all["h8_pred_to_target_norm_ratio_mean"]["mean"],
        "h8_log_norm_error": true_all["h8_log_norm_error"]["mean"],
        "h8_token_norm_mse": true_all["h8_token_norm_mse"]["mean"],
        "turning_nmse": subset_metrics["true_actions"]["turning"]["h8_nmse"]["mean"],
        "strongest_nmse": subset_metrics["true_actions"]["strongest"]["h8_nmse"]["mean"],
        "high_delta_nmse": subset_metrics["true_actions"]["high_delta"]["h8_nmse"]["mean"],
        "true_action_nmse": true_all["h8_nmse"]["mean"],
        "pred_norm_mean": true_all["pred_norm_mean"],
        "pred_norm_std": true_all["pred_norm_std"],
        "target_norm_mean": true_all["target_norm_mean"],
        "target_norm_std": true_all["target_norm_std"],
    }
    for mode, key in [
        ("zero_actions", "zero_action_nmse"),
        ("shuffled_action", "shuffled_action_nmse"),
        ("repeat_first_action", "repeat_first_action_nmse"),
        ("noisy_action", "noisy_action_nmse"),
    ]:
        if mode in subset_metrics:
            value = subset_metrics[mode]["all"]["h8_nmse"]["mean"]
            summary[key] = value
            gap_key = key.replace("_nmse", "").replace("_action", "")
            if mode == "zero_actions":
                summary["action_gap_zero"] = value - summary["true_action_nmse"]
            elif mode == "shuffled_action":
                summary["action_gap_shuffle"] = value - summary["true_action_nmse"]
            elif mode == "repeat_first_action":
                summary["action_gap_repeat"] = value - summary["true_action_nmse"]
            elif mode == "noisy_action":
                summary["action_gap_noise"] = value - summary["true_action_nmse"]
    return summary


def init_per_patch(horizon: int) -> dict[str, np.ndarray]:
    return {
        "mse_sum": np.zeros((horizon, 16, 16), dtype=np.float64),
        "energy_sum": np.zeros((horizon, 16, 16), dtype=np.float64),
        "pred_norm_sum": np.zeros((horizon, 16, 16), dtype=np.float64),
        "target_norm_sum": np.zeros((horizon, 16, 16), dtype=np.float64),
        "count": np.zeros((horizon, 16, 16), dtype=np.float64),
        "channel_mse_sum": np.zeros(384, dtype=np.float64),
        "channel_count": 0.0,
    }


def update_per_patch(acc: dict[str, np.ndarray], pred: torch.Tensor, target: torch.Tensor) -> None:
    diff2 = (pred - target).square()
    mse_patch = diff2.mean(dim=2).detach().cpu().numpy()
    energy_patch = target.square().mean(dim=2).detach().cpu().numpy()
    pred_norm = torch.linalg.vector_norm(pred, dim=2).detach().cpu().numpy()
    target_norm = torch.linalg.vector_norm(target, dim=2).detach().cpu().numpy()
    acc["mse_sum"] += mse_patch.sum(axis=0)
    acc["energy_sum"] += energy_patch.sum(axis=0)
    acc["pred_norm_sum"] += pred_norm.sum(axis=0)
    acc["target_norm_sum"] += target_norm.sum(axis=0)
    acc["count"] += pred.shape[0]
    acc["channel_mse_sum"] += diff2.mean(dim=(0, 1, 3, 4)).detach().cpu().numpy()
    acc["channel_count"] += 1.0


def finalize_per_patch(acc: dict[str, np.ndarray]) -> dict[str, Any]:
    count = np.maximum(acc["count"], 1.0)
    mse = acc["mse_sum"] / count
    energy = acc["energy_sum"] / count
    patch_nmse = mse / np.maximum(energy, EPS)
    pred_norm = acc["pred_norm_sum"] / count
    target_norm = acc["target_norm_sum"] / count
    norm_ratio = pred_norm / np.maximum(target_norm, EPS)
    channel_mse = acc["channel_mse_sum"] / max(acc["channel_count"], 1.0)
    top_idx = np.argsort(channel_mse)[::-1][:20]
    return {
        "per_patch_nmse": patch_nmse.astype(np.float32).tolist(),
        "per_patch_norm_ratio": norm_ratio.astype(np.float32).tolist(),
        "per_channel_mse_topk": [{"channel": int(idx), "mse": float(channel_mse[idx])} for idx in top_idx],
    }


def save_heatmap_outputs(out_dir: Path, per_patch: dict[str, Any]) -> None:
    heatmap_dir = out_dir / "heatmaps"
    heatmap_dir.mkdir(parents=True, exist_ok=True)
    nmse = np.asarray(per_patch["per_patch_nmse"], dtype=np.float32)
    norm_ratio = np.asarray(per_patch["per_patch_norm_ratio"], dtype=np.float32)
    np.save(heatmap_dir / "per_patch_nmse.npy", nmse)
    np.save(heatmap_dir / "per_patch_norm_ratio.npy", norm_ratio)
    with (heatmap_dir / "per_channel_mse_topk.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["channel", "mse"])
        writer.writeheader()
        writer.writerows(per_patch["per_channel_mse_topk"])
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover - optional plotting dependency
        (heatmap_dir / "plot_error.txt").write_text(f"matplotlib unavailable: {exc}\n", encoding="utf-8")
        return
    for name, array in [
        ("per_patch_nmse_h1.png", nmse[0]),
        ("per_patch_nmse_h4.png", nmse[min(3, nmse.shape[0] - 1)]),
        ("per_patch_nmse_h8.png", nmse[-1]),
        ("per_patch_nmse_path.png", nmse.mean(axis=0)),
        ("per_patch_norm_ratio_h8.png", norm_ratio[-1]),
    ]:
        plt.figure(figsize=(5, 4))
        plt.imshow(array, cmap="viridis")
        plt.colorbar()
        plt.tight_layout()
        plt.savefig(heatmap_dir / name, dpi=160)
        plt.close()


def benchmark_latency(record: BackboneRecord, dataset: CachedLatentWindowDataset, args: argparse.Namespace, device: str) -> dict[str, float]:
    if len(dataset) == 0:
        return {"latency_ms_per_sample": float("nan")}
    sample_count = min(args.batch_size, len(dataset))
    batch = [dataset[index] for index in range(sample_count)]
    z_t = torch.stack([item["z_t"] for item in batch]).to(device=device, dtype=torch.float32)
    raw = torch.stack([item["actions"] for item in batch]).to(device=device, dtype=torch.float32)
    actions = prepare_actions(record, raw, args.horizon)
    for _ in range(args.latency_warmup_iters):
        _ = record.model.rollout(z_t, actions)
        synchronize(device)
    times = []
    for _ in range(args.latency_timed_iters):
        start = time.perf_counter()
        _ = record.model.rollout(z_t, actions)
        synchronize(device)
        times.append((time.perf_counter() - start) * 1000.0 / sample_count)
    return {
        "latency_ms_per_sample": float(np.median(times)),
        "latency_mean_ms_per_sample": float(np.mean(times)),
        "latency_p95_ms_per_sample": float(np.percentile(times, 95)),
    }


def synchronize(device: str) -> None:
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps" and hasattr(torch, "mps"):
        torch.mps.synchronize()


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def write_metrics_csv(path: Path, metrics: dict[str, Any]) -> None:
    summary = metrics["summary"]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=sorted(summary))
        writer.writeheader()
        writer.writerow(summary)


if __name__ == "__main__":
    main()
