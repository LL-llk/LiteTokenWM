#!/usr/bin/env python3
"""Train and evaluate AWR-WM ActionCond-v1 A0-split on H8 latents."""

from __future__ import annotations

import argparse
import copy
from dataclasses import dataclass
import json
from pathlib import Path
import random
import resource
import statistics
import sys
import time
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
    ACTIONCOND_V1_FEATURE_NAMES,
    ActionAffineWarpResidualActionCondV1A0Split,
    ActionNormalizer,
    count_parameters,
    build_actioncond_v1_features,
)
from recon_latents.io import read_json, write_json  # noqa: E402
from latent_window_utils import CachedLatentWindowDataset  # noqa: E402
from run_latent_warp_diagnostic import VariantSpec, build_model  # noqa: E402


E1_CHECKPOINT = Path("checkpoints/recon_awr_wm_stable/E1_mixed_h4_h8/best.pt")
CURRENT_BEST_CHECKPOINT = Path("checkpoints/recon_latent_warp_rollout_loss/action_affine_warp_residual_full_lambda_0_5/best.pt")
VARIANT_NAME = "action_affine_warp_residual_actioncond_v1_a0_split"
ACTION_MODES = [
    "true_actions",
    "zero_actions",
    "shuffled_actions_within_batch",
    "reversed_action_sequence",
    "repeat_first_action",
    "gaussian_noisy_actions_0_5x",
    "gaussian_noisy_actions_1_0x",
]
COUNTERFACTUAL_MODES = [mode for mode in ACTION_MODES if mode != "true_actions"]
SUBSETS = [
    "all",
    "turning",
    "strongest",
    "high_delta",
    "top_20_reverse_endpoint_se2_gap",
    "top_20_reverse_path_se2_gap",
    "top_20_reverse_endpoint_translation_gap",
    "top_20_reverse_path_translation_gap",
]
GEOMETRY_KEYS = ["endpoint_se2_gap", "path_se2_gap", "endpoint_translation_gap", "path_translation_gap"]
PARAM_NAMES = ["rotation", "log_scale", "tx", "ty"]


@dataclass(frozen=True)
class ModelRecord:
    name: str
    model: torch.nn.Module
    kind: str
    normalizer: ActionNormalizer
    checkpoint_path: str
    parameter_count: int
    hidden_dim: int
    metadata: dict[str, Any]


def main() -> None:
    args = parse_args()
    if args.horizon != 8:
        raise ValueError(f"ActionCond-v1 A0-split is H8-only; got --horizon {args.horizon}")
    set_seed(args.seed)
    train_device = choose_device(args.train_device)
    eval_device = choose_device(args.eval_device)
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    args.report_path.parent.mkdir(parents=True, exist_ok=True)

    train_ds = CachedLatentWindowDataset(args.latent_root, "train", args.history_len, args.horizon)
    val_ds = CachedLatentWindowDataset(args.latent_root, "val", args.history_len, args.horizon)
    test_ds = CachedLatentWindowDataset(args.latent_root, "test", args.history_len, args.horizon)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    test_loader = DataLoader(test_ds, batch_size=args.eval_batch_size, shuffle=False, num_workers=args.num_workers)

    e1_cpu = load_e1_record(args.e1_checkpoint, "cpu")
    feature_normalizer, feature_report = fit_actioncond_feature_normalizer(args.latent_root, train_ds, e1_cpu.normalizer)
    trained = train_a0_split(train_loader, val_loader, feature_normalizer, e1_cpu.hidden_dim, feature_report, args, train_device)

    e1_record = load_e1_record(args.e1_checkpoint, eval_device)
    a0_record = load_a0_record(Path(trained["checkpoint_path"]), eval_device)
    context = build_eval_context(test_ds, args)
    records = {"E1_mixed_h4_h8": e1_record, "A0_split": a0_record}
    evals = {
        name: evaluate_record(record, test_loader, context, e1_record.normalizer.std, args, eval_device)
        for name, record in records.items()
    }
    for name, record in records.items():
        evals[name]["warp_parameter_stats"] = collect_warp_parameter_stats(record, test_loader, args, eval_device)
        evals[name]["latency_h8"] = benchmark_h8_latency(record, test_ds, e1_record.normalizer.std, args, eval_device)
    report = {
        "latent_root": str(args.latent_root),
        "scope": "H8 action-conditioned latent world model only",
        "train_device": train_device,
        "eval_device": eval_device,
        "history_len": args.history_len,
        "horizon": args.horizon,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "seed": args.seed,
        "e1_checkpoint": str(args.e1_checkpoint),
        "a0_checkpoint": trained["checkpoint_path"],
        "feature_builder": {
            "feature_names": list(ACTIONCOND_V1_FEATURE_NAMES),
            "action_feature_dim": len(ACTIONCOND_V1_FEATURE_NAMES),
            "warp_action_dim": 3,
            "film_action_dim": len(ACTIONCOND_V1_FEATURE_NAMES),
            "note": "SE(2) cumulative pose is computed from raw unnormalized actions before 9D feature normalization.",
        },
        "feature_normalizer": feature_report,
        "training": trained["summary"],
        "eval_context": context["summary"],
        "models": evals,
        "decision": make_decision(evals, args),
    }
    write_json(args.report_path, report)
    args.markdown_path.write_text(render_markdown(report), encoding="utf-8")
    print_summary(report, args.report_path, args.markdown_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--latent-root", type=Path, default=Path("data/processed/recon_dinov2_vits14_224"))
    parser.add_argument("--e1-checkpoint", type=Path, default=E1_CHECKPOINT)
    parser.add_argument("--current-best-checkpoint", type=Path, default=CURRENT_BEST_CHECKPOINT)
    parser.add_argument("--history-len", type=int, default=1)
    parser.add_argument("--horizon", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--train-device", choices=["auto", "cpu", "mps", "cuda"], default="cpu")
    parser.add_argument("--eval-device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    parser.add_argument("--lambda-h4", type=float, default=0.5)
    parser.add_argument("--lambda-h8", type=float, default=0.25)
    parser.add_argument("--latency-warmup-iters", type=int, default=5)
    parser.add_argument("--latency-timed-iters", type=int, default=30)
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints/recon_awr_wm_actioncond_v1/a0_split"))
    parser.add_argument("--report-path", type=Path, default=Path("reports/recon_dinov2/awr_wm_actioncond_v1_a0_split_report.json"))
    parser.add_argument("--markdown-path", type=Path, default=Path("reports/recon_dinov2/awr_wm_actioncond_v1_a0_split_report.md"))
    return parser.parse_args()


def choose_device(requested: str) -> str:
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def fit_actioncond_feature_normalizer(
    latent_root: Path,
    train_ds: CachedLatentWindowDataset,
    reference_normalizer: ActionNormalizer,
) -> tuple[ActionNormalizer, dict[str, Any]]:
    rows = []
    loader = DataLoader(train_ds, batch_size=128, shuffle=False, num_workers=0)
    for batch in loader:
        features = build_actioncond_v1_features(batch["actions"].numpy(), horizon=8)
        rows.append(features.reshape(-1, features.shape[-1]))
    all_features = np.concatenate(rows, axis=0).astype(np.float32)
    normalizer = ActionNormalizer.fit(all_features, clip=False)
    original_stats = fit_original_full_action_stats(latent_root)
    first3_delta = {
        "mean_abs_diff": np.abs(normalizer.mean[:3] - original_stats.mean).astype(np.float64).tolist(),
        "std_abs_diff": np.abs(normalizer.std[:3] - original_stats.std).astype(np.float64).tolist(),
        "max_mean_abs_diff": float(np.max(np.abs(normalizer.mean[:3] - original_stats.mean))),
        "max_std_abs_diff": float(np.max(np.abs(normalizer.std[:3] - original_stats.std))),
        "reference_checkpoint_mean_abs_diff": np.abs(normalizer.mean[:3] - reference_normalizer.mean).astype(np.float64).tolist(),
        "reference_checkpoint_std_abs_diff": np.abs(normalizer.std[:3] - reference_normalizer.std).astype(np.float64).tolist(),
    }
    return normalizer, {
        "feature_names": list(ACTIONCOND_V1_FEATURE_NAMES),
        "action_feature_dim": int(all_features.shape[1]),
        "fit_split": "train",
        "num_feature_rows": int(all_features.shape[0]),
        "mean": normalizer.mean.tolist(),
        "std": normalizer.std.tolist(),
        "clip_low": normalizer.clip_low,
        "clip_high": normalizer.clip_high,
        "original_full_action_train_mean": original_stats.mean.tolist(),
        "original_full_action_train_std": original_stats.std.tolist(),
        "reference_e1_normalizer_mean": reference_normalizer.mean.tolist(),
        "reference_e1_normalizer_std": reference_normalizer.std.tolist(),
        "first3_stats_check": first3_delta,
        "first3_feature_names": list(ACTIONCOND_V1_FEATURE_NAMES[:3]),
    }


def fit_original_full_action_stats(latent_root: Path) -> ActionNormalizer:
    metadata = read_json(latent_root / "metadata.json")
    splits = read_json(latent_root / "splits.json")
    train_ids = set(splits["train"])
    rows = []
    for traj in metadata["trajectories"]:
        if traj["trajectory_id"] not in train_ids:
            continue
        with np.load(latent_root / "shards" / traj["shard_file"], allow_pickle=False) as shard:
            rows.append(shard["actions_continuous"].astype(np.float32))
    return ActionNormalizer.fit(np.concatenate(rows, axis=0), clip=False)


def train_a0_split(
    train_loader: DataLoader,
    val_loader: DataLoader,
    normalizer: ActionNormalizer,
    hidden_dim: int,
    feature_report: dict[str, Any],
    args: argparse.Namespace,
    device: str,
) -> dict[str, Any]:
    set_seed(args.seed)
    model = ActionAffineWarpResidualActionCondV1A0Split(hidden_dim=hidden_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    best_state = None
    best_val_score = float("inf")
    history = []
    start = time.perf_counter()
    print(f"training A0_split on {device}")
    for epoch in range(1, args.epochs + 1):
        train_metrics = train_epoch(model, train_loader, normalizer, args, device, optimizer)
        val_metrics = evaluate_quick(model, val_loader, normalizer, device)
        val_score = val_metrics["h4_cumulative_nmse"] + val_metrics["h8_cumulative_nmse"]
        row = {
            "epoch": epoch,
            "train": train_metrics,
            "val": val_metrics,
            "val_score_h4_plus_h8": val_score,
            "elapsed_sec": time.perf_counter() - start,
        }
        history.append(row)
        print(
            f"A0_split epoch {epoch:03d} "
            f"loss={train_metrics['loss']:.6f} "
            f"valH4={val_metrics['h4_cumulative_nmse']:.6f}/{val_metrics['h4_final_nmse']:.6f} "
            f"valH8={val_metrics['h8_cumulative_nmse']:.6f}/{val_metrics['h8_final_nmse']:.6f}"
        )
        if val_score < best_val_score:
            best_val_score = val_score
            best_state = copy.deepcopy(model.state_dict())
    if best_state is None:
        raise RuntimeError("no best A0-split state captured")
    checkpoint = {
        "model_state": best_state,
        "model_config": {
            "variant": VARIANT_NAME,
            "model": VARIANT_NAME,
            "hidden_dim": hidden_dim,
            "warp_action_dim": 3,
            "film_action_dim": len(ACTIONCOND_V1_FEATURE_NAMES),
            "action_feature_dim": len(ACTIONCOND_V1_FEATURE_NAMES),
            "action_feature_names": list(ACTIONCOND_V1_FEATURE_NAMES),
        },
        "action_feature_normalizer": normalizer.state_dict(),
        "action_feature_normalizer_report": feature_report,
        "variant": VARIANT_NAME,
        "run_name": "a0_split",
        "history": history,
        "best_val_score_h4_plus_h8": best_val_score,
        "train_objective": "L_1step + 0.5 * L_H4_path + 0.25 * L_H8_path, each step loss = NMSE + cosine_distance",
    }
    path = args.checkpoint_dir / "best.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, path)
    return {
        "checkpoint_path": str(path),
        "summary": {
            "checkpoint_path": str(path),
            "parameter_count": count_parameters(model),
            "training_time_sec": time.perf_counter() - start,
            "best_val_score_h4_plus_h8": best_val_score,
            "history": history,
        },
    }


def train_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    normalizer: ActionNormalizer,
    args: argparse.Namespace,
    device: str,
    optimizer: torch.optim.Optimizer,
) -> dict[str, float]:
    model.train()
    totals = RunningTotals()
    for batch in loader:
        z_t, actions, target = prepare_a0_batch(batch, normalizer, device)
        pred = model.rollout(z_t, actions)
        losses = rollout_losses(pred, target)
        sample_loss = losses["step_loss"][:, 0] + args.lambda_h4 * losses["step_loss"][:, :4].mean(dim=1) + args.lambda_h8 * losses["step_loss"].mean(dim=1)
        loss = sample_loss.mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        totals.update(
            {
                "loss": loss.detach(),
                "one_step_nmse": losses["step_nmse"][:, 0].mean().detach(),
                "h4_nmse": losses["step_nmse"][:, :4].mean().detach(),
                "h8_nmse": losses["step_nmse"].mean().detach(),
            },
            len(z_t),
        )
    return totals.compute()


@torch.no_grad()
def evaluate_quick(model: torch.nn.Module, loader: DataLoader, normalizer: ActionNormalizer, device: str) -> dict[str, float]:
    model.eval()
    rows = []
    for batch in loader:
        z_t, actions, target = prepare_a0_batch(batch, normalizer, device)
        pred = model.rollout(z_t, actions)
        losses = rollout_losses(pred, target)
        rows.append(
            torch.stack(
                [
                    losses["step_nmse"][:, :4].mean(dim=1),
                    losses["step_nmse"][:, 3],
                    losses["step_nmse"].mean(dim=1),
                    losses["step_nmse"][:, -1],
                    losses["step_cosine"].mean(dim=1),
                ],
                dim=1,
            ).cpu()
        )
    merged = torch.cat(rows, dim=0).numpy()
    return {
        "h4_cumulative_nmse": float(merged[:, 0].mean()),
        "h4_final_nmse": float(merged[:, 1].mean()),
        "h8_cumulative_nmse": float(merged[:, 2].mean()),
        "h8_final_nmse": float(merged[:, 3].mean()),
        "h8_cumulative_cosine": float(merged[:, 4].mean()),
    }


def prepare_a0_batch(
    batch: dict[str, Any],
    normalizer: ActionNormalizer,
    device: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    z_t = batch["z_t"].to(device=device, dtype=torch.float32)
    target = batch["z_future"].to(device=device, dtype=torch.float32)
    raw_actions = batch["actions"].to(device=device, dtype=torch.float32)
    features = build_actioncond_v1_features(raw_actions, horizon=8, validate=False)
    actions = normalizer.transform(features)
    return z_t, actions, target


def rollout_losses(pred: torch.Tensor, target: torch.Tensor) -> dict[str, torch.Tensor]:
    mse = (pred - target).square().mean(dim=(2, 3, 4))
    denom = target.square().mean(dim=(2, 3, 4)).clamp_min(1e-8)
    nmse = mse / denom
    cosine = 1.0 - F.cosine_similarity(pred.flatten(2), target.flatten(2), dim=2)
    return {"step_nmse": nmse, "step_cosine": cosine, "step_loss": nmse + cosine}


def load_e1_record(path: Path, device: str) -> ModelRecord:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    cfg = checkpoint["model_config"]
    spec = VariantSpec(cfg["variant"], cfg["model"], cfg["action_preset"])
    model = build_model(spec, int(cfg["hidden_dim"])).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    normalizer = ActionNormalizer.from_state_dict(checkpoint["action_normalizer"])
    return ModelRecord(
        name="E1_mixed_h4_h8",
        model=model,
        kind="e1",
        normalizer=normalizer,
        checkpoint_path=str(path),
        parameter_count=count_parameters(model),
        hidden_dim=int(cfg["hidden_dim"]),
        metadata={"model_config": cfg},
    )


def load_a0_record(path: Path, device: str) -> ModelRecord:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    cfg = checkpoint["model_config"]
    model = ActionAffineWarpResidualActionCondV1A0Split(
        hidden_dim=int(cfg["hidden_dim"]),
        warp_action_dim=int(cfg["warp_action_dim"]),
        film_action_dim=int(cfg["film_action_dim"]),
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    normalizer = ActionNormalizer.from_state_dict(checkpoint["action_feature_normalizer"])
    return ModelRecord(
        name="A0_split",
        model=model,
        kind="a0",
        normalizer=normalizer,
        checkpoint_path=str(path),
        parameter_count=count_parameters(model),
        hidden_dim=int(cfg["hidden_dim"]),
        metadata={"model_config": cfg, "normalizer_report": checkpoint["action_feature_normalizer_report"]},
    )


def build_eval_context(dataset: CachedLatentWindowDataset, args: argparse.Namespace) -> dict[str, Any]:
    loader = DataLoader(dataset, batch_size=args.eval_batch_size, shuffle=False, num_workers=args.num_workers)
    raw_rows = []
    final_delta_rows = []
    for batch in loader:
        raw_rows.append(batch["actions"].numpy().astype(np.float32))
        z_t = batch["z_t"].float()
        target = batch["z_future"][:, -1].float()
        final_delta_rows.append(torch.linalg.vector_norm((target - z_t).flatten(1), dim=1).numpy())
    raw_actions = np.concatenate(raw_rows, axis=0)
    final_delta = np.concatenate(final_delta_rows, axis=0)
    reverse_geometry = reversed_geometry_gaps(raw_actions)
    thresholds = {
        "turning_abs_dyaw_p75": float(np.quantile(np.max(np.abs(raw_actions[:, :, 2]), axis=1), 0.75)),
        "strongest_abs_dyaw_p90": float(np.quantile(np.max(np.abs(raw_actions[:, :, 2]), axis=1), 0.90)),
        "high_delta_median": float(np.median(final_delta)),
        "top_20_reverse_endpoint_se2_gap": float(np.quantile(reverse_geometry["endpoint_se2_gap"], 0.80)),
        "top_20_reverse_path_se2_gap": float(np.quantile(reverse_geometry["path_se2_gap"], 0.80)),
        "top_20_reverse_endpoint_translation_gap": float(np.quantile(reverse_geometry["endpoint_translation_gap"], 0.80)),
        "top_20_reverse_path_translation_gap": float(np.quantile(reverse_geometry["path_translation_gap"], 0.80)),
    }
    masks = {
        "all": np.ones(len(raw_actions), dtype=bool),
        "turning": np.max(np.abs(raw_actions[:, :, 2]), axis=1) >= thresholds["turning_abs_dyaw_p75"],
        "strongest": np.max(np.abs(raw_actions[:, :, 2]), axis=1) >= thresholds["strongest_abs_dyaw_p90"],
        "high_delta": final_delta >= thresholds["high_delta_median"],
        "top_20_reverse_endpoint_se2_gap": reverse_geometry["endpoint_se2_gap"] >= thresholds["top_20_reverse_endpoint_se2_gap"],
        "top_20_reverse_path_se2_gap": reverse_geometry["path_se2_gap"] >= thresholds["top_20_reverse_path_se2_gap"],
        "top_20_reverse_endpoint_translation_gap": reverse_geometry["endpoint_translation_gap"] >= thresholds["top_20_reverse_endpoint_translation_gap"],
        "top_20_reverse_path_translation_gap": reverse_geometry["path_translation_gap"] >= thresholds["top_20_reverse_path_translation_gap"],
    }
    return {
        "raw_actions": raw_actions,
        "final_delta": final_delta,
        "geometry": reverse_geometry,
        "masks": masks,
        "summary": {
            "num_windows": int(len(raw_actions)),
            "thresholds": thresholds,
            "subset_counts": {name: int(mask.sum()) for name, mask in masks.items()},
        },
    }


@torch.no_grad()
def evaluate_record(
    record: ModelRecord,
    loader: DataLoader,
    context: dict[str, Any],
    noise_std: np.ndarray,
    args: argparse.Namespace,
    device: str,
) -> dict[str, Any]:
    mode_rows = {mode: [] for mode in ACTION_MODES}
    finite = True
    for batch in loader:
        z_t = batch["z_t"].to(device=device, dtype=torch.float32)
        target = batch["z_future"].to(device=device, dtype=torch.float32)
        raw_actions = batch["actions"].to(device=device, dtype=torch.float32)
        rng = np.random.default_rng(args.seed)
        for mode in ACTION_MODES:
            raw_mode = transform_raw_actions(raw_actions, mode, noise_std, rng)
            actions = prepare_record_actions(record, raw_mode)
            pred = record.model.rollout(z_t, actions)
            finite = finite and bool(torch.isfinite(pred).all())
            mode_rows[mode].append(window_metrics(pred, target, z_t))
    mode_arrays = {mode: concatenate_metric_rows(rows) for mode, rows in mode_rows.items()}
    subset_summaries = {
        mode: {subset: summarize_mode_subset(arrays, mask) for subset, mask in context["masks"].items()}
        for mode, arrays in mode_arrays.items()
    }
    gaps = action_gap_summaries(mode_arrays, context["masks"])
    correlations = geometry_correlations(context["geometry"], mode_arrays)
    return {
        "checkpoint_path": record.checkpoint_path,
        "kind": record.kind,
        "parameter_count": int(record.parameter_count),
        "metadata": record.metadata,
        "modes": subset_summaries,
        "action_gaps": gaps,
        "geometry_correlations": correlations,
        "finite_prediction_check": bool(finite),
    }


def prepare_record_actions(record: ModelRecord, raw_actions: torch.Tensor) -> torch.Tensor:
    if record.kind == "e1":
        return record.normalizer.transform(raw_actions)
    if record.kind == "a0":
        return record.normalizer.transform(build_actioncond_v1_features(raw_actions, horizon=8, validate=False))
    raise ValueError(f"unknown record kind: {record.kind}")


def transform_raw_actions(
    raw_actions: torch.Tensor,
    mode: str,
    noise_std: np.ndarray,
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
    scale = parse_noise_mode(mode)
    if scale is not None:
        std = torch.as_tensor(noise_std, device=raw_actions.device, dtype=raw_actions.dtype)
        noise_np = rng.normal(0.0, scale, size=tuple(raw_actions.shape)).astype(np.float32)
        noise = torch.from_numpy(noise_np).to(device=raw_actions.device, dtype=raw_actions.dtype)
        return raw_actions + noise * std[None, None, :]
    raise ValueError(f"unknown action mode: {mode}")


def parse_noise_mode(mode: str) -> float | None:
    prefix = "gaussian_noisy_actions_"
    suffix = "x"
    if not (mode.startswith(prefix) and mode.endswith(suffix)):
        return None
    return float(mode[len(prefix) : -len(suffix)].replace("_", "."))


def window_metrics(pred: torch.Tensor, target: torch.Tensor, z_t: torch.Tensor) -> dict[str, np.ndarray]:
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
    delta_cosine = 1.0 - F.cosine_similarity(pred_delta.flatten(2), target_delta.flatten(2), dim=2)
    return {
        "stepwise_nmse": nmse.detach().cpu().numpy(),
        "stepwise_cosine": cosine.detach().cpu().numpy(),
        "stepwise_norm_ratio": (pred_norm / target_norm).detach().cpu().numpy(),
        "delta_stepwise_cosine": delta_cosine.detach().cpu().numpy(),
    }


def concatenate_metric_rows(rows: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    return {key: np.concatenate([row[key] for row in rows], axis=0) for key in rows[0]}


def summarize_mode_subset(arrays: dict[str, np.ndarray], mask: np.ndarray) -> dict[str, Any]:
    return {
        "count": int(mask.sum()),
        "stepwise_nmse": step_stats(arrays["stepwise_nmse"][mask]),
        "stepwise_cosine": step_stats(arrays["stepwise_cosine"][mask]),
        "stepwise_norm_ratio": step_stats(arrays["stepwise_norm_ratio"][mask]),
        "delta_stepwise_cosine": step_stats(arrays["delta_stepwise_cosine"][mask]),
        "h8_final_nmse": stats(arrays["stepwise_nmse"][mask, -1]),
        "h8_final_cosine": stats(arrays["stepwise_cosine"][mask, -1]),
        "path_nmse": stats(arrays["stepwise_nmse"][mask].mean(axis=1)),
        "path_cosine": stats(arrays["stepwise_cosine"][mask].mean(axis=1)),
        "path_delta_cosine": stats(arrays["delta_stepwise_cosine"][mask].mean(axis=1)),
    }


def action_gap_summaries(mode_arrays: dict[str, dict[str, np.ndarray]], masks: dict[str, np.ndarray]) -> dict[str, Any]:
    true = mode_arrays["true_actions"]
    out = {}
    for mode in COUNTERFACTUAL_MODES:
        payload = {}
        for subset, mask in masks.items():
            payload[subset] = {
                "h8_final_nmse": stats(mode_arrays[mode]["stepwise_nmse"][mask, -1] - true["stepwise_nmse"][mask, -1]),
                "path_nmse": stats(mode_arrays[mode]["stepwise_nmse"][mask].mean(axis=1) - true["stepwise_nmse"][mask].mean(axis=1)),
                "path_delta_cosine": stats(
                    mode_arrays[mode]["delta_stepwise_cosine"][mask].mean(axis=1)
                    - true["delta_stepwise_cosine"][mask].mean(axis=1)
                ),
            }
        out[mode] = payload
    return out


def geometry_correlations(geometry: dict[str, np.ndarray], mode_arrays: dict[str, dict[str, np.ndarray]]) -> dict[str, dict[str, float | None]]:
    true = mode_arrays["true_actions"]
    reverse = mode_arrays["reversed_action_sequence"]
    h8_gap = reverse["stepwise_nmse"][:, -1] - true["stepwise_nmse"][:, -1]
    path_gap = reverse["stepwise_nmse"].mean(axis=1) - true["stepwise_nmse"].mean(axis=1)
    return {
        key: {
            "h8_latent_reverse_gap": pearson_corr(geometry[key], h8_gap),
            "path_latent_reverse_gap": pearson_corr(geometry[key], path_gap),
        }
        for key in GEOMETRY_KEYS
    }


@torch.no_grad()
def collect_warp_parameter_stats(record: ModelRecord, loader: DataLoader, args: argparse.Namespace, device: str) -> dict[str, Any]:
    rows = []
    finite = True
    for batch in loader:
        current = batch["z_t"].to(device=device, dtype=torch.float32)
        raw_actions = batch["actions"].to(device=device, dtype=torch.float32)
        actions = prepare_record_actions(record, raw_actions)
        for step in range(args.horizon):
            details = record.model.forward_with_diagnostics(current, actions[:, step])
            params = details["params"]
            finite = finite and bool(torch.isfinite(params).all())
            rows.append(params.detach().cpu().numpy())
            current = details["pred"]
    params = np.concatenate(rows, axis=0)
    bounds = np.asarray([record.model.rotation_bound, record.model.log_scale_bound, record.model.translation_bound, record.model.translation_bound])
    return {
        "finite": bool(finite),
        "bounds": dict(zip(PARAM_NAMES, bounds.tolist(), strict=True)),
        "per_param": {
            name: {
                **stats(params[:, index]),
                "max_abs": float(np.max(np.abs(params[:, index]))),
                "saturation_fraction_abs_ge_95pct_bound": float(np.mean(np.abs(params[:, index]) >= 0.95 * bounds[index])),
            }
            for index, name in enumerate(PARAM_NAMES)
        },
        "any_saturation_fraction": float(np.mean(np.abs(params) >= 0.95 * bounds[None, :])),
    }


def benchmark_h8_latency(
    record: ModelRecord,
    dataset: CachedLatentWindowDataset,
    noise_std: np.ndarray,
    args: argparse.Namespace,
    device: str,
) -> dict[str, Any]:
    if device == "mps" and not torch.backends.mps.is_available():
        return {"available": False, "error": "mps unavailable"}
    torch_device = torch.device(device)
    sample_count = min(args.eval_batch_size, len(dataset))
    samples = [dataset[index] for index in range(sample_count)]
    z = torch.stack([sample["z_t"] for sample in samples], dim=0).to(device=torch_device, dtype=torch.float32)
    raw = torch.stack([sample["actions"] for sample in samples], dim=0).to(device=torch_device, dtype=torch.float32)

    def call() -> torch.Tensor:
        actions = prepare_record_actions(record, raw)
        return record.model.rollout(z, actions)

    with torch.inference_mode():
        for _ in range(args.latency_warmup_iters):
            _ = call()
        synchronize(torch_device)
        timings = []
        for _ in range(args.latency_timed_iters):
            start = time.perf_counter()
            _ = call()
            synchronize(torch_device)
            timings.append((time.perf_counter() - start) * 1000.0)
    payload: dict[str, Any] = {
        "available": True,
        "device": device,
        "batch_size": sample_count,
        "horizon": 8,
        "mean_ms": float(statistics.mean(timings)),
        "median_ms": float(statistics.median(timings)),
        "p90_ms": float(np.quantile(np.asarray(timings), 0.90)),
        "max_rss_mb": max_rss_mb(),
    }
    if device == "mps":
        try:
            payload["mps_current_allocated_mb"] = float(torch.mps.current_allocated_memory() / (1024.0 * 1024.0))
        except Exception:
            payload["mps_current_allocated_mb"] = None
    return payload


def max_rss_mb() -> float:
    rss = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if sys.platform == "darwin":
        return rss / (1024.0 * 1024.0)
    return rss / 1024.0


def synchronize(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def reversed_geometry_gaps(raw_actions: np.ndarray) -> dict[str, np.ndarray]:
    true = integrate_se2_np(raw_actions)
    reverse = integrate_se2_np(raw_actions[:, ::-1].copy())
    xy_gap = np.linalg.norm(reverse[:, :, :2] - true[:, :, :2], axis=2)
    yaw_gap = np.abs(np.arctan2(np.sin(reverse[:, :, 2] - true[:, :, 2]), np.cos(reverse[:, :, 2] - true[:, :, 2])))
    se2_gap = np.sqrt(xy_gap**2 + yaw_gap**2)
    return {
        "endpoint_translation_gap": xy_gap[:, -1],
        "path_translation_gap": xy_gap.mean(axis=1),
        "endpoint_yaw_gap": yaw_gap[:, -1],
        "path_yaw_gap": yaw_gap.mean(axis=1),
        "endpoint_se2_gap": se2_gap[:, -1],
        "path_se2_gap": se2_gap.mean(axis=1),
    }


def integrate_se2_np(actions: np.ndarray) -> np.ndarray:
    batch, horizon, _ = actions.shape
    poses = np.empty((batch, horizon, 3), dtype=np.float32)
    x = np.zeros(batch, dtype=np.float32)
    y = np.zeros(batch, dtype=np.float32)
    yaw = np.zeros(batch, dtype=np.float32)
    for step in range(horizon):
        dx = actions[:, step, 0]
        dy = actions[:, step, 1]
        dyaw = actions[:, step, 2]
        cos_yaw = np.cos(yaw)
        sin_yaw = np.sin(yaw)
        x = x + dx * cos_yaw - dy * sin_yaw
        y = y + dx * sin_yaw + dy * cos_yaw
        yaw = yaw + dyaw
        poses[:, step, 0] = x
        poses[:, step, 1] = y
        poses[:, step, 2] = yaw
    return poses


def make_decision(evals: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    e1 = evals["E1_mixed_h4_h8"]
    a0 = evals["A0_split"]
    e1_true = e1["modes"]["true_actions"]["all"]
    a0_true = a0["modes"]["true_actions"]["all"]
    h8_rel = relative_delta(a0_true["h8_final_nmse"]["mean"], e1_true["h8_final_nmse"]["mean"])
    h1_rel = relative_delta(a0_true["stepwise_nmse"]["mean"][0], e1_true["stepwise_nmse"]["mean"][0])
    geometry_subsets = [
        "top_20_reverse_endpoint_se2_gap",
        "top_20_reverse_path_se2_gap",
        "top_20_reverse_endpoint_translation_gap",
        "top_20_reverse_path_translation_gap",
    ]
    high_geometry_gaps = {
        subset: a0["action_gaps"]["reversed_action_sequence"][subset]["h8_final_nmse"]["mean"]
        for subset in geometry_subsets
    }
    min_high_geometry_gap = min(high_geometry_gaps.values())
    e1_path = e1["action_gaps"]["reversed_action_sequence"]["all"]["path_nmse"]["mean"]
    a0_path = a0["action_gaps"]["reversed_action_sequence"]["all"]["path_nmse"]["mean"]
    e1_delta = e1["action_gaps"]["reversed_action_sequence"]["all"]["path_delta_cosine"]["mean"]
    a0_delta = a0["action_gaps"]["reversed_action_sequence"]["all"]["path_delta_cosine"]["mean"]
    e1_corr = e1["geometry_correlations"]["endpoint_se2_gap"]["h8_latent_reverse_gap"]
    a0_corr = a0["geometry_correlations"]["endpoint_se2_gap"]["h8_latent_reverse_gap"]
    content_modes = ["zero_actions", "shuffled_actions_within_batch", "repeat_first_action", "gaussian_noisy_actions_0_5x", "gaussian_noisy_actions_1_0x"]
    content_gaps = {mode: a0["action_gaps"][mode]["all"]["h8_final_nmse"]["mean"] for mode in content_modes}
    e1_latency = e1["latency_h8"]["median_ms"]
    a0_latency = a0["latency_h8"]["median_ms"]
    latency_overhead = relative_delta(a0_latency, e1_latency)
    e1_sat = e1["warp_parameter_stats"]["any_saturation_fraction"]
    a0_sat = a0["warp_parameter_stats"]["any_saturation_fraction"]
    warp_stable = bool(
        a0["warp_parameter_stats"]["finite"]
        and a0_sat <= max(e1_sat + 0.01, e1_sat * 1.5 + 1e-8)
    )
    gates = {
        "h8_true_nmse_not_worse_0_5pct": bool(h8_rel <= 0.005),
        "h1_regression_le_1pct": bool(h1_rel <= 0.01),
        "high_geometry_h8_endpoint_reverse_gap_positive": bool(min_high_geometry_gap > 0.0),
        "high_geometry_h8_endpoint_reverse_gap_ge_0_002": bool(min_high_geometry_gap >= 0.002),
        "path_reverse_gap_not_lower_than_e1_by_10pct": bool(a0_path >= e1_path * 0.90),
        "delta_cosine_reverse_gap_not_lower_than_e1_by_10pct": bool(a0_delta >= e1_delta * 0.90),
        "geometry_to_h8_latent_corr_improves": bool(a0_corr is not None and e1_corr is not None and a0_corr > e1_corr),
        "content_gaps_positive": bool(all(value > 0.0 for value in content_gaps.values())),
        "latency_overhead_le_3pct": bool(latency_overhead <= 0.03),
        "finite_predictions": bool(a0["finite_prediction_check"]),
        "warp_params_stable": warp_stable,
    }
    if all(gates.values()):
        decision = "PASS"
    elif (
        gates["h8_true_nmse_not_worse_0_5pct"]
        and gates["h1_regression_le_1pct"]
        and gates["content_gaps_positive"]
        and gates["path_reverse_gap_not_lower_than_e1_by_10pct"]
        and gates["delta_cosine_reverse_gap_not_lower_than_e1_by_10pct"]
        and gates["finite_predictions"]
        and gates["warp_params_stable"]
    ):
        decision = "CONDITIONAL_PASS"
    else:
        decision = "FAIL"
    return {
        "decision": decision,
        "gates": gates,
        "h8_true_nmse_relative_delta": h8_rel,
        "h1_nmse_relative_delta": h1_rel,
        "high_geometry_h8_endpoint_reverse_gaps": high_geometry_gaps,
        "min_high_geometry_h8_endpoint_reverse_gap": min_high_geometry_gap,
        "e1_path_reverse_gap": e1_path,
        "a0_path_reverse_gap": a0_path,
        "e1_delta_cosine_reverse_gap": e1_delta,
        "a0_delta_cosine_reverse_gap": a0_delta,
        "e1_endpoint_se2_to_h8_corr": e1_corr,
        "a0_endpoint_se2_to_h8_corr": a0_corr,
        "content_gaps": content_gaps,
        "latency_overhead_relative": latency_overhead,
        "e1_warp_saturation_fraction": e1_sat,
        "a0_warp_saturation_fraction": a0_sat,
    }


def relative_delta(value: float, reference: float) -> float:
    return (value - reference) / max(abs(reference), 1e-8)


def step_stats(values: np.ndarray) -> dict[str, list[float]]:
    arr = np.asarray(values, dtype=np.float64)
    return {"mean": [float(x) for x in arr.mean(axis=0)], "std": [float(x) for x in arr.std(axis=0)]}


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


def pearson_corr(x: np.ndarray, y: np.ndarray) -> float | None:
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    if len(x_arr) < 2 or len(x_arr) != len(y_arr) or x_arr.std() <= 1e-12 or y_arr.std() <= 1e-12:
        return None
    return float(np.corrcoef(x_arr, y_arr)[0, 1])


class RunningTotals:
    def __init__(self) -> None:
        self.total: dict[str, float] = {}
        self.count = 0

    def update(self, metrics: dict[str, torch.Tensor], n: int) -> None:
        self.count += n
        for key, value in metrics.items():
            self.total[key] = self.total.get(key, 0.0) + float(value.detach().cpu()) * n

    def compute(self) -> dict[str, float]:
        return {key: value / self.count for key, value in self.total.items()}


def render_markdown(report: dict[str, Any]) -> str:
    d = report["decision"]
    e1 = report["models"]["E1_mixed_h4_h8"]
    a0 = report["models"]["A0_split"]
    lines = [
        "# AWR-WM ActionCond-v1 A0-split Report",
        "",
        "Scope: H8 action-conditioned latent world model only. No DINOv2 re-encoding, H12 acceptance gate, planner, ranking, CEM, MPC, goal scoring, A1/A2, or new loss was used.",
        "",
        f"Decision: **{d['decision']}**",
        f"Train device: `{report['train_device']}`; eval device: `{report['eval_device']}`",
        f"A0 checkpoint: `{report['a0_checkpoint']}`",
        "",
        "## ActionCond-v1 Features",
        "",
        f"- Feature names: `{report['feature_builder']['feature_names']}`",
        "- Warp branch input: normalized first three local action features only.",
        "- FiLM/residual branch input: full normalized 9D feature vector.",
        "- Cumulative SE(2) pose is computed from raw actions before feature normalization.",
        "",
        "## Normalizer Check",
        "",
        normalizer_table(report),
        "",
        "## True-Action Stepwise Metrics",
        "",
        stepwise_true_table(report),
        "",
        "## H8 Final NMSE Subsets",
        "",
        h8_subset_table(report),
        "",
        "## Action Gaps",
        "",
        action_gap_table(report),
        "",
        "## Geometry Correlations",
        "",
        correlation_table(report),
        "",
        "## Latency And Params",
        "",
        latency_table(report),
        "",
        "## Warp Parameter Stability",
        "",
        warp_table(report),
        "",
        "## Gates",
        "",
        gates_table(report),
        "",
        "## Interpretation",
        "",
        f"- H8 true-action NMSE relative delta vs E1: `{d['h8_true_nmse_relative_delta'] * 100.0:+.3f}%`.",
        f"- H1 NMSE relative delta vs E1: `{d['h1_nmse_relative_delta'] * 100.0:+.3f}%`.",
        f"- Minimum high-geometry H8 endpoint reverse gap: `{d['min_high_geometry_h8_endpoint_reverse_gap']:+.6f}`.",
        f"- Path reverse gap: E1 `{d['e1_path_reverse_gap']:+.6f}`, A0 `{d['a0_path_reverse_gap']:+.6f}`.",
        f"- Delta cosine reverse gap: E1 `{d['e1_delta_cosine_reverse_gap']:+.6f}`, A0 `{d['a0_delta_cosine_reverse_gap']:+.6f}`.",
        f"- Endpoint SE2 -> H8 latent reverse-gap correlation: E1 `{fmt_optional(d['e1_endpoint_se2_to_h8_corr'])}`, A0 `{fmt_optional(d['a0_endpoint_se2_to_h8_corr'])}`.",
    ]
    return "\n".join(lines) + "\n"


def normalizer_table(report: dict[str, Any]) -> str:
    check = report["feature_normalizer"]["first3_stats_check"]
    lines = [
        "| check | value |",
        "|---|---:|",
        f"| rows used to fit 9D normalizer | {report['feature_normalizer']['num_feature_rows']} |",
        f"| max first3 mean abs diff vs train full-action stats | {check['max_mean_abs_diff']:.8f} |",
        f"| max first3 std abs diff vs train full-action stats | {check['max_std_abs_diff']:.8f} |",
    ]
    return "\n".join(lines)


def stepwise_true_table(report: dict[str, Any]) -> str:
    lines = ["| model | metric | H1 | H2 | H3 | H4 | H5 | H6 | H7 | H8 |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for model_name in ["E1_mixed_h4_h8", "A0_split"]:
        row = report["models"][model_name]["modes"]["true_actions"]["all"]
        for metric_key, label in [("stepwise_nmse", "NMSE"), ("stepwise_cosine", "cosine"), ("stepwise_norm_ratio", "norm ratio")]:
            values = row[metric_key]["mean"]
            lines.append(f"| {model_name} | {label} | " + " | ".join(f"{v:.6f}" for v in values) + " |")
    return "\n".join(lines)


def h8_subset_table(report: dict[str, Any]) -> str:
    lines = ["| model | subset | count | H8 final NMSE |", "|---|---|---:|---:|"]
    for model_name in ["E1_mixed_h4_h8", "A0_split"]:
        true = report["models"][model_name]["modes"]["true_actions"]
        for subset in SUBSETS:
            row = true[subset]
            lines.append(f"| {model_name} | {subset} | {row['count']} | {row['h8_final_nmse']['mean']:.6f} |")
    return "\n".join(lines)


def action_gap_table(report: dict[str, Any]) -> str:
    lines = [
        "| model | mode | subset | H8 endpoint gap | path gap | delta cosine path gap |",
        "|---|---|---|---:|---:|---:|",
    ]
    focus_subsets = ["all", "top_20_reverse_endpoint_se2_gap", "top_20_reverse_path_se2_gap"]
    for model_name in ["E1_mixed_h4_h8", "A0_split"]:
        gaps = report["models"][model_name]["action_gaps"]
        for mode in COUNTERFACTUAL_MODES:
            for subset in focus_subsets:
                row = gaps[mode][subset]
                lines.append(
                    f"| {model_name} | {mode} | {subset} | "
                    f"{row['h8_final_nmse']['mean']:+.6f} | {row['path_nmse']['mean']:+.6f} | "
                    f"{row['path_delta_cosine']['mean']:+.6f} |"
                )
    return "\n".join(lines)


def correlation_table(report: dict[str, Any]) -> str:
    lines = ["| model | geometry gap | corr H8 reverse gap | corr path reverse gap |", "|---|---|---:|---:|"]
    for model_name in ["E1_mixed_h4_h8", "A0_split"]:
        corr = report["models"][model_name]["geometry_correlations"]
        for key in GEOMETRY_KEYS:
            row = corr[key]
            lines.append(
                f"| {model_name} | {key} | {fmt_optional(row['h8_latent_reverse_gap'])} | "
                f"{fmt_optional(row['path_latent_reverse_gap'])} |"
            )
    return "\n".join(lines)


def latency_table(report: dict[str, Any]) -> str:
    lines = ["| model | params | median H8 ms | mean H8 ms | memory RSS MB |", "|---|---:|---:|---:|---:|"]
    for model_name in ["E1_mixed_h4_h8", "A0_split"]:
        model = report["models"][model_name]
        lat = model["latency_h8"]
        lines.append(
            f"| {model_name} | {model['parameter_count']} | {lat['median_ms']:.6f} | "
            f"{lat['mean_ms']:.6f} | {lat['max_rss_mb']:.1f} |"
        )
    return "\n".join(lines)


def warp_table(report: dict[str, Any]) -> str:
    lines = ["| model | param | mean | std | max abs | saturation frac |", "|---|---|---:|---:|---:|---:|"]
    for model_name in ["E1_mixed_h4_h8", "A0_split"]:
        params = report["models"][model_name]["warp_parameter_stats"]["per_param"]
        for name in PARAM_NAMES:
            row = params[name]
            lines.append(
                f"| {model_name} | {name} | {row['mean']:.6f} | {row['std']:.6f} | "
                f"{row['max_abs']:.6f} | {row['saturation_fraction_abs_ge_95pct_bound']:.6f} |"
            )
    return "\n".join(lines)


def gates_table(report: dict[str, Any]) -> str:
    lines = ["| gate | passed |", "|---|---:|"]
    for key, value in report["decision"]["gates"].items():
        lines.append(f"| {key} | `{value}` |")
    return "\n".join(lines)


def fmt_optional(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.6f}"


def print_summary(report: dict[str, Any], json_path: Path, md_path: Path) -> None:
    decision = report["decision"]
    print("AWR-WM ActionCond-v1 A0-split")
    print("  decision:", decision["decision"])
    print(f"  H8 true NMSE relative delta: {decision['h8_true_nmse_relative_delta'] * 100.0:+.3f}%")
    print(f"  H1 NMSE relative delta: {decision['h1_nmse_relative_delta'] * 100.0:+.3f}%")
    print(f"  min high-geometry H8 endpoint reverse gap: {decision['min_high_geometry_h8_endpoint_reverse_gap']:+.6f}")
    print(f"  wrote JSON: {json_path}")
    print(f"  wrote Markdown: {md_path}")


if __name__ == "__main__":
    main()
