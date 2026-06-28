#!/usr/bin/env python3
"""Train and evaluate action-affine-warp latent dynamics diagnostics."""

from __future__ import annotations

import argparse
import copy
from dataclasses import dataclass
from pathlib import Path
import random
import sys
import time
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from recon_latents import (  # noqa: E402
    ActionAffineWarpOnly,
    ActionAffineWarpResidual,
    ActionNormalizer,
    IdentityBaseline,
    NoActionWarpResidualControl,
    action_dim_names,
    count_parameters,
    select_action_dims,
)
from recon_latents.io import read_json, write_json  # noqa: E402
from run_latent_action_ablations import CachedLatentWindowDataset, make_subset_thresholds  # noqa: E402


PARAM_NAMES = ["rotation", "log_scale", "tx", "ty"]
CRITICAL_BASELINES = {
    "dx_dyaw_conv1x1_h4_test_nmse": 0.450172,
    "dx_dyaw_conv1x1_turning_h4_nmse": 0.521957,
    "full_conv1x1_h4_test_nmse": 0.449780,
    "full_conv1x1_turning_h4_nmse": 0.521237,
    "no_action_conv1x1_h4_test_nmse": 0.456097,
    "no_action_conv1x1_turning_h4_nmse": 0.521729,
    "no_action_3x3_h4_test_nmse": 0.470633,
    "no_action_3x3_turning_h4_nmse": 0.550314,
    "action_3x3_dx_dyaw_h4_test_nmse": 0.457191,
    "action_3x3_dx_dyaw_turning_h4_nmse": 0.537467,
    "action_3x3_dx_dyaw_strongest_h4_nmse": 0.570012,
    "action_3x3_full_h4_test_nmse": 0.458952,
    "action_3x3_full_turning_h4_nmse": 0.540132,
}


@dataclass(frozen=True)
class VariantSpec:
    name: str
    model_name: str
    action_preset: str | None


VARIANTS = [
    VariantSpec("no_action_warp_residual_control", "no_action_warp_residual_control", None),
    VariantSpec("action_affine_warp_only_dx_dyaw", "action_affine_warp_only", "dx_dyaw"),
    VariantSpec("action_affine_warp_residual_dx_dyaw", "action_affine_warp_residual", "dx_dyaw"),
    VariantSpec("action_affine_warp_residual_full", "action_affine_warp_residual", "full"),
]


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = choose_device(args.device)
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    args.report_path.parent.mkdir(parents=True, exist_ok=True)

    train_one = CachedLatentWindowDataset(args.latent_root, "train", args.history_len, 1)
    val_one = CachedLatentWindowDataset(args.latent_root, "val", args.history_len, 1)
    test_one = CachedLatentWindowDataset(args.latent_root, "test", args.history_len, 1)
    val_roll = CachedLatentWindowDataset(args.latent_root, "val", args.history_len, args.rollout_horizon)
    test_roll = CachedLatentWindowDataset(args.latent_root, "test", args.history_len, args.rollout_horizon)
    loaders = {
        "train_one": DataLoader(train_one, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers),
        "val_one": DataLoader(val_one, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers),
        "test_one": DataLoader(test_one, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers),
        "val_roll": DataLoader(val_roll, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers),
        "test_roll": DataLoader(test_roll, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers),
    }
    thresholds = {
        "val": make_subset_thresholds(val_one.all_actions()),
        "test": make_subset_thresholds(test_one.all_actions()),
    }

    trained = {}
    for spec in VARIANTS:
        trained[spec.name] = train_variant(spec, loaders["train_one"], loaders["val_one"], args, device)

    models = {"identity": {"model": IdentityBaseline().to(device), "normalizer": None, "spec": None, "parameter_count": 0}}
    models.update({name: load_model_record(record, device) for name, record in trained.items()})
    evaluation = evaluate_models(models, loaders, thresholds, args, device)
    warp_diagnostics = {
        split: {
            name: collect_warp_diagnostics(record, loaders[f"{split}_one"], thresholds[split], device)
            for name, record in models.items()
            if name != "identity"
        }
        for split in ["val", "test"]
    }
    summary = {
        "latent_root": str(args.latent_root),
        "device": device,
        "history_len": args.history_len,
        "rollout_horizon": args.rollout_horizon,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "variants": {name: summarize_training(record) for name, record in trained.items()},
        "evaluation": evaluation,
        "warp_diagnostics": warp_diagnostics,
        "critical_baselines": read_baselines(),
    }
    summary["critical_gates"] = critical_gates(summary)
    write_json(args.report_path, summary)
    args.markdown_path.write_text(render_markdown(summary), encoding="utf-8")
    print_summary(summary, args.report_path, args.markdown_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--latent-root", type=Path, default=Path("data/processed/recon_dinov2_vits14_224"))
    parser.add_argument("--history-len", type=int, default=1)
    parser.add_argument("--rollout-horizon", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--hidden-dim", type=int, default=96)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--subset-min-count", type=int, default=16)
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints/recon_latent_warp"))
    parser.add_argument("--report-path", type=Path, default=Path("reports/recon_dinov2/action_warp_metrics.json"))
    parser.add_argument("--markdown-path", type=Path, default=Path("reports/recon_dinov2/action_warp_summary.md"))
    return parser.parse_args()


def train_variant(
    spec: VariantSpec,
    train_loader: DataLoader,
    val_loader: DataLoader,
    args: argparse.Namespace,
    device: str,
) -> dict[str, Any]:
    set_seed(args.seed)
    model = build_model(spec, args.hidden_dim).to(device)
    normalizer = fit_action_normalizer(args.latent_root, spec.action_preset) if spec.action_preset else None
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    best_state = None
    best_val_nmse = float("inf")
    history = []
    start = time.perf_counter()
    print(f"training {spec.name} ({spec.model_name}, action={spec.action_preset or 'none'}, device={device})")
    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(model, train_loader, normalizer, spec, device, optimizer)
        val_metrics = evaluate_step(model, val_loader, normalizer, spec, device)
        row = {
            "epoch": epoch,
            "train": train_metrics,
            "val": val_metrics,
            "elapsed_sec": time.perf_counter() - start,
        }
        history.append(row)
        print(
            f"{spec.name} epoch {epoch:03d} "
            f"train loss={train_metrics['loss']:.6f} "
            f"val nmse={val_metrics['normalized_mse']:.6f} "
            f"val cos={val_metrics['cosine_distance']:.6f}"
        )
        if val_metrics["normalized_mse"] < best_val_nmse:
            best_val_nmse = val_metrics["normalized_mse"]
            best_state = copy.deepcopy(model.state_dict())
    if best_state is None:
        raise RuntimeError(f"no best checkpoint captured for {spec.name}")
    checkpoint = {
        "model_state": best_state,
        "model_config": model_config(spec, args.hidden_dim),
        "action_normalizer": None if normalizer is None else normalizer.state_dict(),
        "variant": spec.name,
        "history": history,
        "best_val_normalized_mse": best_val_nmse,
    }
    path = args.checkpoint_dir / spec.name / "best.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, path)
    return {
        "spec": spec,
        "checkpoint": checkpoint,
        "checkpoint_path": str(path),
        "parameter_count": count_parameters(model),
        "action_normalizer": None if normalizer is None else normalizer.state_dict(),
    }


def run_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    normalizer: ActionNormalizer | None,
    spec: VariantSpec | None,
    device: str,
    optimizer: torch.optim.Optimizer,
) -> dict[str, float]:
    model.train()
    totals = MetricTotals()
    for batch in loader:
        z_t, actions, target = prepare_step(batch, normalizer, spec, device)
        pred = model(z_t, actions)
        metrics = latent_metrics(pred, target)
        optimizer.zero_grad(set_to_none=True)
        metrics["loss"].backward()
        optimizer.step()
        totals.update(metrics, len(z_t))
    return totals.compute()


@torch.no_grad()
def evaluate_step(
    model: torch.nn.Module,
    loader: DataLoader,
    normalizer: ActionNormalizer | None,
    spec: VariantSpec | None,
    device: str,
) -> dict[str, float]:
    model.eval()
    totals = MetricTotals()
    for batch in loader:
        z_t, actions, target = prepare_step(batch, normalizer, spec, device)
        totals.update(latent_metrics(model(z_t, actions), target), len(z_t))
    return totals.compute()


@torch.no_grad()
def evaluate_rollout(
    model: torch.nn.Module,
    loader: DataLoader,
    normalizer: ActionNormalizer | None,
    spec: VariantSpec | None,
    device: str,
) -> dict[str, float]:
    model.eval()
    totals = MetricTotals()
    for batch in loader:
        z_t, actions, target = prepare_rollout(batch, normalizer, spec, device)
        pred = model.rollout(z_t, actions)
        totals.update(latent_metrics(pred.flatten(0, 1), target.flatten(0, 1)), target.shape[0] * target.shape[1])
    return totals.compute()


@torch.no_grad()
def evaluate_subsets(
    model: torch.nn.Module,
    loader: DataLoader,
    normalizer: ActionNormalizer | None,
    spec: VariantSpec | None,
    thresholds: dict[str, float],
    args: argparse.Namespace,
    device: str,
    rollout: bool,
) -> dict[str, Any]:
    totals = {name: MetricTotals() for name in subset_names()}
    for batch in loader:
        if rollout:
            z_t, actions, target = prepare_rollout(batch, normalizer, spec, device)
            pred = model.rollout(z_t, actions).flatten(0, 1)
            target = target.flatten(0, 1)
            full_actions = batch["actions"].reshape(-1, 3).to(device)
        else:
            z_t, actions, target = prepare_step(batch, normalizer, spec, device)
            pred = model(z_t, actions)
            full_actions = batch["actions"][:, 0].to(device)
        masks = make_subset_masks(full_actions, thresholds)
        for name, mask in masks.items():
            count = int(mask.sum().detach().cpu())
            if count:
                totals[name].update(latent_metrics(pred[mask], target[mask]), count)
    return {
        name: {"count": total.count, "metrics": total.compute() if total.count >= args.subset_min_count else None}
        for name, total in totals.items()
    }


def evaluate_models(
    models: dict[str, dict[str, Any]],
    loaders: dict[str, DataLoader],
    thresholds: dict[str, dict[str, float]],
    args: argparse.Namespace,
    device: str,
) -> dict[str, Any]:
    one_step = {}
    rollout_h4 = {}
    subsets = {}
    latency = {}
    for name, record in models.items():
        model = record["model"]
        normalizer = record["normalizer"]
        spec = record["spec"]
        one_step[name] = {
            "val": evaluate_step(model, loaders["val_one"], normalizer, spec, device),
            "test": evaluate_step(model, loaders["test_one"], normalizer, spec, device),
        }
        rollout_h4[name] = {
            "val": evaluate_rollout(model, loaders["val_roll"], normalizer, spec, device),
            "test": evaluate_rollout(model, loaders["test_roll"], normalizer, spec, device),
        }
        subsets[name] = {
            "one_step": {
                "val": evaluate_subsets(model, loaders["val_one"], normalizer, spec, thresholds["val"], args, device, rollout=False),
                "test": evaluate_subsets(model, loaders["test_one"], normalizer, spec, thresholds["test"], args, device, rollout=False),
            },
            "rollout_h4": {
                "val": evaluate_subsets(model, loaders["val_roll"], normalizer, spec, thresholds["val"], args, device, rollout=True),
                "test": evaluate_subsets(model, loaders["test_roll"], normalizer, spec, thresholds["test"], args, device, rollout=True),
            },
        }
        latency[name] = measure_latency(model, normalizer, spec, args.batch_size, device)
    return {
        "one_step": one_step,
        "rollout_h4": rollout_h4,
        "subsets": subsets,
        "latency_ms_per_forward": latency,
        "parameter_counts": {name: int(record["parameter_count"]) for name, record in models.items()},
        "subset_thresholds": thresholds,
    }


def prepare_step(
    batch: dict[str, Any],
    normalizer: ActionNormalizer | None,
    spec: VariantSpec | None,
    device: str,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    z_t = batch["z_t"].to(device=device, dtype=torch.float32)
    target = batch["z_future"][:, 0].to(device=device, dtype=torch.float32)
    actions = prepare_actions(batch["actions"][:, 0].to(device), normalizer, spec)
    return z_t, actions, target


def prepare_rollout(
    batch: dict[str, Any],
    normalizer: ActionNormalizer | None,
    spec: VariantSpec | None,
    device: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    z_t = batch["z_t"].to(device=device, dtype=torch.float32)
    target = batch["z_future"].to(device=device, dtype=torch.float32)
    actions = prepare_actions(batch["actions"].to(device), normalizer, spec)
    if actions is None:
        actions = batch["actions"].to(device)
    return z_t, actions, target


def prepare_actions(actions: torch.Tensor, normalizer: ActionNormalizer | None, spec: VariantSpec | None) -> torch.Tensor | None:
    if spec is None or spec.action_preset is None:
        return None
    selected = select_action_dims(actions, spec.action_preset)
    if normalizer is None:
        raise ValueError(f"missing normalizer for {spec.name}")
    return normalizer.transform(selected)


def latent_metrics(pred: torch.Tensor, target: torch.Tensor) -> dict[str, torch.Tensor]:
    mse = torch.mean((pred - target) ** 2)
    nmse = mse / torch.mean(target**2).clamp_min(1e-8)
    cosine = 1.0 - torch.nn.functional.cosine_similarity(pred.flatten(1), target.flatten(1), dim=1).mean()
    return {"loss": nmse + cosine, "mse": mse, "normalized_mse": nmse, "cosine_distance": cosine}


class MetricTotals:
    def __init__(self) -> None:
        self.total: dict[str, float] = {}
        self.count = 0

    def update(self, metrics: dict[str, torch.Tensor], n: int) -> None:
        self.count += n
        for key, value in metrics.items():
            self.total[key] = self.total.get(key, 0.0) + float(value.detach().cpu()) * n

    def compute(self) -> dict[str, float]:
        return {} if self.count == 0 else {key: value / self.count for key, value in self.total.items()}


def fit_action_normalizer(latent_root: Path, action_preset: str) -> ActionNormalizer:
    metadata = read_json(latent_root / "metadata.json")
    splits = read_json(latent_root / "splits.json")
    train_ids = set(splits["train"])
    actions = []
    for traj in metadata["trajectories"]:
        if traj["trajectory_id"] not in train_ids:
            continue
        with np.load(latent_root / "shards" / traj["shard_file"], allow_pickle=False) as shard:
            actions.append(select_action_dims(shard["actions_continuous"].astype(np.float32), action_preset))
    return ActionNormalizer.fit(np.concatenate(actions, axis=0), clip=False)


def build_model(spec: VariantSpec, hidden_dim: int) -> torch.nn.Module:
    if spec.model_name == "no_action_warp_residual_control":
        return NoActionWarpResidualControl(hidden_dim=hidden_dim)
    if spec.model_name == "action_affine_warp_only":
        return ActionAffineWarpOnly(action_dim=len(action_dim_names(spec.action_preset)))
    if spec.model_name == "action_affine_warp_residual":
        return ActionAffineWarpResidual(action_dim=len(action_dim_names(spec.action_preset)), hidden_dim=hidden_dim)
    raise ValueError(f"unknown model: {spec.model_name}")


def model_config(spec: VariantSpec, hidden_dim: int) -> dict[str, Any]:
    return {
        "variant": spec.name,
        "model": spec.model_name,
        "hidden_dim": hidden_dim,
        "action_preset": spec.action_preset,
        "action_dim_names": [] if spec.action_preset is None else action_dim_names(spec.action_preset),
    }


def load_model_record(record: dict[str, Any], device: str) -> dict[str, Any]:
    checkpoint = record["checkpoint"]
    cfg = checkpoint["model_config"]
    spec = VariantSpec(cfg["variant"], cfg["model"], cfg["action_preset"])
    model = build_model(spec, int(cfg["hidden_dim"])).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    normalizer = None if checkpoint["action_normalizer"] is None else ActionNormalizer.from_state_dict(checkpoint["action_normalizer"])
    return {"model": model, "normalizer": normalizer, "spec": spec, "parameter_count": count_parameters(model)}


@torch.no_grad()
def collect_warp_diagnostics(
    record: dict[str, Any],
    loader: DataLoader,
    thresholds: dict[str, float],
    device: str,
) -> dict[str, Any]:
    model = record["model"]
    spec = record["spec"]
    normalizer = record["normalizer"]
    params = []
    raw_actions = []
    warp_norms = []
    correction_norms = []
    for batch in loader:
        z_t = batch["z_t"].to(device=device, dtype=torch.float32)
        full_action = batch["actions"][:, 0].to(device)
        action = prepare_actions(full_action, normalizer, spec)
        raw_actions.append(full_action.detach().cpu().numpy())
        if isinstance(model, ActionAffineWarpOnly):
            z_warp, p, _ = model.warp(z_t, action)
            params.append(p.detach().cpu().numpy())
            warp_norms.append(vector_norm_per_sample(z_warp - z_t))
        elif isinstance(model, ActionAffineWarpResidual):
            details = model.forward_with_diagnostics(z_t, action)
            params.append(details["params"].detach().cpu().numpy())
            warp_norms.append(vector_norm_per_sample(details["z_warp"] - z_t))
            correction_norms.append(vector_norm_per_sample(model.alpha * details["correction"]))
        elif isinstance(model, NoActionWarpResidualControl):
            correction = model.alpha * model.correction(z_t)
            params.append(np.zeros((len(z_t), 4), dtype=np.float32))
            warp_norms.append(np.zeros(len(z_t), dtype=np.float32))
            correction_norms.append(vector_norm_per_sample(correction))
    params_arr = np.concatenate(params, axis=0)
    actions_arr = np.concatenate(raw_actions, axis=0)
    warp_norm_arr = np.concatenate(warp_norms, axis=0)
    correction_arr = np.concatenate(correction_norms, axis=0) if correction_norms else np.asarray([], dtype=np.float64)
    groups = make_groups(actions_arr, thresholds)
    return {
        "warp_params": {name: stats(params_arr[:, i]) for i, name in enumerate(PARAM_NAMES)},
        "warp_param_correlations": {
            name: {
                "dx_local": corr(params_arr[:, i], actions_arr[:, 0]),
                "dyaw": corr(params_arr[:, i], actions_arr[:, 2]),
            }
            for i, name in enumerate(PARAM_NAMES)
        },
        "warp_translation_magnitude": stats(np.sqrt(params_arr[:, 2] ** 2 + params_arr[:, 3] ** 2)),
        "warp_param_norm": stats(np.linalg.norm(params_arr, axis=1)),
        "saturation_percent": saturation_percent(record["model"], params_arr),
        "warp_displacement_norm": stats(warp_norm_arr),
        "residual_correction_scaled_norm": stats(correction_arr),
        "residual_to_warp_norm_ratio_mean": safe_ratio_mean(correction_arr, warp_norm_arr),
        "group_warp_translation_magnitude": {
            name: stats(np.sqrt(params_arr[mask, 2] ** 2 + params_arr[mask, 3] ** 2)) for name, mask in groups.items()
        },
    }


def vector_norm_per_sample(tensor: torch.Tensor) -> np.ndarray:
    return torch.linalg.vector_norm(tensor.flatten(1), dim=1).detach().cpu().numpy()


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


def make_subset_masks(actions: torch.Tensor, thresholds: dict[str, float]) -> dict[str, torch.Tensor]:
    abs_dyaw = torch.abs(actions[:, 2])
    dx = actions[:, 0]
    return {
        "straight_low_turn": abs_dyaw <= thresholds["abs_dyaw_median"],
        "turning_heavy": abs_dyaw >= thresholds["abs_dyaw_p75"],
        "strongest_turn": abs_dyaw >= thresholds["abs_dyaw_p90"],
        "forward_slow": dx <= thresholds["dx_p25"],
        "forward_fast": dx >= thresholds["dx_p75"],
    }


def subset_names() -> list[str]:
    return ["straight_low_turn", "turning_heavy", "strongest_turn", "forward_slow", "forward_fast"]


def saturation_percent(model: torch.nn.Module, params: np.ndarray) -> dict[str, float]:
    bounds = [getattr(model, "rotation_bound", 0.35), getattr(model, "log_scale_bound", 0.10), getattr(model, "translation_bound", 0.35), getattr(model, "translation_bound", 0.35)]
    out = {}
    saturated_any = np.zeros(len(params), dtype=bool)
    for i, (name, bound) in enumerate(zip(PARAM_NAMES, bounds)):
        mask = np.abs(params[:, i]) >= 0.95 * float(bound)
        saturated_any |= mask
        out[name] = float(100.0 * np.mean(mask))
    out["any"] = float(100.0 * np.mean(saturated_any))
    return out


def stats(values: np.ndarray) -> dict[str, float | int | None]:
    values = np.asarray(values, dtype=np.float64)
    if len(values) == 0:
        return {"count": 0, "mean": None, "std": None, "min": None, "p50": None, "p90": None, "max": None}
    q = np.quantile(values, [0.5, 0.9])
    return {
        "count": int(len(values)),
        "mean": float(values.mean()),
        "std": float(values.std()),
        "min": float(values.min()),
        "p50": float(q[0]),
        "p90": float(q[1]),
        "max": float(values.max()),
    }


def corr(a: np.ndarray, b: np.ndarray) -> float | None:
    if len(a) < 2 or float(np.std(a)) <= 1e-8 or float(np.std(b)) <= 1e-8:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def safe_ratio_mean(numerator: np.ndarray, denominator: np.ndarray) -> float | None:
    if len(numerator) == 0 or len(denominator) == 0:
        return None
    mask = denominator > 1e-8
    if not mask.any():
        return None
    return float(np.mean(numerator[mask] / denominator[mask]))


def read_baselines() -> dict[str, Any]:
    out = {"known": CRITICAL_BASELINES}
    for key, path in {
        "conv1x1_action_ablation": Path("reports/recon_dinov2/action_ablation_metrics.json"),
        "action_3x3": Path("reports/recon_dinov2/action_film_3x3_metrics.json"),
    }.items():
        out[key] = read_json(path) if path.exists() else {"available": False, "path": str(path)}
    return out


def critical_gates(summary: dict[str, Any]) -> dict[str, Any]:
    evals = summary["evaluation"]
    subsets = evals["subsets"]
    no_action_h4 = evals["rollout_h4"]["no_action_warp_residual_control"]["test"]["normalized_mse"]
    no_action_turn = subsets["no_action_warp_residual_control"]["rollout_h4"]["test"]["turning_heavy"]["metrics"]["normalized_mse"]
    gates = {}
    for name in ["action_affine_warp_residual_dx_dyaw", "action_affine_warp_residual_full"]:
        h4 = evals["rollout_h4"][name]["test"]["normalized_mse"]
        turning = subsets[name]["rollout_h4"]["test"]["turning_heavy"]["metrics"]["normalized_mse"]
        strongest = subsets[name]["rollout_h4"]["test"]["strongest_turn"]["metrics"]["normalized_mse"]
        saturation = summary["warp_diagnostics"]["test"][name]["saturation_percent"]["any"]
        gates[name] = {
            "h4_test_lt_full_conv1x1_0_449780": bool(h4 < CRITICAL_BASELINES["full_conv1x1_h4_test_nmse"]),
            "turning_h4_lt_full_conv1x1_0_521237": bool(turning < CRITICAL_BASELINES["full_conv1x1_turning_h4_nmse"]),
            "strongest_h4_lt_action3x3_0_570012": bool(strongest < CRITICAL_BASELINES["action_3x3_dx_dyaw_strongest_h4_nmse"]),
            "beats_no_action_warp_control_h4": bool(h4 < no_action_h4),
            "beats_no_action_warp_control_turning_h4": bool(turning < no_action_turn),
            "strong_pass_turning_le_0_510": bool(turning <= 0.510),
            "strong_pass_overall_h4_le_0_445": bool(h4 <= 0.445),
            "heavy_saturation": bool(saturation > 10.0),
        }
    return gates


def summarize_training(record: dict[str, Any]) -> dict[str, Any]:
    checkpoint = record["checkpoint"]
    return {
        "model_config": checkpoint["model_config"],
        "checkpoint_path": record["checkpoint_path"],
        "parameter_count": record["parameter_count"],
        "action_normalizer": record["action_normalizer"],
        "best_val_normalized_mse": checkpoint["best_val_normalized_mse"],
        "history": checkpoint["history"],
    }


def measure_latency(
    model: torch.nn.Module,
    normalizer: ActionNormalizer | None,
    spec: VariantSpec | None,
    batch_size: int,
    device: str,
) -> float:
    z = torch.randn(batch_size, 384, 16, 16, device=device)
    action = None
    if spec is not None and spec.action_preset is not None:
        action = torch.zeros(batch_size, len(action_dim_names(spec.action_preset)), device=device)
        if normalizer is not None:
            action = normalizer.transform(action)
    for _ in range(5):
        _ = model(z, action)
    start = time.perf_counter()
    iters = 50
    with torch.no_grad():
        for _ in range(iters):
            _ = model(z, action)
    return (time.perf_counter() - start) * 1000.0 / iters


def render_markdown(summary: dict[str, Any]) -> str:
    models = ["identity"] + [spec.name for spec in VARIANTS]
    lines = [
        "# Action-Warp-Residual Diagnostic",
        "",
        f"Device: `{summary['device']}`",
        f"Epochs: `{summary['epochs']}`",
        f"Batch size: `{summary['batch_size']}`",
        "",
        "## One-Step NMSE",
        "",
        metric_table(summary["evaluation"]["one_step"], models, "normalized_mse"),
        "",
        "## One-Step Test Details",
        "",
        one_step_detail_table(summary["evaluation"]["one_step"], models),
        "",
        "## H=4 Rollout NMSE",
        "",
        metric_table(summary["evaluation"]["rollout_h4"], models, "normalized_mse"),
        "",
        "## Baseline H=4 References",
        "",
        baseline_reference_table(summary["critical_baselines"]["known"]),
        "",
        "## Subsets H=4 NMSE",
        "",
        subset_table(summary["evaluation"]["subsets"], models, "turning_heavy"),
        "",
        subset_table(summary["evaluation"]["subsets"], models, "strongest_turn"),
        "",
        subset_table(summary["evaluation"]["subsets"], models, "forward_slow"),
        "",
        subset_table(summary["evaluation"]["subsets"], models, "forward_fast"),
        "",
        "## Warp Diagnostics",
        "",
        warp_table(summary["warp_diagnostics"]["test"]),
        "",
        "## Efficiency",
        "",
        efficiency_table(summary["evaluation"], models),
        "",
        "## Critical Gates",
        "",
        gates_table(summary["critical_gates"]),
        "",
    ]
    return "\n".join(lines)


def metric_table(metrics: dict[str, Any], models: list[str], metric: str) -> str:
    lines = ["| model | val | test |", "|---|---:|---:|"]
    for model in models:
        lines.append(f"| {model} | {metrics[model]['val'][metric]:.6f} | {metrics[model]['test'][metric]:.6f} |")
    return "\n".join(lines)


def one_step_detail_table(metrics: dict[str, Any], models: list[str]) -> str:
    lines = ["| model | test NMSE | test MSE | test cosine distance |", "|---|---:|---:|---:|"]
    for model in models:
        payload = metrics[model]["test"]
        lines.append(
            f"| {model} | {payload['normalized_mse']:.6f} | {payload['mse']:.6f} | {payload['cosine_distance']:.6f} |"
        )
    return "\n".join(lines)


def baseline_reference_table(baselines: dict[str, float]) -> str:
    rows = [
        ("no_action Conv1x1", baselines["no_action_conv1x1_h4_test_nmse"], baselines["no_action_conv1x1_turning_h4_nmse"]),
        ("dx_dyaw Conv1x1", baselines["dx_dyaw_conv1x1_h4_test_nmse"], baselines["dx_dyaw_conv1x1_turning_h4_nmse"]),
        ("full Conv1x1", baselines["full_conv1x1_h4_test_nmse"], baselines["full_conv1x1_turning_h4_nmse"]),
        ("no_action 3x3", baselines["no_action_3x3_h4_test_nmse"], baselines["no_action_3x3_turning_h4_nmse"]),
        ("action 3x3 dx_dyaw", baselines["action_3x3_dx_dyaw_h4_test_nmse"], baselines["action_3x3_dx_dyaw_turning_h4_nmse"]),
        ("action 3x3 full", baselines["action_3x3_full_h4_test_nmse"], baselines["action_3x3_full_turning_h4_nmse"]),
    ]
    lines = ["| baseline | H=4 test NMSE | turning-heavy H=4 NMSE |", "|---|---:|---:|"]
    for name, h4, turning in rows:
        lines.append(f"| {name} | {h4:.6f} | {turning:.6f} |")
    return "\n".join(lines)


def subset_table(subsets: dict[str, Any], models: list[str], subset: str) -> str:
    lines = [f"### {subset}", "", "| model | count | test H=4 NMSE |", "|---|---:|---:|"]
    for model in models:
        payload = subsets[model]["rollout_h4"]["test"][subset]
        metrics = payload.get("metrics")
        value = "skipped" if metrics is None else f"{metrics['normalized_mse']:.6f}"
        lines.append(f"| {model} | {payload['count']} | {value} |")
    return "\n".join(lines)


def warp_table(diagnostics: dict[str, Any]) -> str:
    lines = ["| model | mean tx | mean ty | mean warp mag | saturation any % | residual/warp norm |", "|---|---:|---:|---:|---:|---:|"]
    for model, diag in diagnostics.items():
        tx = diag["warp_params"]["tx"]["mean"]
        ty = diag["warp_params"]["ty"]["mean"]
        mag = diag["warp_translation_magnitude"]["mean"]
        sat = diag["saturation_percent"]["any"]
        ratio = diag["residual_to_warp_norm_ratio_mean"]
        lines.append(
            f"| {model} | {fmt(tx)} | {fmt(ty)} | {fmt(mag)} | {sat:.3f} | {fmt(ratio)} |"
        )
    return "\n".join(lines)


def efficiency_table(evaluation: dict[str, Any], models: list[str]) -> str:
    lines = ["| model | params | ms / forward |", "|---|---:|---:|"]
    for model in models:
        lines.append(f"| {model} | {evaluation['parameter_counts'][model]} | {evaluation['latency_ms_per_forward'][model]:.4f} |")
    return "\n".join(lines)


def gates_table(gates: dict[str, Any]) -> str:
    lines = ["| model | H4 < 0.449780 | turning < 0.521237 | strongest < 0.570012 | beats control H4 | beats control turning | strong pass | saturation |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for model, g in gates.items():
        lines.append(
            f"| {model} | {g['h4_test_lt_full_conv1x1_0_449780']} | {g['turning_h4_lt_full_conv1x1_0_521237']} | "
            f"{g['strongest_h4_lt_action3x3_0_570012']} | {g['beats_no_action_warp_control_h4']} | "
            f"{g['beats_no_action_warp_control_turning_h4']} | "
            f"{g['strong_pass_turning_le_0_510'] and g['strong_pass_overall_h4_le_0_445']} | {g['heavy_saturation']} |"
        )
    return "\n".join(lines)


def fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.6f}"


def print_summary(summary: dict[str, Any], report_path: Path, md_path: Path) -> None:
    print("action-warp diagnostic")
    for name, result in summary["evaluation"]["rollout_h4"].items():
        print(f"  {name}: H4 test NMSE={result['test']['normalized_mse']:.6f}")
    print("  gates:", summary["critical_gates"])
    print(f"  wrote JSON: {report_path}")
    print(f"  wrote Markdown: {md_path}")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def choose_device(requested: str) -> str:
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        if mps_supports_grid_sample_backward():
            return "mps"
        print("device auto: MPS is available, but grid_sample backward is unsupported; using local CPU")
        return "cpu"
    return "cpu"


def mps_supports_grid_sample_backward() -> bool:
    try:
        import torch.nn.functional as F

        x = torch.randn(1, 1, 4, 4, device="mps", requires_grad=True)
        theta = torch.eye(2, 3, device="mps").unsqueeze(0)
        grid = F.affine_grid(theta, size=x.shape, align_corners=False)
        y = F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)
        y.sum().backward()
        return True
    except Exception as exc:
        if "grid_sampler_2d_backward" in str(exc) or "not currently implemented for the MPS device" in str(exc):
            return False
        raise


if __name__ == "__main__":
    main()
