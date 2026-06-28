#!/usr/bin/env python3
"""Train and evaluate small RECON DINOv2 latent action ablations."""

from __future__ import annotations

import argparse
import copy
import json
from dataclasses import dataclass
from pathlib import Path
import random
import sys
import time
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from recon_latents import (  # noqa: E402
    ActionNormalizer,
    ActionFiLM3x3Lite,
    Conv1x1FiLMResidualBaseline,
    IdentityBaseline,
    NoAction3x3ResidualBaseline,
    NoActionResidualBaseline,
    action_dim_names,
    select_action_dims,
    count_parameters,
)
from recon_latents.io import read_json, write_json  # noqa: E402


ACTION_NAMES = ["dx_local", "dy_local", "dyaw"]


@dataclass(frozen=True)
class VariantSpec:
    name: str
    model_name: str
    action_preset: str | None


VARIANTS = [
    VariantSpec("no_action", "no_action_residual", None),
    VariantSpec("dx_only", "conv1x1_film", "dx_only"),
    VariantSpec("dy_only", "conv1x1_film", "dy_only"),
    VariantSpec("dyaw_only", "conv1x1_film", "dyaw_only"),
    VariantSpec("dx_dyaw", "conv1x1_film", "dx_dyaw"),
    VariantSpec("full", "conv1x1_film", "full"),
]


class CachedLatentWindowDataset(Dataset):
    """In-memory window dataset for repeated small ablation runs."""

    def __init__(self, latent_root: Path, split: str, history_len: int, horizon: int) -> None:
        self.latent_root = latent_root
        self.split = split
        self.history_len = history_len
        self.horizon = horizon
        self.metadata = read_json(latent_root / "metadata.json")
        self.splits = read_json(latent_root / "splits.json")
        allowed = set(self.splits[split])
        self.trajectories: list[dict[str, Any]] = []
        self.windows: list[tuple[int, int]] = []

        for traj in self.metadata["trajectories"]:
            if traj["trajectory_id"] not in allowed:
                continue
            with np.load(latent_root / "shards" / traj["shard_file"], allow_pickle=False) as shard:
                record = {
                    "trajectory_id": str(traj["trajectory_id"]),
                    "z": shard["patch_latents"].copy(),
                    "actions": shard["actions_continuous"].astype(np.float32, copy=True),
                }
            traj_index = len(self.trajectories)
            self.trajectories.append(record)
            max_start = len(record["z"]) - history_len - horizon
            for history_start in range(max_start + 1):
                self.windows.append((traj_index, history_start))

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        traj_index, history_start = self.windows[index]
        record = self.trajectories[traj_index]
        t = history_start + self.history_len - 1
        z_t = nhwc_to_chw(record["z"][t])
        z_future = np.stack(
            [nhwc_to_chw(frame) for frame in record["z"][t + 1 : t + self.horizon + 1]],
            axis=0,
        )
        actions = record["actions"][t : t + self.horizon]
        return {
            "z_t": torch.from_numpy(z_t),
            "z_future": torch.from_numpy(np.ascontiguousarray(z_future)),
            "actions": torch.from_numpy(np.ascontiguousarray(actions)),
            "trajectory_id": record["trajectory_id"],
            "timestep": int(t),
        }

    def all_actions(self) -> np.ndarray:
        return np.concatenate([record["actions"] for record in self.trajectories], axis=0)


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

    train_loader = DataLoader(train_one, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    val_loader = DataLoader(val_one, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    eval_loaders = {
        "one_step": {
            "val": DataLoader(val_one, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers),
            "test": DataLoader(test_one, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers),
        },
        "rollout_h4": {
            "val": DataLoader(val_roll, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers),
            "test": DataLoader(test_roll, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers),
        },
    }
    subset_thresholds = {
        "val": make_subset_thresholds(val_one.all_actions()),
        "test": make_subset_thresholds(test_one.all_actions()),
    }

    trained: dict[str, dict[str, Any]] = {}
    for spec in VARIANTS:
        if args.variants and spec.name not in args.variants:
            continue
        trained[spec.name] = train_variant(spec, train_loader, val_loader, args, device)

    models = {"identity": {"model": IdentityBaseline().to(device), "normalizer": None, "spec": None, "parameter_count": 0}}
    models.update({name: load_trained_model(record, device) for name, record in trained.items()})

    evaluation = evaluate_all(models, eval_loaders, subset_thresholds, args, device)
    summary = {
        "latent_root": str(args.latent_root),
        "device": device,
        "history_len": args.history_len,
        "train_horizon": 1,
        "rollout_horizon": args.rollout_horizon,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "variants": {name: summarize_training(record) for name, record in trained.items()},
        "evaluation": evaluation,
        "previous_full_baseline": read_previous_full_baseline(),
    }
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
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--subset-min-count", type=int, default=16)
    parser.add_argument("--variants", nargs="*", default=None)
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints/recon_latent_ablations"))
    parser.add_argument("--report-path", type=Path, default=Path("reports/recon_dinov2/action_ablation_metrics.json"))
    parser.add_argument("--markdown-path", type=Path, default=Path("reports/recon_dinov2/action_ablation_summary.md"))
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
    best_state: dict[str, torch.Tensor] | None = None
    best_val_nmse = float("inf")
    history = []
    start = time.perf_counter()

    print(f"training {spec.name} ({spec.model_name}, action={spec.action_preset or 'none'})")
    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(model, train_loader, normalizer, spec, device, optimizer)
        val_metrics = evaluate_step(model, val_loader, normalizer, spec, device)
        history.append(
            {
                "epoch": epoch,
                "train": train_metrics,
                "val": val_metrics,
                "elapsed_sec": time.perf_counter() - start,
            }
        )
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
        raise RuntimeError(f"no checkpoint state captured for {spec.name}")
    model.load_state_dict(best_state)
    checkpoint_path = args.checkpoint_dir / spec.name / "best.pt"
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "model_state": best_state,
        "model_config": model_config(spec, args.hidden_dim),
        "action_normalizer": None if normalizer is None else normalizer.state_dict(),
        "variant": spec.name,
        "history": history,
        "best_val_normalized_mse": best_val_nmse,
        "args": serializable_args(args),
    }
    torch.save(checkpoint, checkpoint_path)
    return {
        "spec": spec,
        "checkpoint": checkpoint,
        "checkpoint_path": str(checkpoint_path),
        "parameter_count": count_parameters(model),
        "action_normalizer": None if normalizer is None else normalizer.state_dict(),
    }


def run_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    normalizer: ActionNormalizer | None,
    spec: VariantSpec,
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
        pred = model(z_t, actions)
        totals.update(latent_metrics(pred, target), len(z_t))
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
    model.eval()
    totals = {name: MetricTotals() for name in subset_names()}
    for batch in loader:
        if rollout:
            z_t, actions, target = prepare_rollout(batch, normalizer, spec, device)
            pred = model.rollout(z_t, actions)
            pred_flat = pred.flatten(0, 1)
            target_flat = target.flatten(0, 1)
            full_actions = batch["actions"].reshape(-1, 3).to(device)
        else:
            z_t, actions, target = prepare_step(batch, normalizer, spec, device)
            pred_flat = model(z_t, actions)
            target_flat = target
            full_actions = batch["actions"][:, 0].to(device)
        masks = make_subset_masks(full_actions, thresholds)
        for name, mask in masks.items():
            count = int(mask.sum().detach().cpu())
            if count == 0:
                continue
            totals[name].update(latent_metrics(pred_flat[mask], target_flat[mask]), count)
    out: dict[str, Any] = {}
    for name, total in totals.items():
        metrics = total.compute()
        if total.count < args.subset_min_count:
            out[name] = {"count": total.count, "metrics": None, "skipped_reason": "too few samples"}
        else:
            out[name] = {"count": total.count, "metrics": metrics, "skipped_reason": None}
    return out


def evaluate_all(
    models: dict[str, dict[str, Any]],
    eval_loaders: dict[str, dict[str, DataLoader]],
    subset_thresholds: dict[str, dict[str, float]],
    args: argparse.Namespace,
    device: str,
) -> dict[str, Any]:
    one_step: dict[str, Any] = {}
    rollout: dict[str, Any] = {}
    subsets: dict[str, Any] = {}
    latency: dict[str, float] = {}
    for name, record in models.items():
        model = record["model"]
        normalizer = record["normalizer"]
        spec = record["spec"]
        one_step[name] = {}
        rollout[name] = {}
        subsets[name] = {"one_step": {}, "rollout_h4": {}}
        for split in ["val", "test"]:
            one_step[name][split] = evaluate_step(model, eval_loaders["one_step"][split], normalizer, spec, device)
            rollout[name][split] = evaluate_rollout(model, eval_loaders["rollout_h4"][split], normalizer, spec, device)
            subsets[name]["one_step"][split] = evaluate_subsets(
                model, eval_loaders["one_step"][split], normalizer, spec, subset_thresholds[split], args, device, rollout=False
            )
            subsets[name]["rollout_h4"][split] = evaluate_subsets(
                model, eval_loaders["rollout_h4"][split], normalizer, spec, subset_thresholds[split], args, device, rollout=True
            )
        latency[name] = measure_latency(model, normalizer, spec, args.batch_size, device)

    return {
        "one_step": add_improvements(one_step, reference_names=["identity", "no_action"]),
        "rollout_h4": add_improvements(rollout, reference_names=["identity", "no_action"]),
        "subsets": add_subset_improvements(subsets),
        "latency_ms_per_forward": latency,
        "subset_thresholds": subset_thresholds,
        "parameter_counts": {name: int(record["parameter_count"]) for name, record in models.items()},
    }


def prepare_step(
    batch: dict[str, Any],
    normalizer: ActionNormalizer | None,
    spec: VariantSpec | None,
    device: str,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    z_t = batch["z_t"].to(device)
    target = batch["z_future"][:, 0].to(device)
    actions = prepare_actions(batch["actions"][:, 0].to(device), normalizer, spec)
    return z_t, actions, target


def prepare_rollout(
    batch: dict[str, Any],
    normalizer: ActionNormalizer | None,
    spec: VariantSpec | None,
    device: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    z_t = batch["z_t"].to(device)
    target = batch["z_future"].to(device)
    actions = prepare_actions(batch["actions"].to(device), normalizer, spec)
    if actions is None:
        actions = batch["actions"].to(device)
    return z_t, actions, target


def prepare_actions(
    actions: torch.Tensor,
    normalizer: ActionNormalizer | None,
    spec: VariantSpec | None,
) -> torch.Tensor | None:
    if spec is None or spec.action_preset is None:
        return None
    selected = select_action_dims(actions, spec.action_preset)
    if normalizer is None:
        raise ValueError(f"missing normalizer for action-conditioned variant {spec.name}")
    return normalizer.transform(selected)


def latent_metrics(pred: torch.Tensor, target: torch.Tensor) -> dict[str, torch.Tensor]:
    mse = torch.mean((pred - target) ** 2)
    denom = torch.mean(target**2).clamp_min(1e-8)
    nmse = mse / denom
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
        if self.count == 0:
            return {}
        return {key: value / self.count for key, value in self.total.items()}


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
    if spec.model_name == "no_action_residual":
        return NoActionResidualBaseline(channels=384, hidden_dim=hidden_dim)
    if spec.model_name == "no_action_3x3":
        return NoAction3x3ResidualBaseline(channels=384, hidden_dim=hidden_dim)
    if spec.model_name == "conv1x1_film":
        if spec.action_preset is None:
            raise ValueError("conv1x1_film requires action_preset")
        return Conv1x1FiLMResidualBaseline(channels=384, action_dim=len(action_dim_names(spec.action_preset)), hidden_dim=hidden_dim)
    if spec.model_name == "action_film_3x3_lite":
        if spec.action_preset is None:
            raise ValueError("action_film_3x3_lite requires action_preset")
        return ActionFiLM3x3Lite(channels=384, action_dim=len(action_dim_names(spec.action_preset)), hidden_dim=hidden_dim)
    raise ValueError(f"unknown model name: {spec.model_name}")


def model_config(spec: VariantSpec, hidden_dim: int) -> dict[str, Any]:
    return {
        "variant": spec.name,
        "model": spec.model_name,
        "channels": 384,
        "hidden_dim": hidden_dim,
        "action_preset": spec.action_preset,
        "action_dim": 0 if spec.action_preset is None else len(action_dim_names(spec.action_preset)),
        "action_dim_names": [] if spec.action_preset is None else action_dim_names(spec.action_preset),
    }


def load_trained_model(record: dict[str, Any], device: str) -> dict[str, Any]:
    checkpoint = record["checkpoint"]
    cfg = checkpoint["model_config"]
    spec = VariantSpec(cfg["variant"], cfg["model"], cfg["action_preset"])
    model = build_model(spec, int(cfg["hidden_dim"])).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    normalizer = None
    if checkpoint["action_normalizer"] is not None:
        normalizer = ActionNormalizer.from_state_dict(checkpoint["action_normalizer"])
    return {
        "model": model,
        "normalizer": normalizer,
        "spec": spec,
        "parameter_count": count_parameters(model),
    }


def make_subset_thresholds(actions: np.ndarray) -> dict[str, float]:
    abs_dyaw = np.abs(actions[:, 2])
    dx = actions[:, 0]
    return {
        "abs_dyaw_median": float(np.median(abs_dyaw)),
        "abs_dyaw_p75": float(np.quantile(abs_dyaw, 0.75)),
        "abs_dyaw_p90": float(np.quantile(abs_dyaw, 0.90)),
        "dx_p25": float(np.quantile(dx, 0.25)),
        "dx_p75": float(np.quantile(dx, 0.75)),
    }


def subset_names() -> list[str]:
    return ["straight_low_turn", "turning_heavy", "strongest_turn", "forward_slow", "forward_fast"]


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


def add_improvements(metrics: dict[str, Any], reference_names: list[str]) -> dict[str, Any]:
    out = copy.deepcopy(metrics)
    for model_name, by_split in out.items():
        for split, model_metrics in by_split.items():
            improvements = {}
            for ref in reference_names:
                if ref == model_name or ref not in metrics:
                    continue
                ref_metrics = metrics[ref][split]
                improvements[ref] = improvement(model_metrics, ref_metrics)
            model_metrics["improvement_percent"] = improvements
    return out


def add_subset_improvements(subsets: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(subsets)
    for model_name, by_mode in out.items():
        for mode, by_split in by_mode.items():
            for split, by_subset in by_split.items():
                for subset_name, payload in by_subset.items():
                    metrics = payload.get("metrics")
                    if not metrics:
                        continue
                    improvements = {}
                    for ref in ["identity", "no_action"]:
                        if ref == model_name or ref not in subsets:
                            continue
                        ref_payload = subsets[ref][mode][split][subset_name]
                        ref_metrics = ref_payload.get("metrics")
                        if ref_metrics:
                            improvements[ref] = improvement(metrics, ref_metrics)
                    payload["improvement_percent"] = improvements
    return out


def improvement(model_metrics: dict[str, float], ref_metrics: dict[str, float]) -> dict[str, float]:
    return {
        key: 100.0 * (ref_metrics[key] - model_metrics[key]) / max(abs(ref_metrics[key]), 1e-8)
        for key in ["mse", "normalized_mse", "cosine_distance"]
        if key in model_metrics and key in ref_metrics
    }


def measure_latency(
    model: torch.nn.Module,
    normalizer: ActionNormalizer | None,
    spec: VariantSpec | None,
    batch_size: int,
    device: str,
) -> float:
    z = torch.randn(batch_size, 384, 16, 16, device=device)
    if spec is None or spec.action_preset is None:
        action = None
    else:
        action = torch.zeros(batch_size, len(action_dim_names(spec.action_preset)), device=device)
        if normalizer is not None:
            action = normalizer.transform(action)
    for _ in range(10):
        _ = model(z, action)
    synchronize(device)
    start = time.perf_counter()
    iters = 100
    with torch.no_grad():
        for _ in range(iters):
            _ = model(z, action)
    synchronize(device)
    return (time.perf_counter() - start) * 1000.0 / iters


def nhwc_to_chw(frame: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(np.transpose(frame.astype(np.float32, copy=False), (2, 0, 1)))


def choose_device(requested: str) -> str:
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def synchronize(device: str) -> None:
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps" and hasattr(torch, "mps"):
        torch.mps.synchronize()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def serializable_args(args: argparse.Namespace) -> dict[str, Any]:
    return {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}


def summarize_training(record: dict[str, Any]) -> dict[str, Any]:
    checkpoint = record["checkpoint"]
    cfg = checkpoint["model_config"]
    return {
        "model_config": cfg,
        "checkpoint_path": record["checkpoint_path"],
        "parameter_count": record["parameter_count"],
        "action_normalizer": record["action_normalizer"],
        "best_val_normalized_mse": checkpoint["best_val_normalized_mse"],
        "history": checkpoint["history"],
    }


def read_previous_full_baseline() -> dict[str, Any]:
    path = Path("reports/recon_dinov2/baseline_eval_summary.json")
    if not path.exists():
        return {"available": False, "path": str(path)}
    data = read_json(path)
    return {
        "available": True,
        "path": str(path),
        "one_step": data.get("one_step"),
        "rollout_h4": data.get("rollout_h4"),
        "parameter_count": data.get("parameter_count"),
    }


def render_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# Action Ablation Summary",
        "",
        f"Latent root: `{summary['latent_root']}`",
        f"Device: `{summary['device']}`",
        f"Epochs: `{summary['epochs']}`",
        "",
        "## Action Dimensions",
        "",
    ]
    for name, record in summary["variants"].items():
        cfg = record["model_config"]
        lines.append(f"- `{name}`: {cfg['model']}, dims={cfg['action_dim_names'] or 'none'}")
    lines += [
        "",
        "## One-Step NMSE",
        "",
        metric_table(summary["evaluation"]["one_step"], "normalized_mse"),
        "",
        "## H=4 Rollout NMSE",
        "",
        metric_table(summary["evaluation"]["rollout_h4"], "normalized_mse"),
        "",
        "## Latency",
        "",
        latency_table(summary["evaluation"]["latency_ms_per_forward"]),
        "",
        "## Turning And Forward Subsets",
        "",
        subset_table(summary["evaluation"]["subsets"], "one_step", "test", "turning_heavy"),
        "",
        subset_table(summary["evaluation"]["subsets"], "rollout_h4", "test", "turning_heavy"),
        "",
        subset_table(summary["evaluation"]["subsets"], "one_step", "test", "forward_fast"),
        "",
        subset_table(summary["evaluation"]["subsets"], "rollout_h4", "test", "forward_fast"),
        "",
        "## Decision Notes",
        "",
        decision_notes(summary),
        "",
    ]
    return "\n".join(lines)


def metric_table(metrics: dict[str, Any], metric_name: str) -> str:
    lines = ["| model | val | test | test vs identity | test vs no_action |", "|---|---:|---:|---:|---:|"]
    for name in sorted(metrics):
        val = metrics[name]["val"][metric_name]
        test = metrics[name]["test"][metric_name]
        gains = metrics[name]["test"].get("improvement_percent", {})
        vs_id = gains.get("identity", {}).get(metric_name)
        vs_no = gains.get("no_action", {}).get(metric_name)
        lines.append(f"| {name} | {val:.6f} | {test:.6f} | {fmt_pct(vs_id)} | {fmt_pct(vs_no)} |")
    return "\n".join(lines)


def latency_table(latency: dict[str, float]) -> str:
    lines = ["| model | ms / forward |", "|---|---:|"]
    for name, value in sorted(latency.items()):
        lines.append(f"| {name} | {value:.4f} |")
    return "\n".join(lines)


def subset_table(subsets: dict[str, Any], mode: str, split: str, subset: str) -> str:
    title = f"### {mode} {split} {subset}"
    lines = [title, "", "| model | count | NMSE | vs identity | vs no_action |", "|---|---:|---:|---:|---:|"]
    for name in sorted(subsets):
        payload = subsets[name][mode][split][subset]
        metrics = payload.get("metrics")
        if not metrics:
            lines.append(f"| {name} | {payload['count']} | skipped |  |  |")
            continue
        gains = payload.get("improvement_percent", {})
        lines.append(
            f"| {name} | {payload['count']} | {metrics['normalized_mse']:.6f} | "
            f"{fmt_pct(gains.get('identity', {}).get('normalized_mse'))} | "
            f"{fmt_pct(gains.get('no_action', {}).get('normalized_mse'))} |"
        )
    return "\n".join(lines)


def decision_notes(summary: dict[str, Any]) -> str:
    one = summary["evaluation"]["one_step"]
    roll = summary["evaluation"]["rollout_h4"]
    subsets = summary["evaluation"]["subsets"]
    candidates = ["full", "dx_dyaw"]
    notes = []
    for name in candidates:
        if name not in one:
            continue
        one_gain = one[name]["test"]["improvement_percent"].get("no_action", {}).get("normalized_mse")
        roll_gain = roll[name]["test"]["improvement_percent"].get("no_action", {}).get("normalized_mse")
        turn_payload = subsets[name]["one_step"]["test"]["turning_heavy"]
        turn_gain = None
        if turn_payload.get("metrics"):
            turn_gain = turn_payload.get("improvement_percent", {}).get("no_action", {}).get("normalized_mse")
        notes.append(
            f"- `{name}` test gains vs no_action: one-step={fmt_pct(one_gain)}, "
            f"H=4={fmt_pct(roll_gain)}, turning-heavy={fmt_pct(turn_gain)}"
        )
    notes.append(
        "- Proceed to `ActionFiLM3x3Lite` only if full or dx_dyaw beats no_action on test one-step, "
        "test H=4 rollout, and turning-heavy subsets without gains coming only from forward-fast samples."
    )
    return "\n".join(notes)


def fmt_pct(value: float | None) -> str:
    return "" if value is None else f"{value:.2f}%"


def print_summary(summary: dict[str, Any], report_path: Path, markdown_path: Path) -> None:
    print("action ablation summary")
    for name, metrics in summary["evaluation"]["one_step"].items():
        test = metrics["test"]["normalized_mse"]
        gain = metrics["test"].get("improvement_percent", {}).get("no_action", {}).get("normalized_mse")
        print(f"  {name}: test one-step nmse={test:.6f}, vs no_action={fmt_pct(gain)}")
    print(f"  wrote JSON: {report_path}")
    print(f"  wrote Markdown: {markdown_path}")


if __name__ == "__main__":
    main()
