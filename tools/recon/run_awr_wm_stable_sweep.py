#!/usr/bin/env python3
"""Run small AWR-WM-Stable objective sweeps without changing the backbone."""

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
import torch.nn.functional as F
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from recon_latents import ActionNormalizer, count_parameters, select_action_dims  # noqa: E402
from recon_latents.io import read_json, write_json  # noqa: E402
from run_latent_action_ablations import CachedLatentWindowDataset, make_subset_thresholds  # noqa: E402
from run_latent_warp_diagnostic import VariantSpec, build_model  # noqa: E402


CURRENT_BEST = {
    "name": "current_best_h4_rollout_loss",
    "checkpoint": "checkpoints/recon_latent_warp_rollout_loss/action_affine_warp_residual_full_lambda_0_5/best.pt",
    "known_test": {
        "h1_final_nmse": 0.312047,
        "h4_cumulative_nmse": 0.397360,
        "h4_final_nmse": 0.462502,
        "h8_cumulative_nmse": 0.458516,
        "h8_final_nmse": 0.557176,
        "h12_cumulative_nmse": 0.504784,
        "h12_final_nmse": 0.632046,
    },
}


@dataclass(frozen=True)
class ExperimentSpec:
    name: str
    lambda_h4: float
    lambda_h8: float
    norm_loss_weight: float
    turning_weight: float
    high_delta_weight: float
    max_sample_weight: float = 2.0


EXPERIMENTS = {
    "E1_mixed_h4_h8": ExperimentSpec(
        name="E1_mixed_h4_h8",
        lambda_h4=0.5,
        lambda_h8=0.25,
        norm_loss_weight=0.0,
        turning_weight=0.0,
        high_delta_weight=0.0,
    ),
    "E2_mixed_h4_h8_norm": ExperimentSpec(
        name="E2_mixed_h4_h8_norm",
        lambda_h4=0.5,
        lambda_h8=0.25,
        norm_loss_weight=0.05,
        turning_weight=0.0,
        high_delta_weight=0.0,
    ),
    "E3_mixed_h4_h8_turn_highdelta": ExperimentSpec(
        name="E3_mixed_h4_h8_turn_highdelta",
        lambda_h4=0.5,
        lambda_h8=0.25,
        norm_loss_weight=0.0,
        turning_weight=1.5,
        high_delta_weight=1.5,
    ),
}


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    train_device = choose_device(args.train_device)
    eval_device = choose_device(args.eval_device)
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    args.report_path.parent.mkdir(parents=True, exist_ok=True)

    current_record = load_checkpoint(args.current_checkpoint, eval_device)
    normalizer = current_record["normalizer"]
    spec = current_record["spec"]
    assert_existing_backbone(spec)

    norm_gate = read_norm_gate(args.norm_drift_report)
    experiments = select_experiments(args.experiments, norm_gate, args.include_norm_experiment)

    train_dataset = CachedLatentWindowDataset(args.latent_root, "train", args.history_len, args.rollout_horizon_train)
    val_h4 = CachedLatentWindowDataset(args.latent_root, "val", args.history_len, 4)
    val_h8 = CachedLatentWindowDataset(args.latent_root, "val", args.history_len, 8)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    val_loaders = {
        4: DataLoader(val_h4, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers),
        8: DataLoader(val_h8, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers),
    }
    train_thresholds = make_train_weight_thresholds(train_dataset)

    trained: dict[str, dict[str, Any]] = {}
    for experiment in experiments:
        trained[experiment.name] = train_experiment(
            experiment=experiment,
            normalizer=normalizer,
            hidden_dim=current_record["hidden_dim"],
            train_loader=train_loader,
            val_loaders=val_loaders,
            train_thresholds=train_thresholds,
            args=args,
            train_device=train_device,
        )
        if args.stop_after_first:
            break

    eval_records = {CURRENT_BEST["name"]: current_record}
    for name, record in trained.items():
        eval_records[name] = load_checkpoint(Path(record["checkpoint_path"]), eval_device)
    evaluation = evaluate_records(eval_records, args, eval_device)
    success = success_gates(evaluation, trained)
    summary = {
        "latent_root": str(args.latent_root),
        "current_checkpoint": str(args.current_checkpoint),
        "train_device": train_device,
        "eval_device": eval_device,
        "history_len": args.history_len,
        "rollout_horizon_train": args.rollout_horizon_train,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "seed": args.seed,
        "norm_gate": norm_gate,
        "train_weight_thresholds": train_thresholds,
        "experiments_requested": args.experiments,
        "experiments_run": list(trained),
        "experiments_skipped": skipped_experiments(args.experiments, experiments, norm_gate),
        "trained": {name: summarize_training(record) for name, record in trained.items()},
        "evaluation": evaluation,
        "success_gates": success,
        "best_stable_objective": choose_best_objective(success, evaluation),
        "current_best_reference": CURRENT_BEST,
    }
    write_json(args.report_path, summary)
    args.markdown_path.write_text(render_markdown(summary), encoding="utf-8")
    print_summary(summary, args.report_path, args.markdown_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--latent-root", type=Path, default=Path("data/processed/recon_dinov2_vits14_224"))
    parser.add_argument("--current-checkpoint", type=Path, default=Path(CURRENT_BEST["checkpoint"]))
    parser.add_argument("--history-len", type=int, default=1)
    parser.add_argument("--rollout-horizon-train", type=int, choices=[4, 8], default=8)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--hidden-dim", type=int, default=None)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--train-device", choices=["auto", "cuda", "mps", "cpu"], default="cpu")
    parser.add_argument("--eval-device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    parser.add_argument("--subset-min-count", type=int, default=16)
    parser.add_argument("--experiments", nargs="+", choices=sorted(EXPERIMENTS), default=list(EXPERIMENTS))
    parser.add_argument("--include-norm-experiment", choices=["auto", "always", "never"], default="auto")
    parser.add_argument("--norm-drift-report", type=Path, default=Path("reports/recon_dinov2/awr_wm_norm_drift.json"))
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints/recon_awr_wm_stable"))
    parser.add_argument("--report-path", type=Path, default=Path("reports/recon_dinov2/awr_wm_stable_sweep.json"))
    parser.add_argument("--markdown-path", type=Path, default=Path("reports/recon_dinov2/awr_wm_stable_sweep.md"))
    parser.add_argument("--stop-after-first", action="store_true")
    return parser.parse_args()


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
    hidden_dim = int(cfg["hidden_dim"])
    model = build_model(spec, hidden_dim).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    normalizer = ActionNormalizer.from_state_dict(checkpoint["action_normalizer"])
    return {
        "model": model,
        "normalizer": normalizer,
        "spec": spec,
        "hidden_dim": hidden_dim,
        "parameter_count": count_parameters(model),
        "checkpoint": checkpoint,
        "checkpoint_path": str(path),
    }


def assert_existing_backbone(spec: VariantSpec) -> None:
    if spec.name != "action_affine_warp_residual_full":
        raise ValueError(f"expected action_affine_warp_residual_full checkpoint, got {spec.name}")
    if spec.model_name != "action_affine_warp_residual" or spec.action_preset != "full":
        raise ValueError(f"unexpected current backbone config: {spec}")


def read_norm_gate(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"available": False, "allow_norm_loss": False, "reason": f"missing {path}"}
    report = read_json(path)
    test = report["splits"]["test"]
    details = {}
    allow = False
    for horizon_key in ["h8", "h12"]:
        if horizon_key not in test:
            continue
        none = test[horizon_key]["corrections"]["none"]["all"]["final_nmse"]["mean"]
        oracle = test[horizon_key]["corrections"]["oracle_true_norm"]["all"]["final_nmse"]["mean"]
        relative_improvement = (none - oracle) / max(abs(none), 1e-8)
        details[horizon_key] = {
            "none_final_nmse": none,
            "oracle_true_norm_final_nmse": oracle,
            "relative_improvement": relative_improvement,
            "passes_3pct_gate": bool(relative_improvement >= 0.03),
        }
        allow = allow or relative_improvement >= 0.03
    return {
        "available": True,
        "path": str(path),
        "allow_norm_loss": bool(allow),
        "details": details,
        "decision_rule": "allow norm loss if oracle-true-norm improves H=8 or H=12 final NMSE by at least 3% relative",
    }


def select_experiments(requested: list[str], norm_gate: dict[str, Any], include_norm: str) -> list[ExperimentSpec]:
    selected = []
    for name in requested:
        exp = EXPERIMENTS[name]
        if name == "E2_mixed_h4_h8_norm":
            if include_norm == "never":
                continue
            if include_norm == "auto" and not norm_gate.get("allow_norm_loss", False):
                continue
        selected.append(exp)
    return selected


def skipped_experiments(requested: list[str], selected: list[ExperimentSpec], norm_gate: dict[str, Any]) -> dict[str, str]:
    selected_names = {exp.name for exp in selected}
    skipped = {}
    for name in requested:
        if name in selected_names:
            continue
        if name == "E2_mixed_h4_h8_norm" and not norm_gate.get("allow_norm_loss", False):
            skipped[name] = "norm gate failed"
        else:
            skipped[name] = "not selected"
    return skipped


def make_train_weight_thresholds(dataset: CachedLatentWindowDataset) -> dict[str, float]:
    actions = dataset.all_actions()
    abs_dyaw_p75 = float(np.quantile(np.abs(actions[:, 2]), 0.75))
    final_delta = []
    loader = DataLoader(dataset, batch_size=64, shuffle=False, num_workers=0)
    for batch in loader:
        z_t = batch["z_t"].float()
        target = batch["z_future"][:, -1].float()
        final_delta.append(torch.linalg.vector_norm((target - z_t).flatten(1), dim=1).numpy())
    final_delta_values = np.concatenate(final_delta)
    return {
        "turning_abs_dyaw_p75": abs_dyaw_p75,
        "high_delta_final_norm_p75": float(np.quantile(final_delta_values, 0.75)),
    }


def train_experiment(
    experiment: ExperimentSpec,
    normalizer: ActionNormalizer,
    hidden_dim: int,
    train_loader: DataLoader,
    val_loaders: dict[int, DataLoader],
    train_thresholds: dict[str, float],
    args: argparse.Namespace,
    train_device: str,
) -> dict[str, Any]:
    set_seed(args.seed)
    actual_hidden_dim = hidden_dim if args.hidden_dim is None else int(args.hidden_dim)
    spec = VariantSpec("action_affine_warp_residual_full", "action_affine_warp_residual", "full")
    model = build_model(spec, actual_hidden_dim).to(train_device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    best_state: dict[str, torch.Tensor] | None = None
    best_val_score = float("inf")
    history = []
    start = time.perf_counter()
    print(f"training {experiment.name} on {train_device}")
    for epoch in range(1, args.epochs + 1):
        train_metrics = train_epoch(model, normalizer, spec, experiment, train_loader, train_thresholds, train_device, optimizer)
        val_h4 = evaluate_quick(model, normalizer, spec, val_loaders[4], train_device)
        val_h8 = evaluate_quick(model, normalizer, spec, val_loaders[8], train_device)
        val_score = val_h4["cumulative_nmse"] + val_h8["cumulative_nmse"]
        row = {
            "epoch": epoch,
            "train": train_metrics,
            "val_h4": val_h4,
            "val_h8": val_h8,
            "val_score": val_score,
            "elapsed_sec": time.perf_counter() - start,
        }
        history.append(row)
        print(
            f"{experiment.name} epoch {epoch:03d} "
            f"loss={train_metrics['loss']:.6f} "
            f"valH4={val_h4['cumulative_nmse']:.6f}/{val_h4['final_nmse']:.6f} "
            f"valH8={val_h8['cumulative_nmse']:.6f}/{val_h8['final_nmse']:.6f}"
        )
        if val_score < best_val_score:
            best_val_score = val_score
            best_state = copy.deepcopy(model.state_dict())
    if best_state is None:
        raise RuntimeError(f"no best state captured for {experiment.name}")
    checkpoint = {
        "model_state": best_state,
        "model_config": {
            "variant": spec.name,
            "model": spec.model_name,
            "hidden_dim": actual_hidden_dim,
            "action_preset": spec.action_preset,
        },
        "action_normalizer": normalizer.state_dict(),
        "variant": spec.name,
        "run_name": experiment.name,
        "experiment": experiment.__dict__,
        "history": history,
        "best_val_score_h4_plus_h8": best_val_score,
        "train_objective": "L_1step + lambda_h4 * L_rollout_H4 + lambda_h8 * L_rollout_H8 + norm_loss_weight * L_norm",
    }
    path = args.checkpoint_dir / experiment.name / "best.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, path)
    elapsed = time.perf_counter() - start
    return {
        "checkpoint_path": str(path),
        "parameter_count": count_parameters(model),
        "training_time_sec": elapsed,
        "checkpoint": checkpoint,
    }


def train_epoch(
    model: torch.nn.Module,
    normalizer: ActionNormalizer,
    spec: VariantSpec,
    experiment: ExperimentSpec,
    loader: DataLoader,
    thresholds: dict[str, float],
    device: str,
    optimizer: torch.optim.Optimizer,
) -> dict[str, float]:
    model.train()
    totals = RunningTotals()
    for batch in loader:
        z_t, actions, target, raw_actions = prepare_rollout_batch(batch, normalizer, spec, device)
        pred = model.rollout(z_t, actions)
        loss_terms = rollout_losses(pred, target)
        norm_loss = norm_ratio_loss(pred, target)
        weights, weight_info = sample_weights(raw_actions, z_t, target, experiment, thresholds)
        sample_loss = (
            loss_terms["step_loss"][:, 0]
            + experiment.lambda_h4 * loss_terms["step_loss"][:, :4].mean(dim=1)
            + experiment.lambda_h8 * loss_terms["step_loss"][:, :8].mean(dim=1)
            + experiment.norm_loss_weight * norm_loss
        )
        weighted_loss = (sample_loss * weights).sum() / weights.sum().clamp_min(1e-8)
        optimizer.zero_grad(set_to_none=True)
        weighted_loss.backward()
        optimizer.step()
        totals.update(
            {
                "loss": weighted_loss,
                "one_step_nmse": loss_terms["step_nmse"][:, 0].mean(),
                "h4_nmse": loss_terms["step_nmse"][:, :4].mean(),
                "h8_nmse": loss_terms["step_nmse"][:, :8].mean(),
                "norm_loss": norm_loss.mean(),
                "sample_weight_mean": weights.mean(),
                "turning_weighted_fraction": weight_info["turning_fraction"],
                "high_delta_weighted_fraction": weight_info["high_delta_fraction"],
            },
            n=len(z_t),
        )
    return totals.compute()


def sample_weights(
    raw_actions: torch.Tensor,
    z_t: torch.Tensor,
    target: torch.Tensor,
    experiment: ExperimentSpec,
    thresholds: dict[str, float],
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    weights = torch.ones(raw_actions.shape[0], device=raw_actions.device, dtype=raw_actions.dtype)
    max_abs_dyaw = torch.abs(raw_actions[:, :, 2]).max(dim=1).values
    final_delta = torch.linalg.vector_norm((target[:, -1] - z_t).flatten(1), dim=1)
    turning = max_abs_dyaw >= thresholds["turning_abs_dyaw_p75"]
    high_delta = final_delta >= thresholds["high_delta_final_norm_p75"]
    if experiment.turning_weight > 0:
        weights = torch.where(turning, weights * experiment.turning_weight, weights)
    if experiment.high_delta_weight > 0:
        weights = torch.where(high_delta, weights * experiment.high_delta_weight, weights)
    weights = torch.clamp(weights, max=experiment.max_sample_weight)
    return weights, {
        "turning_fraction": turning.float().mean(),
        "high_delta_fraction": high_delta.float().mean(),
    }


def norm_ratio_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    pred_norm = torch.linalg.vector_norm(pred.flatten(2), dim=2)
    target_norm = torch.linalg.vector_norm(target.flatten(2), dim=2).clamp_min(1e-8)
    return ((pred_norm / target_norm - 1.0) ** 2).mean(dim=1)


def rollout_losses(pred: torch.Tensor, target: torch.Tensor) -> dict[str, torch.Tensor]:
    mse = (pred - target).square().mean(dim=(2, 3, 4))
    denom = target.square().mean(dim=(2, 3, 4)).clamp_min(1e-8)
    nmse = mse / denom
    cosine = 1.0 - F.cosine_similarity(pred.flatten(2), target.flatten(2), dim=2)
    return {
        "step_mse": mse,
        "step_nmse": nmse,
        "step_cosine": cosine,
        "step_loss": nmse + cosine,
    }


def prepare_rollout_batch(
    batch: dict[str, Any],
    normalizer: ActionNormalizer,
    spec: VariantSpec,
    device: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    z_t = batch["z_t"].to(device=device, dtype=torch.float32)
    target = batch["z_future"].to(device=device, dtype=torch.float32)
    raw_actions = batch["actions"].to(device=device, dtype=torch.float32)
    actions = normalizer.transform(select_action_dims(raw_actions, spec.action_preset))
    return z_t, actions, target, raw_actions


@torch.no_grad()
def evaluate_quick(
    model: torch.nn.Module,
    normalizer: ActionNormalizer,
    spec: VariantSpec,
    loader: DataLoader,
    device: str,
) -> dict[str, float]:
    model.eval()
    rows = []
    for batch in loader:
        z_t, actions, target, _ = prepare_rollout_batch(batch, normalizer, spec, device)
        pred = model.rollout(z_t, actions)
        metrics = rollout_losses(pred, target)
        rows.append(
            torch.stack(
                [
                    metrics["step_nmse"].mean(dim=1),
                    metrics["step_nmse"][:, -1],
                    metrics["step_cosine"].mean(dim=1),
                ],
                dim=1,
            ).cpu()
        )
    merged = torch.cat(rows, dim=0).numpy()
    return {
        "cumulative_nmse": float(merged[:, 0].mean()),
        "final_nmse": float(merged[:, 1].mean()),
        "cosine_distance": float(merged[:, 2].mean()),
    }


def evaluate_records(records: dict[str, dict[str, Any]], args: argparse.Namespace, device: str) -> dict[str, Any]:
    datasets = {
        split: {
            horizon: CachedLatentWindowDataset(args.latent_root, split, args.history_len, horizon)
            for horizon in [1, 4, 8, 12]
        }
        for split in ["val", "test"]
    }
    action_thresholds = {
        split: make_subset_thresholds(datasets[split][1].all_actions())
        for split in ["val", "test"]
    }
    delta_thresholds = {
        split: {
            horizon: final_delta_threshold(datasets[split][horizon])
            for horizon in [1, 4, 8, 12]
        }
        for split in ["val", "test"]
    }
    out: dict[str, Any] = {
        "action_thresholds": action_thresholds,
        "delta_thresholds": delta_thresholds,
        "models": {},
    }
    for model_name, record in records.items():
        out["models"][model_name] = {"parameter_count": int(record["parameter_count"]), "splits": {}}
        for split in ["val", "test"]:
            out["models"][model_name]["splits"][split] = {}
            for horizon in [1, 4, 8, 12]:
                loader = DataLoader(
                    datasets[split][horizon],
                    batch_size=args.batch_size,
                    shuffle=False,
                    num_workers=args.num_workers,
                )
                out["models"][model_name]["splits"][split][f"h{horizon}"] = evaluate_horizon(
                    record=record,
                    loader=loader,
                    action_thresholds=action_thresholds[split],
                    delta_threshold=delta_thresholds[split][horizon],
                    subset_min_count=args.subset_min_count,
                    device=device,
                )
    return out


def final_delta_threshold(dataset: CachedLatentWindowDataset) -> float:
    loader = DataLoader(dataset, batch_size=64, shuffle=False, num_workers=0)
    values = []
    for batch in loader:
        z_t = batch["z_t"].float()
        target = batch["z_future"][:, -1].float()
        values.append(torch.linalg.vector_norm((target - z_t).flatten(1), dim=1).numpy())
    return float(np.median(np.concatenate(values)))


@torch.no_grad()
def evaluate_horizon(
    record: dict[str, Any],
    loader: DataLoader,
    action_thresholds: dict[str, float],
    delta_threshold: float,
    subset_min_count: int,
    device: str,
) -> dict[str, Any]:
    model = record["model"]
    normalizer = record["normalizer"]
    spec = record["spec"]
    model.eval()
    rows: list[dict[str, Any]] = []
    for batch in loader:
        z_t, actions, target, raw_actions = prepare_rollout_batch(batch, normalizer, spec, device)
        pred = model.rollout(z_t, actions)
        batch_rows = collect_window_rows(
            pred=pred,
            target=target,
            z_t=z_t,
            raw_actions=raw_actions,
            normalizer=normalizer,
            action_thresholds=action_thresholds,
            delta_threshold=delta_threshold,
            trajectory_ids=batch["trajectory_id"],
            timesteps=batch["timestep"],
        )
        rows.extend(batch_rows)
    return summarize_rows(rows, subset_min_count)


def collect_window_rows(
    pred: torch.Tensor,
    target: torch.Tensor,
    z_t: torch.Tensor,
    raw_actions: torch.Tensor,
    normalizer: ActionNormalizer,
    action_thresholds: dict[str, float],
    delta_threshold: float,
    trajectory_ids: list[str],
    timesteps: torch.Tensor,
) -> list[dict[str, Any]]:
    metrics = rollout_losses(pred, target)
    identity = z_t[:, None].expand_as(target)
    identity_metrics = rollout_losses(identity, target)
    pred_norm_final = torch.linalg.vector_norm(pred[:, -1].flatten(1), dim=1)
    true_norm_final = torch.linalg.vector_norm(target[:, -1].flatten(1), dim=1).clamp_min(1e-8)
    final_norm_ratio = pred_norm_final / true_norm_final
    delta_mse = ((pred - z_t[:, None]) - (target - z_t[:, None])).square().mean(dim=(2, 3, 4))
    final_delta = torch.linalg.vector_norm((target[:, -1] - z_t).flatten(1), dim=1)
    action_z = torch.as_tensor(normalizer.transform(raw_actions.detach().cpu().numpy()), device=raw_actions.device)
    action_z_max = torch.abs(action_z).amax(dim=(1, 2))
    max_abs_dyaw = torch.abs(raw_actions[:, :, 2]).max(dim=1).values
    mean_dx = raw_actions[:, :, 0].mean(dim=1)
    turning = max_abs_dyaw >= action_thresholds["abs_dyaw_p75"]
    strongest = max_abs_dyaw >= action_thresholds["abs_dyaw_p90"]
    forward_slow = mean_dx <= action_thresholds["dx_p25"]
    forward_fast = mean_dx >= action_thresholds["dx_p75"]
    high_delta = final_delta >= delta_threshold
    action_outlier = action_z_max >= 3.0
    out = []
    for i in range(pred.shape[0]):
        out.append(
            {
                "trajectory_id": str(trajectory_ids[i]),
                "timestep": int(timesteps[i]),
                "cumulative_nmse": float(metrics["step_nmse"][i].mean().cpu()),
                "final_nmse": float(metrics["step_nmse"][i, -1].cpu()),
                "cumulative_mse": float(metrics["step_mse"][i].mean().cpu()),
                "final_mse": float(metrics["step_mse"][i, -1].cpu()),
                "cumulative_delta_mse": float(delta_mse[i].mean().cpu()),
                "final_delta_mse": float(delta_mse[i, -1].cpu()),
                "cumulative_cosine_distance": float(metrics["step_cosine"][i].mean().cpu()),
                "final_cosine_distance": float(metrics["step_cosine"][i, -1].cpu()),
                "final_norm_ratio": float(final_norm_ratio[i].cpu()),
                "identity_cumulative_nmse": float(identity_metrics["step_nmse"][i].mean().cpu()),
                "identity_final_nmse": float(identity_metrics["step_nmse"][i, -1].cpu()),
                "worse_than_identity_cumulative": bool(metrics["step_nmse"][i].mean() > identity_metrics["step_nmse"][i].mean()),
                "worse_than_identity_final": bool(metrics["step_nmse"][i, -1] > identity_metrics["step_nmse"][i, -1]),
                "turning_heavy": bool(turning[i].cpu()),
                "strongest_turn": bool(strongest[i].cpu()),
                "forward_slow": bool(forward_slow[i].cpu()),
                "forward_fast": bool(forward_fast[i].cpu()),
                "high_latent_delta": bool(high_delta[i].cpu()),
                "low_latent_delta": bool((~high_delta)[i].cpu()),
                "action_outlier": bool(action_outlier[i].cpu()),
                "max_abs_dyaw": float(max_abs_dyaw[i].cpu()),
                "mean_dx": float(mean_dx[i].cpu()),
                "final_latent_delta_norm": float(final_delta[i].cpu()),
                "action_z_max": float(action_z_max[i].cpu()),
            }
        )
    return out


def summarize_rows(rows: list[dict[str, Any]], subset_min_count: int) -> dict[str, Any]:
    subsets = {
        "all": np.ones(len(rows), dtype=bool),
        "turning_heavy": np.asarray([row["turning_heavy"] for row in rows], dtype=bool),
        "strongest_turn": np.asarray([row["strongest_turn"] for row in rows], dtype=bool),
        "forward_slow": np.asarray([row["forward_slow"] for row in rows], dtype=bool),
        "forward_fast": np.asarray([row["forward_fast"] for row in rows], dtype=bool),
        "high_latent_delta": np.asarray([row["high_latent_delta"] for row in rows], dtype=bool),
        "low_latent_delta": np.asarray([row["low_latent_delta"] for row in rows], dtype=bool),
        "action_outlier": np.asarray([row["action_outlier"] for row in rows], dtype=bool),
    }
    return {
        "count": len(rows),
        "metrics": metric_summary(rows),
        "subsets": {
            name: subset_summary(rows, mask, subset_min_count)
            for name, mask in subsets.items()
        },
        "top20_final_failures": top_failure_summary(rows, "final_nmse"),
        "top20_cumulative_failures": top_failure_summary(rows, "cumulative_nmse"),
    }


def metric_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "cumulative_nmse": stats([row["cumulative_nmse"] for row in rows]),
        "final_nmse": stats([row["final_nmse"] for row in rows]),
        "cumulative_mse": stats([row["cumulative_mse"] for row in rows]),
        "final_mse": stats([row["final_mse"] for row in rows]),
        "cumulative_delta_mse": stats([row["cumulative_delta_mse"] for row in rows]),
        "final_delta_mse": stats([row["final_delta_mse"] for row in rows]),
        "cumulative_cosine_distance": stats([row["cumulative_cosine_distance"] for row in rows]),
        "final_cosine_distance": stats([row["final_cosine_distance"] for row in rows]),
        "final_norm_ratio": stats([row["final_norm_ratio"] for row in rows]),
        "worse_than_identity_cumulative_fraction": float(np.mean([row["worse_than_identity_cumulative"] for row in rows])),
        "worse_than_identity_final_fraction": float(np.mean([row["worse_than_identity_final"] for row in rows])),
    }


def subset_summary(rows: list[dict[str, Any]], mask: np.ndarray, subset_min_count: int) -> dict[str, Any]:
    selected = [row for row, keep in zip(rows, mask, strict=True) if keep]
    if len(selected) < subset_min_count:
        return {"count": len(selected), "metrics": None, "skipped_reason": "too few samples"}
    return {"count": len(selected), "metrics": metric_summary(selected), "skipped_reason": None}


def top_failure_summary(rows: list[dict[str, Any]], key: str) -> dict[str, Any]:
    selected = sorted(rows, key=lambda row: row[key], reverse=True)[: min(20, len(rows))]
    if not selected:
        return {"count": 0}
    trajectory_counts: dict[str, int] = {}
    for row in selected:
        trajectory_counts[row["trajectory_id"]] = trajectory_counts.get(row["trajectory_id"], 0) + 1
    return {
        "count": len(selected),
        "mean_error": float(np.mean([row[key] for row in selected])),
        "turning_heavy_fraction": float(np.mean([row["turning_heavy"] for row in selected])),
        "strongest_turn_fraction": float(np.mean([row["strongest_turn"] for row in selected])),
        "action_outlier_fraction": float(np.mean([row["action_outlier"] for row in selected])),
        "high_latent_delta_fraction": float(np.mean([row["high_latent_delta"] for row in selected])),
        "trajectory_counts": dict(sorted(trajectory_counts.items(), key=lambda item: (-item[1], item[0]))),
    }


def stats(values: list[float] | np.ndarray) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std()),
        "min": float(arr.min()),
        "p50": float(np.quantile(arr, 0.50)),
        "p90": float(np.quantile(arr, 0.90)),
        "max": float(arr.max()),
    }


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


def success_gates(evaluation: dict[str, Any], trained: dict[str, dict[str, Any]]) -> dict[str, Any]:
    base = evaluation["models"][CURRENT_BEST["name"]]["splits"]["test"]
    gates = {}
    for name, record in trained.items():
        model = evaluation["models"][name]["splits"]["test"]
        exp = record["checkpoint"]["experiment"]
        h8_cum_delta = relative_delta(model["h8"]["metrics"]["cumulative_nmse"]["mean"], base["h8"]["metrics"]["cumulative_nmse"]["mean"])
        h8_final_delta = relative_delta(model["h8"]["metrics"]["final_nmse"]["mean"], base["h8"]["metrics"]["final_nmse"]["mean"])
        h12_final_delta = relative_delta(model["h12"]["metrics"]["final_nmse"]["mean"], base["h12"]["metrics"]["final_nmse"]["mean"])
        h4_final_delta = relative_delta(model["h4"]["metrics"]["final_nmse"]["mean"], base["h4"]["metrics"]["final_nmse"]["mean"])
        h1_final_delta = relative_delta(model["h1"]["metrics"]["final_nmse"]["mean"], base["h1"]["metrics"]["final_nmse"]["mean"])
        turning_h8_delta = relative_delta(
            model["h8"]["subsets"]["turning_heavy"]["metrics"]["final_nmse"]["mean"],
            base["h8"]["subsets"]["turning_heavy"]["metrics"]["final_nmse"]["mean"],
        )
        strongest_h8_delta = relative_delta(
            model["h8"]["subsets"]["strongest_turn"]["metrics"]["final_nmse"]["mean"],
            base["h8"]["subsets"]["strongest_turn"]["metrics"]["final_nmse"]["mean"],
        )
        norm_improved = abs(1.0 - model["h8"]["metrics"]["final_norm_ratio"]["mean"]) < abs(
            1.0 - base["h8"]["metrics"]["final_norm_ratio"]["mean"]
        )
        gates[name] = {
            "h8_cumulative_relative_delta": h8_cum_delta,
            "h8_final_relative_delta": h8_final_delta,
            "h12_final_relative_delta": h12_final_delta,
            "h4_final_relative_delta": h4_final_delta,
            "h1_final_relative_delta": h1_final_delta,
            "turning_h8_final_relative_delta": turning_h8_delta,
            "strongest_h8_final_relative_delta": strongest_h8_delta,
            "h8_improves": bool(h8_cum_delta < 0.0 or h8_final_delta < 0.0),
            "h12_not_worse_1pct": bool(h12_final_delta <= 0.01),
            "h4_not_materially_worse_1pct": bool(h4_final_delta <= 0.01),
            "one_step_not_severely_worse_5pct": bool(h1_final_delta <= 0.05),
            "turning_or_strongest_improves": bool(turning_h8_delta < 0.0 or strongest_h8_delta < 0.0),
            "norm_ratio_improves_if_used": bool(norm_improved if exp["norm_loss_weight"] > 0 else True),
        }
        gates[name]["useful"] = bool(
            gates[name]["h8_improves"]
            and gates[name]["h12_not_worse_1pct"]
            and gates[name]["h4_not_materially_worse_1pct"]
            and gates[name]["one_step_not_severely_worse_5pct"]
            and gates[name]["turning_or_strongest_improves"]
            and gates[name]["norm_ratio_improves_if_used"]
        )
    return gates


def relative_delta(value: float, reference: float) -> float:
    return (value - reference) / max(abs(reference), 1e-8)


def choose_best_objective(success: dict[str, Any], evaluation: dict[str, Any]) -> dict[str, Any]:
    useful = [name for name, gate in success.items() if gate["useful"]]
    if not useful:
        return {
            "name": None,
            "decision": "no stable objective passed the usefulness gate",
            "recommendation": "try Solution 2 later: SE(2) warp, mixture-of-warps, dynamic filter residual, or history context",
        }
    best = min(
        useful,
        key=lambda name: evaluation["models"][name]["splits"]["test"]["h8"]["metrics"]["final_nmse"]["mean"],
    )
    return {
        "name": best,
        "decision": "stable objective passed the usefulness gate",
        "recommendation": "use this objective as the next AWR-WM-Stable checkpoint candidate",
    }


def summarize_training(record: dict[str, Any]) -> dict[str, Any]:
    checkpoint = record["checkpoint"]
    return {
        "checkpoint_path": record["checkpoint_path"],
        "parameter_count": record["parameter_count"],
        "training_time_sec": record["training_time_sec"],
        "experiment": checkpoint["experiment"],
        "best_val_score_h4_plus_h8": checkpoint["best_val_score_h4_plus_h8"],
        "history": checkpoint["history"],
    }


def render_markdown(summary: dict[str, Any]) -> str:
    models = [CURRENT_BEST["name"]] + summary["experiments_run"]
    lines = [
        "# AWR-WM-Stable Sweep",
        "",
        f"Train device: `{summary['train_device']}`",
        f"Eval device: `{summary['eval_device']}`",
        f"Epochs: `{summary['epochs']}`",
        f"Batch size: `{summary['batch_size']}`",
        f"Norm-loss gate passed: `{summary['norm_gate'].get('allow_norm_loss', False)}`",
        "",
        "## Norm Gate",
        "",
        norm_gate_table(summary["norm_gate"]),
        "",
        "## Test Overall",
        "",
        "| model | H1 final | H4 cum | H4 final | H8 cum | H8 final | H12 cum | H12 final | H8 norm ratio |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for model in models:
        test = summary["evaluation"]["models"][model]["splits"]["test"]
        lines.append(
            f"| {model} | "
            f"{test['h1']['metrics']['final_nmse']['mean']:.6f} | "
            f"{test['h4']['metrics']['cumulative_nmse']['mean']:.6f} | "
            f"{test['h4']['metrics']['final_nmse']['mean']:.6f} | "
            f"{test['h8']['metrics']['cumulative_nmse']['mean']:.6f} | "
            f"{test['h8']['metrics']['final_nmse']['mean']:.6f} | "
            f"{test['h12']['metrics']['cumulative_nmse']['mean']:.6f} | "
            f"{test['h12']['metrics']['final_nmse']['mean']:.6f} | "
            f"{test['h8']['metrics']['final_norm_ratio']['mean']:.6f} |"
        )
    lines.extend([
        "",
        "## Test Subsets",
        "",
        "| model | horizon | turning final | strongest final | slow final | fast final | high-delta final | low-delta final |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for model in models:
        test = summary["evaluation"]["models"][model]["splits"]["test"]
        for horizon_key in ["h4", "h8"]:
            subsets = test[horizon_key]["subsets"]
            lines.append(
                f"| {model} | {horizon_key[1:]} | "
                f"{subset_final(subsets, 'turning_heavy')} | "
                f"{subset_final(subsets, 'strongest_turn')} | "
                f"{subset_final(subsets, 'forward_slow')} | "
                f"{subset_final(subsets, 'forward_fast')} | "
                f"{subset_final(subsets, 'high_latent_delta')} | "
                f"{subset_final(subsets, 'low_latent_delta')} |"
            )
    lines.extend([
        "",
        "## Gates",
        "",
        "| model | useful | H8 improves | H12 ok | H4 ok | one-step ok | turn/strong improve |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for model, gate in summary["success_gates"].items():
        lines.append(
            f"| {model} | {gate['useful']} | {gate['h8_improves']} | {gate['h12_not_worse_1pct']} | "
            f"{gate['h4_not_materially_worse_1pct']} | {gate['one_step_not_severely_worse_5pct']} | "
            f"{gate['turning_or_strongest_improves']} |"
        )
    lines.extend([
        "",
        "## Training Time",
        "",
        "| model | seconds | checkpoint |",
        "|---|---:|---|",
    ])
    for model, record in summary["trained"].items():
        lines.append(f"| {model} | {record['training_time_sec']:.2f} | `{record['checkpoint_path']}` |")
    lines.extend([
        "",
        "## Decision",
        "",
        f"- Best stable objective: `{summary['best_stable_objective']['name']}`",
        f"- Decision: {summary['best_stable_objective']['decision']}",
        f"- Recommendation: {summary['best_stable_objective']['recommendation']}",
    ])
    return "\n".join(lines) + "\n"


def norm_gate_table(gate: dict[str, Any]) -> str:
    if not gate.get("available"):
        return f"Norm drift report unavailable: `{gate.get('reason')}`"
    lines = ["| horizon | none final | oracle final | relative improvement | passes gate |", "|---|---:|---:|---:|---:|"]
    for horizon, row in gate["details"].items():
        lines.append(
            f"| {horizon} | {row['none_final_nmse']:.6f} | {row['oracle_true_norm_final_nmse']:.6f} | "
            f"{row['relative_improvement']:.6f} | {row['passes_3pct_gate']} |"
        )
    return "\n".join(lines)


def subset_final(subsets: dict[str, Any], name: str) -> str:
    row = subsets[name]
    if not row.get("metrics"):
        return "n/a"
    return f"{row['metrics']['final_nmse']['mean']:.6f}"


def print_summary(summary: dict[str, Any], report_path: Path, markdown_path: Path) -> None:
    print("AWR-WM-Stable sweep")
    print("  norm gate allow_norm_loss:", summary["norm_gate"].get("allow_norm_loss", False))
    print("  experiments run:", ", ".join(summary["experiments_run"]) or "none")
    for model in [CURRENT_BEST["name"]] + summary["experiments_run"]:
        test = summary["evaluation"]["models"][model]["splits"]["test"]
        print(
            f"  {model}: "
            f"H4={test['h4']['metrics']['cumulative_nmse']['mean']:.6f}/{test['h4']['metrics']['final_nmse']['mean']:.6f} "
            f"H8={test['h8']['metrics']['cumulative_nmse']['mean']:.6f}/{test['h8']['metrics']['final_nmse']['mean']:.6f} "
            f"H12={test['h12']['metrics']['cumulative_nmse']['mean']:.6f}/{test['h12']['metrics']['final_nmse']['mean']:.6f}"
        )
    print("  best:", summary["best_stable_objective"])
    print(f"  wrote JSON: {report_path}")
    print(f"  wrote Markdown: {markdown_path}")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


if __name__ == "__main__":
    main()
