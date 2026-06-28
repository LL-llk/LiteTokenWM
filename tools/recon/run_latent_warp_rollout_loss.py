#!/usr/bin/env python3
"""Train Action-Warp-Residual models with mixed one-step and H=4 rollout loss."""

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

from recon_latents import ActionNormalizer, IdentityBaseline, count_parameters, select_action_dims  # noqa: E402
from recon_latents.io import read_json, write_json  # noqa: E402
from run_latent_action_ablations import CachedLatentWindowDataset, make_subset_thresholds  # noqa: E402
from run_latent_warp_diagnostic import (  # noqa: E402
    CRITICAL_BASELINES,
    MetricTotals,
    VariantSpec,
    build_model,
    choose_device,
    evaluate_rollout,
    evaluate_step,
    evaluate_subsets,
    latent_metrics,
    measure_latency,
    prepare_actions,
)


PREVIOUS_WARP = {
    "action_affine_warp_residual_full": {
        "one_step_test_nmse": 0.310842,
        "h4_test_nmse": 0.407421,
        "turning_h4_nmse": 0.471021,
        "strongest_h4_nmse": 0.493009,
    },
    "action_affine_warp_residual_dx_dyaw": {
        "one_step_test_nmse": 0.319457,
        "h4_test_nmse": 0.423092,
        "turning_h4_nmse": 0.488184,
        "strongest_h4_nmse": 0.511764,
    },
}


VARIANT_SPECS = {
    "action_affine_warp_residual_full": VariantSpec(
        "action_affine_warp_residual_full",
        "action_affine_warp_residual",
        "full",
    ),
    "action_affine_warp_residual_dx_dyaw": VariantSpec(
        "action_affine_warp_residual_dx_dyaw",
        "action_affine_warp_residual",
        "dx_dyaw",
    ),
}


@dataclass(frozen=True)
class RunSpec:
    variant: str
    lambda_rollout: float

    @property
    def name(self) -> str:
        token = str(self.lambda_rollout).replace(".", "_")
        return f"{self.variant}_lambda_{token}"


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = choose_device(args.device)
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    args.report_path.parent.mkdir(parents=True, exist_ok=True)

    train_roll = CachedLatentWindowDataset(args.latent_root, "train", args.history_len, args.rollout_horizon)
    val_one = CachedLatentWindowDataset(args.latent_root, "val", args.history_len, 1)
    test_one = CachedLatentWindowDataset(args.latent_root, "test", args.history_len, 1)
    val_roll = CachedLatentWindowDataset(args.latent_root, "val", args.history_len, args.rollout_horizon)
    test_roll = CachedLatentWindowDataset(args.latent_root, "test", args.history_len, args.rollout_horizon)

    loaders = {
        "train_roll": DataLoader(train_roll, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers),
        "val_one": DataLoader(val_one, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers),
        "test_one": DataLoader(test_one, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers),
        "val_roll": DataLoader(val_roll, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers),
        "test_roll": DataLoader(test_roll, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers),
    }
    thresholds = {
        "val": make_subset_thresholds(val_one.all_actions()),
        "test": make_subset_thresholds(test_one.all_actions()),
    }

    run_specs = [
        RunSpec(variant=variant, lambda_rollout=float(lambda_rollout))
        for variant in args.variants
        for lambda_rollout in args.lambda_rollout
    ]
    trained = {
        spec.name: train_run(spec, loaders, args, device)
        for spec in run_specs
    }
    models = {
        "identity": {"model": IdentityBaseline().to(device), "normalizer": None, "spec": None, "parameter_count": 0}
    }
    models.update({name: load_trained(record, device) for name, record in trained.items()})

    evaluation = evaluate_models(models, loaders, thresholds, args, device)
    summary = {
        "latent_root": str(args.latent_root),
        "device": device,
        "history_len": args.history_len,
        "rollout_horizon": args.rollout_horizon,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lambda_rollout_values": [float(v) for v in args.lambda_rollout],
        "trained": {name: summarize_training(record) for name, record in trained.items()},
        "evaluation": evaluation,
        "previous_warp": PREVIOUS_WARP,
        "critical_baselines": CRITICAL_BASELINES,
    }
    summary["success_gates"] = success_gates(summary)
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
    parser.add_argument("--lambda-rollout", type=float, nargs="+", default=[0.25, 0.5])
    parser.add_argument("--variants", nargs="+", choices=sorted(VARIANT_SPECS), default=["action_affine_warp_residual_full"])
    parser.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--subset-min-count", type=int, default=16)
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints/recon_latent_warp_rollout_loss"))
    parser.add_argument("--report-path", type=Path, default=Path("reports/recon_dinov2/warp_rollout_loss_metrics.json"))
    parser.add_argument("--markdown-path", type=Path, default=Path("reports/recon_dinov2/warp_rollout_loss_summary.md"))
    return parser.parse_args()


def train_run(
    run_spec: RunSpec,
    loaders: dict[str, DataLoader],
    args: argparse.Namespace,
    device: str,
) -> dict[str, Any]:
    spec = VARIANT_SPECS[run_spec.variant]
    set_seed(args.seed)
    model = build_model(spec, args.hidden_dim).to(device)
    normalizer = fit_action_normalizer(args.latent_root, spec.action_preset)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    best_state = None
    best_val_h4_nmse = float("inf")
    history = []
    start = time.perf_counter()
    print(f"training {run_spec.name} (device={device}, lambda_rollout={run_spec.lambda_rollout})")
    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch_mixed(model, loaders["train_roll"], normalizer, spec, run_spec.lambda_rollout, device, optimizer)
        val_one = evaluate_step(model, loaders["val_one"], normalizer, spec, device)
        val_h4 = evaluate_rollout(model, loaders["val_roll"], normalizer, spec, device)
        row = {
            "epoch": epoch,
            "train": train_metrics,
            "val_one": val_one,
            "val_h4": val_h4,
            "elapsed_sec": time.perf_counter() - start,
        }
        history.append(row)
        print(
            f"{run_spec.name} epoch {epoch:03d} "
            f"train total={train_metrics['loss']:.6f} "
            f"val1 nmse={val_one['normalized_mse']:.6f} "
            f"valH4 nmse={val_h4['normalized_mse']:.6f}"
        )
        if val_h4["normalized_mse"] < best_val_h4_nmse:
            best_val_h4_nmse = val_h4["normalized_mse"]
            best_state = copy.deepcopy(model.state_dict())
    if best_state is None:
        raise RuntimeError(f"no best checkpoint captured for {run_spec.name}")
    checkpoint = {
        "model_state": best_state,
        "model_config": model_config(spec, args.hidden_dim),
        "action_normalizer": normalizer.state_dict(),
        "variant": spec.name,
        "run_name": run_spec.name,
        "lambda_rollout": run_spec.lambda_rollout,
        "history": history,
        "best_val_h4_normalized_mse": best_val_h4_nmse,
        "train_objective": "L_1step + lambda_rollout * mean_h L_rollout_h, each L = normalized_mse + cosine_distance",
    }
    path = args.checkpoint_dir / run_spec.name / "best.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, path)
    return {
        "spec": spec,
        "run_spec": run_spec,
        "checkpoint": checkpoint,
        "checkpoint_path": str(path),
        "parameter_count": count_parameters(model),
        "training_time_sec": time.perf_counter() - start,
    }


def run_epoch_mixed(
    model: torch.nn.Module,
    loader: DataLoader,
    normalizer: ActionNormalizer,
    spec: VariantSpec,
    lambda_rollout: float,
    device: str,
    optimizer: torch.optim.Optimizer,
) -> dict[str, float]:
    model.train()
    totals = MetricTotals()
    for batch in loader:
        z_t, actions, target = prepare_rollout_batch(batch, normalizer, spec, device)
        pred = model.rollout(z_t, actions)
        one = latent_metrics(pred[:, 0], target[:, 0])
        rollout = latent_metrics(pred.flatten(0, 1), target.flatten(0, 1))
        loss = one["loss"] + lambda_rollout * rollout["loss"]
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        metrics = {
            "loss": loss.detach(),
            "one_step_loss": one["loss"].detach(),
            "rollout_loss": rollout["loss"].detach(),
            "one_step_normalized_mse": one["normalized_mse"].detach(),
            "rollout_normalized_mse": rollout["normalized_mse"].detach(),
        }
        totals.update(metrics, len(z_t))
    return totals.compute()


def prepare_rollout_batch(
    batch: dict[str, Any],
    normalizer: ActionNormalizer,
    spec: VariantSpec,
    device: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    z_t = batch["z_t"].to(device=device, dtype=torch.float32)
    target = batch["z_future"].to(device=device, dtype=torch.float32)
    actions = prepare_actions(batch["actions"].to(device), normalizer, spec)
    if actions is None:
        raise ValueError(f"missing actions for {spec.name}")
    return z_t, actions, target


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
            "rollout_h4": {
                "val": evaluate_subsets(model, loaders["val_roll"], normalizer, spec, thresholds["val"], args, device, rollout=True),
                "test": evaluate_subsets(model, loaders["test_roll"], normalizer, spec, thresholds["test"], args, device, rollout=True),
            }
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


def model_config(spec: VariantSpec, hidden_dim: int) -> dict[str, Any]:
    return {
        "variant": spec.name,
        "model": spec.model_name,
        "hidden_dim": hidden_dim,
        "action_preset": spec.action_preset,
    }


def load_trained(record: dict[str, Any], device: str) -> dict[str, Any]:
    checkpoint = record["checkpoint"]
    cfg = checkpoint["model_config"]
    spec = VariantSpec(cfg["variant"], cfg["model"], cfg["action_preset"])
    model = build_model(spec, int(cfg["hidden_dim"])).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    normalizer = ActionNormalizer.from_state_dict(checkpoint["action_normalizer"])
    return {"model": model, "normalizer": normalizer, "spec": spec, "parameter_count": count_parameters(model)}


def summarize_training(record: dict[str, Any]) -> dict[str, Any]:
    checkpoint = record["checkpoint"]
    return {
        "checkpoint_path": record["checkpoint_path"],
        "parameter_count": record["parameter_count"],
        "training_time_sec": record["training_time_sec"],
        "model_config": checkpoint["model_config"],
        "lambda_rollout": checkpoint["lambda_rollout"],
        "best_val_h4_normalized_mse": checkpoint["best_val_h4_normalized_mse"],
        "history": checkpoint["history"],
    }


def success_gates(summary: dict[str, Any]) -> dict[str, Any]:
    gates = {}
    for name in summary["trained"]:
        variant = summary["trained"][name]["model_config"]["variant"]
        previous = PREVIOUS_WARP[variant]
        one = summary["evaluation"]["one_step"][name]["test"]["normalized_mse"]
        h4 = summary["evaluation"]["rollout_h4"][name]["test"]["normalized_mse"]
        turning = summary["evaluation"]["subsets"][name]["rollout_h4"]["test"]["turning_heavy"]["metrics"]["normalized_mse"]
        strongest = summary["evaluation"]["subsets"][name]["rollout_h4"]["test"]["strongest_turn"]["metrics"]["normalized_mse"]
        gates[name] = {
            "h4_improves_previous": bool(h4 < previous["h4_test_nmse"]),
            "h4_close_to_previous_within_1pct": bool(h4 <= previous["h4_test_nmse"] * 1.01),
            "turning_improves_previous": bool(turning < previous["turning_h4_nmse"]),
            "strongest_improves_previous": bool(strongest < previous["strongest_h4_nmse"]),
            "one_step_not_severely_worse_5pct": bool(one <= previous["one_step_test_nmse"] * 1.05),
            "beats_full_conv1x1_h4": bool(h4 < CRITICAL_BASELINES["full_conv1x1_h4_test_nmse"]),
            "beats_full_conv1x1_turning": bool(turning < CRITICAL_BASELINES["full_conv1x1_turning_h4_nmse"]),
            "overall_pass": bool(
                (h4 < previous["h4_test_nmse"] or turning < previous["turning_h4_nmse"])
                and strongest < previous["strongest_h4_nmse"]
                and one <= previous["one_step_test_nmse"] * 1.05
            ),
        }
    return gates


def render_markdown(summary: dict[str, Any]) -> str:
    models = ["identity"] + list(summary["trained"].keys())
    lines = [
        "# Warp Rollout-Loss Diagnostic",
        "",
        f"Device: `{summary['device']}`",
        f"Epochs: `{summary['epochs']}`",
        f"Batch size: `{summary['batch_size']}`",
        f"Horizon: `{summary['rollout_horizon']}`",
        "",
        "## One-Step Test",
        "",
        "| model | NMSE | MSE | cosine |",
        "|---|---:|---:|---:|",
    ]
    for model in models:
        m = summary["evaluation"]["one_step"][model]["test"]
        lines.append(f"| {model} | {m['normalized_mse']:.6f} | {m['mse']:.6f} | {m['cosine_distance']:.6f} |")
    lines.extend([
        "",
        "## H=4 Rollout",
        "",
        "| model | val NMSE | test NMSE | turning-heavy | strongest-turn | forward-slow | forward-fast |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for model in models:
        val = summary["evaluation"]["rollout_h4"][model]["val"]["normalized_mse"]
        test = summary["evaluation"]["rollout_h4"][model]["test"]["normalized_mse"]
        subsets = summary["evaluation"]["subsets"][model]["rollout_h4"]["test"]
        lines.append(
            f"| {model} | {val:.6f} | {test:.6f} | "
            f"{subsets['turning_heavy']['metrics']['normalized_mse']:.6f} | "
            f"{subsets['strongest_turn']['metrics']['normalized_mse']:.6f} | "
            f"{subsets['forward_slow']['metrics']['normalized_mse']:.6f} | "
            f"{subsets['forward_fast']['metrics']['normalized_mse']:.6f} |"
        )
    lines.extend([
        "",
        "## Gates",
        "",
        "| model | H4 improves | turning improves | strongest improves | one-step ok | overall pass |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for model, gate in summary["success_gates"].items():
        lines.append(
            f"| {model} | {gate['h4_improves_previous']} | {gate['turning_improves_previous']} | "
            f"{gate['strongest_improves_previous']} | {gate['one_step_not_severely_worse_5pct']} | {gate['overall_pass']} |"
        )
    lines.extend([
        "",
        "## Efficiency",
        "",
        "| model | params | latency ms/forward | training time sec |",
        "|---|---:|---:|---:|",
    ])
    for model in models:
        train_time = summary["trained"].get(model, {}).get("training_time_sec")
        lines.append(
            f"| {model} | {summary['evaluation']['parameter_counts'][model]} | "
            f"{summary['evaluation']['latency_ms_per_forward'][model]:.4f} | {fmt(train_time)} |"
        )
    return "\n".join(lines) + "\n"


def fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2f}"


def print_summary(summary: dict[str, Any], report_path: Path, md_path: Path) -> None:
    print("warp rollout-loss diagnostic")
    for name in summary["trained"]:
        h4 = summary["evaluation"]["rollout_h4"][name]["test"]["normalized_mse"]
        turning = summary["evaluation"]["subsets"][name]["rollout_h4"]["test"]["turning_heavy"]["metrics"]["normalized_mse"]
        strongest = summary["evaluation"]["subsets"][name]["rollout_h4"]["test"]["strongest_turn"]["metrics"]["normalized_mse"]
        print(f"  {name}: H4={h4:.6f} turning={turning:.6f} strongest={strongest:.6f}")
    print("  gates:", summary["success_gates"])
    print(f"  wrote JSON: {report_path}")
    print(f"  wrote Markdown: {md_path}")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


if __name__ == "__main__":
    main()
