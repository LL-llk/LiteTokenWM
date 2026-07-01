#!/usr/bin/env python3
"""Evaluate a tiny RECON latent transition baseline against identity."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

import torch
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from recon_latents import (  # noqa: E402
    ActionNormalizer,
    Conv1x1FiLMResidualBaseline,
    IdentityBaseline,
    ReconDinoLatentDataset,
    count_parameters,
)
from recon_latents.io import write_json  # noqa: E402


def main() -> None:
    args = parse_args()
    device = choose_device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    normalizer = ActionNormalizer.from_state_dict(checkpoint["action_normalizer"])
    model = build_model(checkpoint).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    identity = IdentityBaseline().to(device)

    one_step: dict[str, Any] = {}
    rollout: dict[str, Any] = {}
    for split in ["val", "test"]:
        one_loader = DataLoader(
            ReconDinoLatentDataset(args.latent_root, split=split, history_len=1, horizon=1, action_mode="continuous"),
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
        )
        roll_loader = DataLoader(
            ReconDinoLatentDataset(args.latent_root, split=split, history_len=1, horizon=args.rollout_horizon, action_mode="continuous"),
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
        )
        model_one = evaluate_one_step(model, one_loader, normalizer, device)
        id_one = evaluate_one_step(identity, one_loader, normalizer, device, use_actions=False)
        model_roll = evaluate_rollout(model, roll_loader, normalizer, device)
        id_roll = evaluate_rollout(identity, roll_loader, normalizer, device, use_actions=False)
        one_step[split] = with_improvement(model_one, id_one)
        rollout[split] = with_improvement(model_roll, id_roll)

    latency_ms = measure_latency(model, normalizer, device, args.batch_size)
    summary = {
        "latent_root": str(args.latent_root),
        "checkpoint": str(args.checkpoint),
        "device": device,
        "parameter_count": count_parameters(model),
        "normalizer": normalizer.state_dict(),
        "checkpoint_epoch": checkpoint.get("epoch"),
        "checkpoint_val_metrics": checkpoint.get("val_metrics"),
        "one_step": one_step,
        f"rollout_h{args.rollout_horizon}": rollout,
        "latency_ms_per_forward": latency_ms,
    }
    args.report_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.report_path, summary)
    print(json.dumps(summary, indent=2))
    print(f"wrote: {args.report_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--latent-root", type=Path, default=Path("data/processed/recon_dinov2_vits14_224"))
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/recon_latent_baselines/best.pt"))
    parser.add_argument("--rollout-horizon", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--report-path", type=Path, default=Path("reports/recon_dinov2/baseline_eval_summary.json"))
    return parser.parse_args()


def build_model(checkpoint: dict[str, Any]) -> Conv1x1FiLMResidualBaseline:
    cfg = checkpoint["model_config"]
    return Conv1x1FiLMResidualBaseline(
        channels=int(cfg.get("channels", 384)),
        action_dim=int(cfg.get("action_dim", 3)),
        hidden_dim=int(cfg.get("hidden_dim", 128)),
    )


@torch.no_grad()
def evaluate_one_step(
    model: torch.nn.Module,
    loader: DataLoader,
    normalizer: ActionNormalizer,
    device: str,
    use_actions: bool = True,
) -> dict[str, float]:
    totals = MetricTotals()
    model.eval()
    for batch in loader:
        z_t = batch["z_history"][:, -1].to(device)
        action = normalizer.transform(batch["actions"][:, 0].to(device))
        target = batch["z_future"][:, 0].to(device)
        pred = model(z_t, action) if use_actions else model(z_t, None)
        totals.update(latent_metrics(pred, target), len(z_t))
    return totals.compute()


@torch.no_grad()
def evaluate_rollout(
    model: torch.nn.Module,
    loader: DataLoader,
    normalizer: ActionNormalizer,
    device: str,
    use_actions: bool = True,
) -> dict[str, float]:
    totals = MetricTotals()
    model.eval()
    for batch in loader:
        z_t = batch["z_history"][:, -1].to(device)
        actions = normalizer.transform(batch["actions"].to(device))
        target = batch["z_future"].to(device)
        pred = model.rollout(z_t, actions) if use_actions else model.rollout(z_t, actions)
        totals.update(latent_metrics(pred.flatten(0, 1), target.flatten(0, 1)), z_t.shape[0] * target.shape[1])
    return totals.compute()


def latent_metrics(pred: torch.Tensor, target: torch.Tensor) -> dict[str, torch.Tensor]:
    mse = torch.mean((pred - target) ** 2)
    nmse = mse / torch.mean(target**2).clamp_min(1e-8)
    cosine = 1.0 - torch.nn.functional.cosine_similarity(pred.flatten(1), target.flatten(1), dim=1).mean()
    return {"normalized_mse": nmse, "cosine_distance": cosine}


class MetricTotals:
    def __init__(self) -> None:
        self.total: dict[str, float] = {}
        self.count = 0

    def update(self, metrics: dict[str, torch.Tensor], n: int) -> None:
        self.count += n
        for key, value in metrics.items():
            self.total[key] = self.total.get(key, 0.0) + float(value.detach().cpu()) * n

    def compute(self) -> dict[str, float]:
        return {key: value / max(self.count, 1) for key, value in self.total.items()}


def with_improvement(model_metrics: dict[str, float], identity_metrics: dict[str, float]) -> dict[str, Any]:
    improvement = {}
    for key, value in model_metrics.items():
        identity = identity_metrics[key]
        improvement[key] = 100.0 * (identity - value) / max(identity, 1e-8)
    return {"model": model_metrics, "identity": identity_metrics, "improvement_percent": improvement}


def measure_latency(model: torch.nn.Module, normalizer: ActionNormalizer, device: str, batch_size: int) -> float:
    z = torch.randn(batch_size, 384, 16, 16, device=device)
    a = torch.zeros(batch_size, 3, device=device)
    a = normalizer.transform(a)
    for _ in range(10):
        _ = model(z, a)
    synchronize(device)
    start = time.perf_counter()
    iters = 100
    with torch.no_grad():
        for _ in range(iters):
            _ = model(z, a)
    synchronize(device)
    return (time.perf_counter() - start) * 1000.0 / iters


def synchronize(device: str) -> None:
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps" and hasattr(torch, "mps"):
        torch.mps.synchronize()


def choose_device(requested: str) -> str:
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


if __name__ == "__main__":
    main()
