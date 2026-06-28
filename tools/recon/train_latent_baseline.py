#!/usr/bin/env python3
"""Train a tiny action-conditioned one-step latent transition baseline."""

from __future__ import annotations

import argparse
import json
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

from recon_latents import (  # noqa: E402
    ActionNormalizer,
    Conv1x1FiLMResidualBaseline,
    IdentityBaseline,
    ReconDinoLatentDataset,
    count_parameters,
)
from recon_latents.io import read_json, write_json  # noqa: E402


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = choose_device(args.device)
    checkpoint_dir = args.checkpoint_dir
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    args.report_path.parent.mkdir(parents=True, exist_ok=True)

    train_ds = ReconDinoLatentDataset(args.latent_root, split="train", history_len=args.history_len, horizon=args.horizon, action_mode=args.action_mode)
    val_ds = ReconDinoLatentDataset(args.latent_root, split="val", history_len=args.history_len, horizon=args.horizon, action_mode=args.action_mode)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    normalizer = fit_action_normalizer(args.latent_root, clip=args.clip_actions, clip_percentiles=(args.clip_low, args.clip_high))
    model = build_model(args).to(device)
    identity = IdentityBaseline().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    history: list[dict[str, Any]] = []
    best_val_nmse = float("inf")
    best_path = checkpoint_dir / "best.pt"
    start_time = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(model, train_loader, normalizer, device, optimizer)
        val_metrics = evaluate(model, val_loader, normalizer, device)
        identity_metrics = evaluate(identity, val_loader, normalizer, device, use_actions=False)
        row = {
            "epoch": epoch,
            "train": train_metrics,
            "val": val_metrics,
            "val_identity": identity_metrics,
            "elapsed_sec": time.perf_counter() - start_time,
        }
        history.append(row)
        print(
            f"epoch {epoch:03d} "
            f"train loss={train_metrics['loss']:.6f} "
            f"val nmse={val_metrics['normalized_mse']:.6f} "
            f"val cos={val_metrics['cosine_distance']:.6f} "
            f"id nmse={identity_metrics['normalized_mse']:.6f}"
        )
        if val_metrics["normalized_mse"] < best_val_nmse:
            best_val_nmse = val_metrics["normalized_mse"]
            save_checkpoint(best_path, model, normalizer, args, epoch, val_metrics)

    metrics = {
        "args": serializable_args(args),
        "device": device,
        "model": args.model,
        "parameter_count": count_parameters(model),
        "action_normalizer": normalizer.state_dict(),
        "clipping_used": normalizer.clip_low is not None,
        "best_checkpoint": str(best_path),
        "best_val_normalized_mse": best_val_nmse,
        "history": history,
    }
    write_json(args.report_path, metrics)
    print(f"best checkpoint: {best_path}")
    print(f"wrote metrics: {args.report_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--latent-root", type=Path, default=Path("data/processed/recon_dinov2_vits14_224"))
    parser.add_argument("--model", choices=["conv1x1_film"], default="conv1x1_film")
    parser.add_argument("--history-len", type=int, default=1)
    parser.add_argument("--horizon", type=int, default=1)
    parser.add_argument("--action-mode", choices=["continuous"], default="continuous")
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--clip-actions", action="store_true")
    parser.add_argument("--clip-low", type=float, default=1.0)
    parser.add_argument("--clip-high", type=float, default=99.0)
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints/recon_latent_baselines"))
    parser.add_argument("--report-path", type=Path, default=Path("reports/recon_dinov2/baseline_metrics.json"))
    return parser.parse_args()


def build_model(args: argparse.Namespace) -> Conv1x1FiLMResidualBaseline:
    return Conv1x1FiLMResidualBaseline(channels=384, action_dim=3, hidden_dim=args.hidden_dim)


def run_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    normalizer: ActionNormalizer,
    device: str,
    optimizer: torch.optim.Optimizer,
) -> dict[str, float]:
    model.train()
    totals = MetricTotals()
    for batch in loader:
        z_t, action_t, target = batch_to_step(batch, normalizer, device)
        pred = model(z_t, action_t)
        metrics = latent_losses(pred, target)
        optimizer.zero_grad(set_to_none=True)
        metrics["loss"].backward()
        optimizer.step()
        totals.update(metrics, len(z_t))
    return totals.compute()


def evaluate(
    model: torch.nn.Module,
    loader: DataLoader,
    normalizer: ActionNormalizer,
    device: str,
    use_actions: bool = True,
) -> dict[str, float]:
    model.eval()
    totals = MetricTotals()
    with torch.no_grad():
        for batch in loader:
            z_t, action_t, target = batch_to_step(batch, normalizer, device)
            pred = model(z_t, action_t) if use_actions else model(z_t, None)
            totals.update(latent_losses(pred, target), len(z_t))
    return totals.compute()


def batch_to_step(batch: dict[str, Any], normalizer: ActionNormalizer, device: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    z_t = batch["z_history"][:, -1].to(device)
    action_t = normalizer.transform(batch["actions"][:, 0].to(device))
    target = batch["z_future"][:, 0].to(device)
    return z_t, action_t, target


def latent_losses(pred: torch.Tensor, target: torch.Tensor) -> dict[str, torch.Tensor]:
    mse = torch.mean((pred - target) ** 2)
    denom = torch.mean(target**2).clamp_min(1e-8)
    nmse = mse / denom
    cosine = 1.0 - torch.nn.functional.cosine_similarity(pred.flatten(1), target.flatten(1), dim=1).mean()
    return {"loss": nmse + cosine, "normalized_mse": nmse, "cosine_distance": cosine}


class MetricTotals:
    def __init__(self) -> None:
        self.total: dict[str, float] = {}
        self.count = 0

    def update(self, metrics: dict[str, torch.Tensor], batch_size: int) -> None:
        self.count += batch_size
        for key, value in metrics.items():
            self.total[key] = self.total.get(key, 0.0) + float(value.detach().cpu()) * batch_size

    def compute(self) -> dict[str, float]:
        return {key: value / max(self.count, 1) for key, value in self.total.items()}


def fit_action_normalizer(latent_root: Path, clip: bool, clip_percentiles: tuple[float, float]) -> ActionNormalizer:
    metadata = read_json(latent_root / "metadata.json")
    splits = read_json(latent_root / "splits.json")
    train_ids = set(splits["train"])
    actions = []
    for traj in metadata["trajectories"]:
        if traj["trajectory_id"] not in train_ids:
            continue
        with np.load(latent_root / "shards" / traj["shard_file"], allow_pickle=False) as shard:
            actions.append(shard["actions_continuous"].astype(np.float32))
    return ActionNormalizer.fit(np.concatenate(actions, axis=0), clip=clip, clip_percentiles=clip_percentiles)


def save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    normalizer: ActionNormalizer,
    args: argparse.Namespace,
    epoch: int,
    val_metrics: dict[str, float],
) -> None:
    torch.save(
        {
            "model_state": model.state_dict(),
            "model_config": {"channels": 384, "action_dim": 3, "hidden_dim": args.hidden_dim, "model": args.model},
            "action_normalizer": normalizer.state_dict(),
            "epoch": epoch,
            "val_metrics": val_metrics,
            "args": serializable_args(args),
        },
        path,
    )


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


def serializable_args(args: argparse.Namespace) -> dict[str, Any]:
    return {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}


if __name__ == "__main__":
    main()
