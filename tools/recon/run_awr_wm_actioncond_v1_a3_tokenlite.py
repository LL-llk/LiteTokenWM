#!/usr/bin/env python3
"""Train A3 TokenLite on RECON DINOv2 patch latents."""

from __future__ import annotations

import argparse
import copy
import json
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from recon_latents import (  # noqa: E402
    ACTIONCOND_V1_FEATURE_NAMES,
    ActionAffineWarpResidualActionCondV1A3TokenLite,
    ActionNormalizer,
    build_actioncond_v1_features,
    count_parameters,
)
from latent_window_utils import CachedLatentWindowDataset  # noqa: E402
from run_awr_wm_actioncond_v1_a0_split import fit_actioncond_feature_normalizer  # noqa: E402


MODEL_VARIANT = "action_affine_warp_residual_actioncond_v1_a3_tokenlite"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--latent-root", type=Path, default=Path("data/processed/recon_dinov2_vits14_224"))
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/recon_dinov2/current/a3_tokenlite_dwconv_mlp_dim128_b2.yaml"),
    )
    parser.add_argument("--warm-start-checkpoint", type=Path, default=Path("checkpoints/recon_awr_wm_actioncond_v1/a3_small_residual/best.pt"))
    parser.add_argument("--history-len", type=int, default=1)
    parser.add_argument("--horizon", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--train-device", choices=["auto", "cpu", "mps", "cuda"], default="cuda")
    parser.add_argument("--eval-device", choices=["auto", "cpu", "mps", "cuda"], default="cuda")
    parser.add_argument("--lambda-h4", type=float, default=0.5)
    parser.add_argument("--lambda-h8", type=float, default=0.25)
    parser.add_argument("--lambda-cos", type=float, default=0.02)
    parser.add_argument("--lambda-norm", type=float, default=0.01)
    parser.add_argument("--lambda-delta", type=float, default=0.0)
    parser.add_argument("--lambda-radial", type=float, default=0.0)
    parser.add_argument("--base-norm-blend-gamma", type=float, default=0.0)
    parser.add_argument("--hidden-dim", type=int, default=96)
    parser.add_argument("--residual-depth", type=int, default=2)
    parser.add_argument("--adapter-dim", type=int, default=128)
    parser.add_argument("--adapter-blocks", type=int, default=2)
    parser.add_argument("--amp", choices=["auto", "off", "fp16", "bf16"], default="auto")
    parser.add_argument("--max-train-batches", type=int, default=None)
    parser.add_argument("--max-val-batches", type=int, default=None)
    parser.add_argument("--allow-random-init-for-smoke", action="store_true")
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints/recon_awr_wm_actioncond_v1/a3_tokenlite_dwconv_mlp_dim128_b2/seed0"))
    parser.add_argument("--report-dir", type=Path, default=Path("reports/recon_dinov2/today_backbone_tokenlite/a3_tokenlite_seed0"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.horizon != 8:
        raise ValueError(f"A3_tokenlite is currently H8-only; got --horizon={args.horizon}")
    if args.lambda_delta != 0.0:
        raise ValueError("A3_tokenlite first pass keeps lambda_delta=0.0")
    set_seed(args.seed)
    train_device = choose_device(args.train_device)
    eval_device = choose_device(args.eval_device)
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    args.report_dir.mkdir(parents=True, exist_ok=True)
    if args.config.exists():
        shutil.copy2(args.config, args.report_dir / args.config.name)

    train_ds = CachedLatentWindowDataset(args.latent_root, "train", args.history_len, args.horizon)
    val_ds = CachedLatentWindowDataset(args.latent_root, "val", args.history_len, args.horizon)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    val_loader = DataLoader(val_ds, batch_size=args.eval_batch_size, shuffle=False, num_workers=args.num_workers)
    feature_normalizer, feature_report = fit_actioncond_feature_normalizer_from_data(train_ds)
    model = ActionAffineWarpResidualActionCondV1A3TokenLite(
        hidden_dim=args.hidden_dim,
        residual_depth=args.residual_depth,
        adapter_dim=args.adapter_dim,
        adapter_blocks=args.adapter_blocks,
        base_norm_blend_gamma=args.base_norm_blend_gamma,
    )
    warm_start = load_warm_start(model, args)
    model.to(train_device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = make_scaler(args.amp, train_device)
    best_state: dict[str, torch.Tensor] | None = None
    best_norm_gated_state: dict[str, torch.Tensor] | None = None
    best_score = float("inf")
    best_norm_gated_score = float("inf")
    history = []
    start = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        train_metrics = train_epoch(model, train_loader, feature_normalizer, optimizer, scaler, args, train_device)
        val_metrics = evaluate_quick(model, val_loader, feature_normalizer, args, eval_device)
        score = val_metrics["path_nmse"] + val_metrics["h8_nmse"]
        norm_score = norm_gated_score(val_metrics)
        row = {
            "epoch": epoch,
            "train": train_metrics,
            "val": val_metrics,
            "score_path_plus_h8": score,
            "norm_gated_score": norm_score,
            "elapsed_sec": time.perf_counter() - start,
        }
        history.append(row)
        print(
            f"A3_tokenlite seed={args.seed} epoch={epoch:03d} "
            f"loss={train_metrics['loss']:.6f} val_path={val_metrics['path_nmse']:.6f} val_h8={val_metrics['h8_nmse']:.6f}"
        )
        if score < best_score:
            best_score = score
            best_state = copy.deepcopy(model.state_dict())
        if norm_score < best_norm_gated_score:
            best_norm_gated_score = norm_score
            best_norm_gated_state = copy.deepcopy(model.state_dict())
        torch.save(
            checkpoint_payload(model.state_dict(), feature_normalizer, feature_report, warm_start, history, args, norm_score),
            args.checkpoint_dir / f"epoch_{epoch:03d}.pt",
        )
    if best_state is None:
        raise RuntimeError("no best A3_tokenlite state captured")
    if best_norm_gated_state is None:
        raise RuntimeError("no best norm-gated A3_tokenlite state captured")
    best_path = args.checkpoint_dir / "best.pt"
    best_norm_gated_path = args.checkpoint_dir / "best_norm_gated.pt"
    final_path = args.checkpoint_dir / "final.pt"
    payload = checkpoint_payload(best_state, feature_normalizer, feature_report, warm_start, history, args, best_score)
    torch.save(payload, best_path)
    torch.save(
        checkpoint_payload(best_norm_gated_state, feature_normalizer, feature_report, warm_start, history, args, best_norm_gated_score),
        best_norm_gated_path,
    )
    torch.save(checkpoint_payload(model.state_dict(), feature_normalizer, feature_report, warm_start, history, args, score), final_path)
    summary = {
        "status": "complete",
        "seed": args.seed,
        "train_device": train_device,
        "eval_device": eval_device,
        "best_checkpoint": str(best_path),
        "best_norm_gated_checkpoint": str(best_norm_gated_path),
        "final_checkpoint": str(final_path),
        "parameter_count": count_parameters(model),
        "best_score_path_plus_h8": best_score,
        "best_norm_gated_score": best_norm_gated_score,
        "warm_start": warm_start,
        "history": history,
    }
    write_json(args.report_dir / "train_summary.json", summary)
    (args.report_dir / "train_summary.md").write_text(render_train_summary(summary), encoding="utf-8")
    print(f"wrote {best_path}")
    print(f"wrote {args.report_dir / 'train_summary.json'}")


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


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def fit_actioncond_feature_normalizer_from_data(train_ds: CachedLatentWindowDataset) -> tuple[ActionNormalizer, dict[str, Any]]:
    normalizer, report = fit_actioncond_feature_normalizer(train_ds.latent_root, train_ds, reference_normalizer=ActionNormalizer.fit(train_ds.all_actions()))
    return normalizer, report


def load_warm_start(model: torch.nn.Module, args: argparse.Namespace) -> dict[str, Any]:
    if not args.warm_start_checkpoint.exists():
        if args.allow_random_init_for_smoke:
            return {"status": "random_init_for_smoke_only", "checkpoint": str(args.warm_start_checkpoint)}
        raise FileNotFoundError(
            f"missing A3_small warm-start checkpoint: {args.warm_start_checkpoint}. "
            "Use --allow-random-init-for-smoke only for shape/loss smoke tests."
        )
    checkpoint = torch.load(args.warm_start_checkpoint, map_location="cpu", weights_only=False)
    result = model.load_state_dict(checkpoint["model_state"], strict=False)
    return {
        "status": "loaded_strict_false",
        "checkpoint": str(args.warm_start_checkpoint),
        "missing_keys": list(result.missing_keys),
        "unexpected_keys": list(result.unexpected_keys),
    }


def checkpoint_payload(
    state: dict[str, torch.Tensor],
    normalizer: ActionNormalizer,
    feature_report: dict[str, Any],
    warm_start: dict[str, Any],
    history: list[dict[str, Any]],
    args: argparse.Namespace,
    score: float,
) -> dict[str, Any]:
    return {
        "model_state": state,
        "model_config": model_config(args),
        "action_feature_normalizer": normalizer.state_dict(),
        "action_feature_normalizer_report": feature_report,
        "variant": MODEL_VARIANT,
        "run_name": "a3_tokenlite_dwconv_mlp_dim128_b2",
        "seed": args.seed,
        "history": history,
        "score": float(score),
        "warm_start": warm_start,
        "train_objective": (
            "L_H1 + 0.5*mean(H1..H4) + 0.25*mean(H1..H8), "
            "step loss = NMSE + lambda_cos*cosine + lambda_norm*improved_norm + lambda_radial*radial"
        ),
    }


def model_config(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "variant": MODEL_VARIANT,
        "model": MODEL_VARIANT,
        "objective_variant": "a3_tokenlite_dwconv_mlp_dim128_b2",
        "hidden_dim": args.hidden_dim,
        "residual_depth": args.residual_depth,
        "adapter_dim": args.adapter_dim,
        "adapter_blocks": args.adapter_blocks,
        "warp_action_dim": 3,
        "film_action_dim": len(ACTIONCOND_V1_FEATURE_NAMES),
        "action_feature_dim": len(ACTIONCOND_V1_FEATURE_NAMES),
        "action_feature_names": list(ACTIONCOND_V1_FEATURE_NAMES),
        "lambda_h4": args.lambda_h4,
        "lambda_h8": args.lambda_h8,
        "lambda_cos": args.lambda_cos,
        "lambda_norm": args.lambda_norm,
        "lambda_delta": args.lambda_delta,
        "lambda_radial": args.lambda_radial,
        "base_norm_blend_gamma": args.base_norm_blend_gamma,
    }


def make_scaler(amp: str, device: str) -> torch.amp.GradScaler | None:
    if device != "cuda" or amp == "off":
        return None
    return torch.amp.GradScaler("cuda", enabled=(amp in {"auto", "fp16"}))


def autocast_context(amp: str, device: str) -> Any:
    if device == "cuda" and amp != "off":
        dtype = torch.bfloat16 if amp in {"auto", "bf16"} else torch.float16
        return torch.autocast(device_type="cuda", dtype=dtype)
    return torch.autocast(device_type="cpu", enabled=False)


def prepare_batch(batch: dict[str, Any], normalizer: ActionNormalizer, device: str, horizon: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    z_t = batch["z_t"].to(device=device, dtype=torch.float32)
    target = batch["z_future"].to(device=device, dtype=torch.float32)
    raw_actions = batch["actions"].to(device=device, dtype=torch.float32)
    actions = normalizer.transform(build_actioncond_v1_features(raw_actions, horizon=horizon, validate=False))
    return z_t, actions, target


def step_losses(pred: torch.Tensor, target: torch.Tensor, lambda_cos: float, lambda_norm: float) -> dict[str, torch.Tensor]:
    mse = (pred - target).square().mean(dim=(2, 3, 4))
    denom = target.square().mean(dim=(2, 3, 4)).clamp_min(1e-8)
    nmse = mse / denom
    cosine = 1.0 - F.cosine_similarity(pred.flatten(2), target.flatten(2), dim=2)
    pred_norm = torch.linalg.vector_norm(pred.flatten(2), dim=2)
    target_norm = torch.linalg.vector_norm(target.flatten(2), dim=2).clamp_min(1e-8)
    token_pred_norm = torch.linalg.vector_norm(pred, dim=2).clamp_min(1e-8)
    token_target_norm = torch.linalg.vector_norm(target, dim=2).clamp_min(1e-8)
    token_log_norm = (torch.log(token_pred_norm) - torch.log(token_target_norm)).square().mean(dim=(2, 3))
    token_rel_norm = ((token_pred_norm / token_target_norm) - 1.0).square().mean(dim=(2, 3))
    pred_energy = pred.square().mean(dim=(0, 2, 3, 4)).clamp_min(1e-8)
    target_energy = target.square().mean(dim=(0, 2, 3, 4)).clamp_min(1e-8)
    energy_loss = (torch.log(pred_energy) - torch.log(target_energy)).square()[None, :].expand_as(token_log_norm)
    norm_loss = 0.5 * token_log_norm + 0.25 * token_rel_norm + 0.25 * energy_loss
    radial_alpha = (pred * target).sum(dim=2) / target.square().sum(dim=2).clamp_min(1e-8)
    radial_loss = (radial_alpha - 1.0).square().mean(dim=(2, 3))
    step = nmse + lambda_cos * cosine + lambda_norm * norm_loss
    return {
        "step_loss": step,
        "nmse": nmse,
        "cosine": cosine,
        "norm_loss": norm_loss,
        "radial_loss": radial_loss,
        "norm_ratio": pred_norm / target_norm,
    }


def train_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    normalizer: ActionNormalizer,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler | None,
    args: argparse.Namespace,
    device: str,
) -> dict[str, float]:
    model.train()
    totals: dict[str, float] = {
        "loss": 0.0,
        "path_nmse": 0.0,
        "h8_nmse": 0.0,
        "norm_ratio": 0.0,
        "L_nmse": 0.0,
        "L_cos": 0.0,
        "L_norm": 0.0,
        "L_radial": 0.0,
    }
    count = 0
    for batch_index, batch in enumerate(loader):
        if args.max_train_batches is not None and batch_index >= args.max_train_batches:
            break
        z_t, actions, target = prepare_batch(batch, normalizer, device, args.horizon)
        optimizer.zero_grad(set_to_none=True)
        with autocast_context(args.amp, device):
            pred = model.rollout(z_t, actions)
            losses = step_losses(pred.float(), target, args.lambda_cos, args.lambda_norm)
            losses["step_loss"] = losses["step_loss"] + args.lambda_radial * losses["radial_loss"]
            sample_loss = (
                losses["step_loss"][:, 0]
                + args.lambda_h4 * losses["step_loss"][:, :4].mean(dim=1)
                + args.lambda_h8 * losses["step_loss"].mean(dim=1)
            )
            loss = sample_loss.mean()
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss at batch {batch_index}: {loss.item()}")
        if scaler is None:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
        else:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
        n = int(z_t.shape[0])
        count += n
        totals["loss"] += float(loss.detach().cpu()) * n
        totals["path_nmse"] += float(losses["nmse"].mean().detach().cpu()) * n
        totals["h8_nmse"] += float(losses["nmse"][:, -1].mean().detach().cpu()) * n
        totals["norm_ratio"] += float(losses["norm_ratio"][:, -1].mean().detach().cpu()) * n
        totals["L_nmse"] += float(losses["nmse"].mean().detach().cpu()) * n
        totals["L_cos"] += float(losses["cosine"].mean().detach().cpu()) * n
        totals["L_norm"] += float(losses["norm_loss"].mean().detach().cpu()) * n
        totals["L_radial"] += float(losses["radial_loss"].mean().detach().cpu()) * n
    return {key: value / max(count, 1) for key, value in totals.items()}


@torch.no_grad()
def evaluate_quick(
    model: torch.nn.Module,
    loader: DataLoader,
    normalizer: ActionNormalizer,
    args: argparse.Namespace,
    device: str,
) -> dict[str, float]:
    model.to(device)
    model.eval()
    rows = []
    for batch_index, batch in enumerate(loader):
        if args.max_val_batches is not None and batch_index >= args.max_val_batches:
            break
        z_t, actions, target = prepare_batch(batch, normalizer, device, args.horizon)
        pred = model.rollout(z_t, actions)
        losses = step_losses(pred, target, args.lambda_cos, args.lambda_norm)
        rows.append(
            torch.stack(
                [
                    losses["nmse"][:, 0],
                    losses["nmse"][:, 3],
                    losses["nmse"][:, 5],
                    losses["nmse"][:, -1],
                    losses["nmse"].mean(dim=1),
                    losses["norm_ratio"][:, -1],
                ],
                dim=1,
            ).cpu()
        )
    if not rows:
        raise RuntimeError("no validation rows collected")
    merged = torch.cat(rows, dim=0).numpy()
    return {
        "h1_nmse": float(merged[:, 0].mean()),
        "h4_nmse": float(merged[:, 1].mean()),
        "h6_nmse": float(merged[:, 2].mean()),
        "h8_nmse": float(merged[:, 3].mean()),
        "path_nmse": float(merged[:, 4].mean()),
        "h8_norm_ratio": float(merged[:, 5].mean()),
    }


def norm_gated_score(metrics: dict[str, float]) -> float:
    h8 = metrics["h8_nmse"]
    path = metrics["path_nmse"]
    h4 = metrics["h4_nmse"]
    h6 = metrics["h6_nmse"]
    norm = metrics["h8_norm_ratio"]
    if norm >= 0.800 and h8 <= 0.470 and path <= 0.405:
        return h8 + path + 0.25 * h4 + 0.25 * h6
    return h8 + path + 5.0 * max(0.0, 0.800 - norm) ** 2


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def render_train_summary(summary: dict[str, Any]) -> str:
    lines = [
        "# A3 TokenLite Train Summary",
        "",
        f"Status: `{summary['status']}`",
        f"Seed: `{summary['seed']}`",
        f"Best checkpoint: `{summary['best_checkpoint']}`",
        f"Final checkpoint: `{summary['final_checkpoint']}`",
        f"Parameter count: `{summary['parameter_count']}`",
        f"Warm start: `{summary['warm_start']['status']}` from `{summary['warm_start']['checkpoint']}`",
        "",
        "| epoch | train loss | val path NMSE | val H8 NMSE | val H8 norm |",
        "|---:|---:|---:|---:|---:|",
    ]
    for row in summary["history"]:
        lines.append(
            f"| {row['epoch']} | {row['train']['loss']:.6f} | {row['val']['path_nmse']:.6f} | "
            f"{row['val']['h8_nmse']:.6f} | {row['val']['h8_norm_ratio']:.6f} |"
        )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
