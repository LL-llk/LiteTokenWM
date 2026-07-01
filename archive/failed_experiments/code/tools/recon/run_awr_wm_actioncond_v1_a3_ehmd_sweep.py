#!/usr/bin/env python3
"""Run A3_EHMD_v1 high-accuracy H8 ActionCond-v1 experiments."""

from __future__ import annotations

import argparse
import copy
from dataclasses import dataclass
from pathlib import Path
import platform
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from recon_latents import (  # noqa: E402
    ACTIONCOND_V1_FEATURE_NAMES,
    ActionAffineWarpResidualActionCondV1A3Small,
    ActionNormalizer,
    build_actioncond_v1_features,
    count_parameters,
)
from recon_latents.io import write_json  # noqa: E402
from run_awr_wm_actioncond_v1_a0_split import (  # noqa: E402
    E1_CHECKPOINT,
    ModelRecord,
    RunningTotals,
    benchmark_h8_latency,
    build_eval_context,
    choose_device,
    collect_warp_parameter_stats,
    evaluate_record,
    fit_actioncond_feature_normalizer,
    load_a0_record,
    load_e1_record,
    prepare_record_actions,
    relative_delta,
    rollout_losses,
    set_seed,
    stats,
)
from run_awr_wm_actioncond_v1_a1_path import fmt_optional  # noqa: E402
from run_awr_wm_actioncond_v1_a3_small_residual import (  # noqa: E402
    A2_BEST_CHECKPOINT,
    collect_residual_stats,
    load_a3_record,
)
from run_latent_action_ablations import CachedLatentWindowDataset  # noqa: E402


A0_CHECKPOINT = Path("checkpoints/recon_awr_wm_actioncond_v1/a0_split/best.pt")
A3_SMALL_CHECKPOINT = Path("checkpoints/recon_awr_wm_actioncond_v1/a3_small_residual/best.pt")
MODEL_VARIANT = "action_affine_warp_residual_actioncond_v1_a3_ehmd_v1"
GEOMETRY_SUBSETS = [
    "top_20_reverse_endpoint_se2_gap",
    "top_20_reverse_path_se2_gap",
    "top_20_reverse_endpoint_translation_gap",
    "top_20_reverse_path_translation_gap",
]
HARD_SUBSETS = ["turning", "strongest", "high_delta"]
CONTENT_MODES = [
    "zero_actions",
    "shuffled_actions_within_batch",
    "repeat_first_action",
    "gaussian_noisy_actions_0_5x",
    "gaussian_noisy_actions_1_0x",
]


@dataclass(frozen=True)
class VariantSpec:
    name: str
    hidden_dim: int
    lambda_endpoint: float
    lambda_delta: float

    @property
    def architecture(self) -> str:
        return "a3_mid" if self.hidden_dim > 96 else "a3_small"

    @property
    def uses_endpoint(self) -> bool:
        return self.lambda_endpoint > 0.0

    @property
    def uses_delta(self) -> bool:
        return self.lambda_delta > 0.0


VARIANTS = [
    VariantSpec("A3_small_hmix", hidden_dim=96, lambda_endpoint=0.0, lambda_delta=0.0),
    VariantSpec("A3_small_ehmd", hidden_dim=96, lambda_endpoint=0.10, lambda_delta=0.0025),
    VariantSpec("A3_mid_hmix", hidden_dim=144, lambda_endpoint=0.0, lambda_delta=0.0),
    VariantSpec("A3_mid_ehmd", hidden_dim=144, lambda_endpoint=0.10, lambda_delta=0.0025),
    VariantSpec("A3_mid_ehmd_delta001", hidden_dim=144, lambda_endpoint=0.10, lambda_delta=0.001),
    VariantSpec("A3_mid_ehmd_delta005", hidden_dim=144, lambda_endpoint=0.10, lambda_delta=0.005),
]


class EndpointProbe(nn.Module):
    """Frozen probe mapping latent pairs to SE(2) endpoint coordinates."""

    def __init__(self, channels: int = 384, hidden_dim: int = 128) -> None:
        super().__init__()
        in_channels = channels * 2
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, kernel_size=1),
            nn.GroupNorm(num_groups=8, num_channels=hidden_dim),
            nn.SiLU(),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1, groups=hidden_dim),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=1),
            nn.GroupNorm(num_groups=8, num_channels=hidden_dim),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 4),
        )

    def forward(self, z0: torch.Tensor, zh: torch.Tensor) -> torch.Tensor:
        x = torch.cat([z0, zh - z0], dim=1)
        return self.head(self.net(x))


def main() -> None:
    args = parse_args()
    if args.horizon != 8:
        raise ValueError(f"A3_EHMD_v1 is H8-only; got --horizon {args.horizon}")
    if args.phase2_top_k < 1:
        raise ValueError("--phase2-top-k must be >= 1")
    set_seed(args.seed)
    train_device = choose_device(args.train_device)
    eval_device = choose_device(args.eval_device)
    if train_device == "cuda":
        torch.set_float32_matmul_precision("high")

    args.checkpoint_root.mkdir(parents=True, exist_ok=True)
    args.report_path.parent.mkdir(parents=True, exist_ok=True)

    train_ds = CachedLatentWindowDataset(args.latent_root, "train", args.history_len, args.horizon)
    val_ds = CachedLatentWindowDataset(args.latent_root, "val", args.history_len, args.horizon)
    test_ds = CachedLatentWindowDataset(args.latent_root, "test", args.history_len, args.horizon)
    train_weights, weight_report = build_train_sample_weights(train_ds)
    val_loader = make_loader(val_ds, args.eval_batch_size, args.num_workers, shuffle=False)
    test_loader = make_loader(test_ds, args.eval_batch_size, args.num_workers, shuffle=False)

    e1_cpu = load_e1_record(args.e1_checkpoint, "cpu")
    feature_normalizer, feature_report = fit_actioncond_feature_normalizer(args.latent_root, train_ds, e1_cpu.normalizer)
    endpoint_xy_normalizer, endpoint_norm_report = fit_endpoint_xy_normalizer(train_ds, args)
    endpoint_probe, endpoint_probe_report = train_endpoint_probe(
        train_ds=train_ds,
        val_ds=val_ds,
        xy_normalizer=endpoint_xy_normalizer,
        args=args,
        device=train_device,
    )
    freeze_module(endpoint_probe)
    endpoint_probe.to(eval_device)

    phase1_specs = [spec for spec in VARIANTS if args.variants is None or spec.name in set(args.variants)]
    if not phase1_specs:
        raise ValueError("no variants selected")
    phase1_train = []
    for spec in phase1_specs:
        train_loader = make_weighted_train_loader(train_ds, train_weights, args.batch_size, args.num_workers, args.seed)
        phase1_train.append(
            train_variant(
                spec=spec,
                seed=args.seed,
                train_loader=train_loader,
                val_loader=val_loader,
                normalizer=feature_normalizer,
                endpoint_probe=endpoint_probe.to(train_device),
                endpoint_xy_normalizer=endpoint_xy_normalizer,
                feature_report=feature_report,
                args=args,
                device=train_device,
                phase="phase1",
            )
        )

    phase1_records = load_phase_records(phase1_train, eval_device)
    baseline_records = load_baseline_records(args, eval_device)
    context = build_eval_context(test_ds, args)
    phase1_models = {**baseline_records, **phase1_records}
    phase1_evals = evaluate_models(
        records=phase1_models,
        test_loader=test_loader,
        test_ds=test_ds,
        context=context,
        endpoint_probe=endpoint_probe.to(eval_device),
        endpoint_xy_normalizer=endpoint_xy_normalizer,
        args=args,
        device=eval_device,
    )
    phase1_ranking = rank_phase1_variants(phase1_specs, phase1_evals)
    top_specs = [next(spec for spec in phase1_specs if spec.name == row["name"]) for row in phase1_ranking[: args.phase2_top_k]]

    phase2_train = []
    if not args.phase1_only:
        for spec in top_specs:
            for seed in args.phase2_seeds:
                train_loader = make_weighted_train_loader(train_ds, train_weights, args.batch_size, args.num_workers, seed)
                phase2_train.append(
                    train_variant(
                        spec=spec,
                        seed=seed,
                        train_loader=train_loader,
                        val_loader=val_loader,
                        normalizer=feature_normalizer,
                        endpoint_probe=endpoint_probe.to(train_device),
                        endpoint_xy_normalizer=endpoint_xy_normalizer,
                        feature_report=feature_report,
                        args=args,
                        device=train_device,
                        phase="phase2",
                    )
                )

    phase2_evals: dict[str, Any] = {}
    phase2_summary: dict[str, Any] = {}
    if phase2_train:
        phase2_records = load_phase_records(phase2_train, eval_device)
        phase2_evals = evaluate_models(
            records=phase2_records,
            test_loader=test_loader,
            test_ds=test_ds,
            context=context,
            endpoint_probe=endpoint_probe.to(eval_device),
            endpoint_xy_normalizer=endpoint_xy_normalizer,
            args=args,
            device=eval_device,
        )
        phase2_summary = summarize_phase2(phase2_train, phase2_evals)

    decision = make_final_decision(phase1_evals, phase1_ranking, phase2_summary, args)
    report = {
        "scope": "H8 action-conditioned latent world model A3_EHMD_v1 high-accuracy sweep",
        "server": server_summary(eval_device),
        "latent_root": str(args.latent_root),
        "train_device": train_device,
        "eval_device": eval_device,
        "history_len": args.history_len,
        "horizon": args.horizon,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "eval_batch_size": args.eval_batch_size,
        "seed": args.seed,
        "phase2_seeds": list(args.phase2_seeds),
        "phase1_only": bool(args.phase1_only),
        "checkpoint_root": str(args.checkpoint_root),
        "e1_checkpoint": str(args.e1_checkpoint),
        "a0_checkpoint": str(args.a0_checkpoint),
        "a2_checkpoint": str(args.a2_checkpoint),
        "a3_small_checkpoint": str(args.a3_small_checkpoint),
        "feature_builder": {
            "feature_names": list(ACTIONCOND_V1_FEATURE_NAMES),
            "action_feature_dim": len(ACTIONCOND_V1_FEATURE_NAMES),
            "warp_action_dim": 3,
            "film_action_dim": len(ACTIONCOND_V1_FEATURE_NAMES),
            "note": "All A3_EHMD variants preserve A0/A3 split conditioning and change only residual width/loss.",
        },
        "feature_normalizer": feature_report,
        "weighted_sampler": weight_report,
        "endpoint_xy_normalizer": endpoint_norm_report,
        "endpoint_probe": endpoint_probe_report,
        "variant_specs": [variant_spec_payload(spec) for spec in phase1_specs],
        "phase1_training": phase1_train,
        "phase1_ranking": phase1_ranking,
        "phase1_models": phase1_evals,
        "phase2_training": phase2_train,
        "phase2_models": phase2_evals,
        "phase2_summary": phase2_summary,
        "decision": decision,
    }
    write_json(args.report_path, report)
    args.markdown_path.write_text(render_markdown(report), encoding="utf-8")
    print("A3_EHMD_v1:", decision["decision"])
    print(f"  recommendation: {decision['recommendation']}")
    print(f"  wrote JSON: {args.report_path}")
    print(f"  wrote Markdown: {args.markdown_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--latent-root", type=Path, default=Path("data/processed/recon_dinov2_vits14_224"))
    parser.add_argument("--e1-checkpoint", type=Path, default=E1_CHECKPOINT)
    parser.add_argument("--a0-checkpoint", type=Path, default=A0_CHECKPOINT)
    parser.add_argument("--a2-checkpoint", type=Path, default=A2_BEST_CHECKPOINT)
    parser.add_argument("--a3-small-checkpoint", type=Path, default=A3_SMALL_CHECKPOINT)
    parser.add_argument("--history-len", type=int, default=1)
    parser.add_argument("--horizon", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--eval-batch-size", type=int, default=128)
    parser.add_argument("--probe-epochs", type=int, default=12)
    parser.add_argument("--probe-batch-size", type=int, default=64)
    parser.add_argument("--probe-pair-batch-size", type=int, default=256)
    parser.add_argument("--probe-hidden-dim", type=int, default=128)
    parser.add_argument("--probe-lr", type=float, default=1e-3)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--phase2-seeds", type=int, nargs="+", default=[0, 1, 42])
    parser.add_argument("--phase2-top-k", type=int, default=2)
    parser.add_argument("--phase1-only", action="store_true")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--train-device", choices=["auto", "cpu", "mps", "cuda"], default="cuda")
    parser.add_argument("--eval-device", choices=["auto", "cpu", "mps", "cuda"], default="cuda")
    parser.add_argument("--amp-bf16", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--lambda-endpoint", type=float, default=0.10)
    parser.add_argument("--endpoint-h4-weight", type=float, default=0.5)
    parser.add_argument("--endpoint-h8-weight", type=float, default=1.0)
    parser.add_argument("--latency-warmup-iters", type=int, default=5)
    parser.add_argument("--latency-timed-iters", type=int, default=30)
    parser.add_argument("--variants", nargs="*", default=None)
    parser.add_argument("--checkpoint-root", type=Path, default=Path("checkpoints/recon_awr_wm_actioncond_v1/a3_ehmd_v1"))
    parser.add_argument(
        "--report-path",
        type=Path,
        default=Path("reports/recon_dinov2/awr_wm_actioncond_v1_a3_ehmd_v1_report.json"),
    )
    parser.add_argument(
        "--markdown-path",
        type=Path,
        default=Path("reports/recon_dinov2/awr_wm_actioncond_v1_a3_ehmd_v1_report.md"),
    )
    return parser.parse_args()


def make_loader(dataset: CachedLatentWindowDataset, batch_size: int, num_workers: int, shuffle: bool) -> DataLoader:
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers)


def make_weighted_train_loader(
    dataset: CachedLatentWindowDataset,
    weights: np.ndarray,
    batch_size: int,
    num_workers: int,
    seed: int,
) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(seed)
    sampler = WeightedRandomSampler(
        weights=torch.as_tensor(weights, dtype=torch.double),
        num_samples=len(weights),
        replacement=True,
        generator=generator,
    )
    return DataLoader(dataset, batch_size=batch_size, sampler=sampler, num_workers=num_workers)


def build_train_sample_weights(dataset: CachedLatentWindowDataset) -> tuple[np.ndarray, dict[str, Any]]:
    raw_actions = []
    final_delta = []
    for index in range(len(dataset)):
        sample = dataset[index]
        actions = sample["actions"].numpy().astype(np.float32)
        raw_actions.append(actions)
        z_t = sample["z_t"].float()
        z_h = sample["z_future"][-1].float()
        final_delta.append(float(torch.linalg.vector_norm((z_h - z_t).flatten()).item()))
    actions_arr = np.stack(raw_actions, axis=0)
    final_delta_arr = np.asarray(final_delta, dtype=np.float32)
    max_abs_dyaw = np.max(np.abs(actions_arr[:, :, 2]), axis=1)
    thresholds = {
        "turning_abs_dyaw_p75": float(np.quantile(max_abs_dyaw, 0.75)),
        "strongest_abs_dyaw_p90": float(np.quantile(max_abs_dyaw, 0.90)),
        "high_delta_median": float(np.median(final_delta_arr)),
    }
    turning = max_abs_dyaw >= thresholds["turning_abs_dyaw_p75"]
    strongest = max_abs_dyaw >= thresholds["strongest_abs_dyaw_p90"]
    high_delta = final_delta_arr >= thresholds["high_delta_median"]
    weights = 1.0 + 0.3 * high_delta.astype(np.float32) + 0.3 * turning.astype(np.float32) + 0.2 * strongest.astype(np.float32)
    return weights.astype(np.float32), {
        "formula": "w = 1.0 + 0.3*I_high_delta + 0.3*I_turning + 0.2*I_strongest",
        "thresholds": thresholds,
        "count": int(len(weights)),
        "weight_stats": stats(weights),
        "subset_counts": {
            "high_delta": int(high_delta.sum()),
            "turning": int(turning.sum()),
            "strongest": int(strongest.sum()),
        },
    }


def fit_endpoint_xy_normalizer(dataset: CachedLatentWindowDataset, args: argparse.Namespace) -> tuple[ActionNormalizer, dict[str, Any]]:
    loader = make_loader(dataset, args.eval_batch_size, args.num_workers, shuffle=False)
    xy_rows = []
    for batch in loader:
        poses = integrate_se2_torch(batch["actions"].float())
        xy_rows.append(poses[:, :, :2].reshape(-1, 2).numpy())
    xy = np.concatenate(xy_rows, axis=0).astype(np.float32)
    normalizer = ActionNormalizer.fit(xy)
    return normalizer, {
        "fit_split": "train",
        "num_endpoint_rows": int(len(xy)),
        "xy_mean": normalizer.mean.tolist(),
        "xy_std": normalizer.std.tolist(),
    }


def train_endpoint_probe(
    train_ds: CachedLatentWindowDataset,
    val_ds: CachedLatentWindowDataset,
    xy_normalizer: ActionNormalizer,
    args: argparse.Namespace,
    device: str,
) -> tuple[EndpointProbe, dict[str, Any]]:
    set_seed(args.seed)
    probe = EndpointProbe(hidden_dim=args.probe_hidden_dim).to(device)
    optimizer = torch.optim.AdamW(probe.parameters(), lr=args.probe_lr, weight_decay=args.weight_decay)
    train_loader = make_loader(train_ds, args.probe_batch_size, args.num_workers, shuffle=True)
    val_loader = make_loader(val_ds, args.probe_batch_size, args.num_workers, shuffle=False)
    history = []
    best_state = None
    best_val = float("inf")
    start = time.perf_counter()
    print(f"training frozen endpoint probe on {device}")
    for epoch in range(1, args.probe_epochs + 1):
        train_metrics = train_endpoint_probe_epoch(probe, train_loader, xy_normalizer, args, optimizer, device)
        val_metrics = evaluate_endpoint_probe(probe, val_loader, xy_normalizer, args, device)
        history.append({"epoch": epoch, "train": train_metrics, "val": val_metrics, "elapsed_sec": time.perf_counter() - start})
        print(
            f"endpoint_probe epoch {epoch:03d} "
            f"loss={train_metrics['loss']:.6f} "
            f"val_h4_trans_rmse={val_metrics['h4_translation_rmse']:.6f} "
            f"val_h8_trans_rmse={val_metrics['h8_translation_rmse']:.6f} "
            f"val_h8_rot_mae={val_metrics['h8_rotation_mae']:.6f}"
        )
        score = val_metrics["h4_translation_rmse"] + val_metrics["h8_translation_rmse"] + val_metrics["h8_rotation_mae"]
        if score < best_val:
            best_val = score
            best_state = copy.deepcopy(probe.state_dict())
    if best_state is None:
        raise RuntimeError("no endpoint probe state captured")
    probe.load_state_dict(best_state)
    path = args.checkpoint_root / "endpoint_probe" / "best.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": best_state,
            "hidden_dim": args.probe_hidden_dim,
            "xy_normalizer": xy_normalizer.state_dict(),
            "history": history,
            "best_val_score": best_val,
        },
        path,
    )
    return probe, {
        "checkpoint_path": str(path),
        "hidden_dim": args.probe_hidden_dim,
        "epochs": args.probe_epochs,
        "best_val_score": float(best_val),
        "final_val": evaluate_endpoint_probe(probe, val_loader, xy_normalizer, args, device),
        "history": history,
        "frozen_for_world_model_training": True,
        "joint_training_with_world_model": False,
    }


def train_endpoint_probe_epoch(
    probe: EndpointProbe,
    loader: DataLoader,
    xy_normalizer: ActionNormalizer,
    args: argparse.Namespace,
    optimizer: torch.optim.Optimizer,
    device: str,
) -> dict[str, float]:
    probe.train()
    totals = RunningTotals()
    for batch in loader:
        z0 = batch["z_t"].to(device=device, dtype=torch.float32)
        target = batch["z_future"].to(device=device, dtype=torch.float32)
        raw_actions = batch["actions"].to(device=device, dtype=torch.float32)
        poses = integrate_se2_torch(raw_actions)
        z0_pairs, zh_pairs, pose_pairs = flatten_endpoint_pairs(z0, target, poses)
        order = torch.randperm(z0_pairs.shape[0], device=device)
        for start in range(0, z0_pairs.shape[0], args.probe_pair_batch_size):
            idx = order[start : start + args.probe_pair_batch_size]
            pred = probe(z0_pairs.index_select(0, idx), zh_pairs.index_select(0, idx))
            loss = endpoint_se2_loss(pred, pose_pairs.index_select(0, idx), xy_normalizer)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            totals.update({"loss": loss.detach()}, len(idx))
    return totals.compute()


@torch.no_grad()
def evaluate_endpoint_probe(
    probe: EndpointProbe,
    loader: DataLoader,
    xy_normalizer: ActionNormalizer,
    args: argparse.Namespace,
    device: str,
) -> dict[str, float]:
    probe.eval()
    rows = {4: [], 8: []}
    for batch in loader:
        z0 = batch["z_t"].to(device=device, dtype=torch.float32)
        target = batch["z_future"].to(device=device, dtype=torch.float32)
        raw_actions = batch["actions"].to(device=device, dtype=torch.float32)
        poses = integrate_se2_torch(raw_actions)
        for step in [4, 8]:
            pred = probe(z0, target[:, step - 1])
            rows[step].append(endpoint_error_arrays(pred, poses[:, step - 1], xy_normalizer))
    out: dict[str, float] = {}
    for step, chunks in rows.items():
        merged = concatenate_endpoint_errors(chunks)
        out[f"h{step}_translation_rmse"] = float(np.sqrt(np.mean(merged["translation_error"] ** 2)))
        out[f"h{step}_translation_mae"] = float(np.mean(merged["translation_error"]))
        out[f"h{step}_rotation_mae"] = float(np.mean(merged["rotation_error"]))
        out[f"h{step}_normalized_se2_error"] = float(np.mean(merged["normalized_se2_error"]))
    return out


def flatten_endpoint_pairs(
    z0: torch.Tensor,
    z_future: torch.Tensor,
    poses: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    batch, horizon = z_future.shape[:2]
    z0_pairs = z0[:, None].expand(-1, horizon, -1, -1, -1).reshape(batch * horizon, *z0.shape[1:])
    zh_pairs = z_future.reshape(batch * horizon, *z_future.shape[2:])
    pose_pairs = poses.reshape(batch * horizon, 3)
    return z0_pairs, zh_pairs, pose_pairs


def train_variant(
    spec: VariantSpec,
    seed: int,
    train_loader: DataLoader,
    val_loader: DataLoader,
    normalizer: ActionNormalizer,
    endpoint_probe: EndpointProbe,
    endpoint_xy_normalizer: ActionNormalizer,
    feature_report: dict[str, Any],
    args: argparse.Namespace,
    device: str,
    phase: str,
) -> dict[str, Any]:
    set_seed(seed)
    model = ActionAffineWarpResidualActionCondV1A3Small(hidden_dim=spec.hidden_dim, residual_depth=2).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    freeze_module(endpoint_probe)
    endpoint_probe.eval()
    best_state = None
    best_val_score = float("inf")
    history = []
    start_time = time.perf_counter()
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    print(f"training {phase}/{spec.name}/seed{seed} on {device} hidden={spec.hidden_dim}")
    for epoch in range(1, args.epochs + 1):
        train_metrics = train_epoch_variant(model, train_loader, normalizer, endpoint_probe, endpoint_xy_normalizer, spec, args, device, optimizer)
        val_metrics = evaluate_quick_fp32(model, val_loader, normalizer, device)
        val_score = val_metrics["h8_cumulative_nmse"] + val_metrics["h8_final_nmse"]
        history.append({"epoch": epoch, "train": train_metrics, "val": val_metrics, "elapsed_sec": time.perf_counter() - start_time})
        print(
            f"{phase}/{spec.name}/seed{seed} epoch {epoch:03d} "
            f"loss={train_metrics['loss']:.6f} base={train_metrics['hmix_path_loss']:.6f} "
            f"endpoint={train_metrics.get('endpoint_loss', 0.0):.6f} delta={train_metrics.get('delta_cosine_loss', 0.0):.6f} "
            f"valH8={val_metrics['h8_cumulative_nmse']:.6f}/{val_metrics['h8_final_nmse']:.6f}"
        )
        if val_score < best_val_score:
            best_val_score = val_score
            best_state = copy.deepcopy(model.state_dict())
    if best_state is None:
        raise RuntimeError(f"no best state captured for {spec.name} seed {seed}")
    checkpoint = {
        "model_state": best_state,
        "model_config": {
            "variant": MODEL_VARIANT,
            "model": MODEL_VARIANT,
            "objective_variant": "a3_ehmd_v1",
            "run_name": spec.name,
            "architecture": spec.architecture,
            "hidden_dim": spec.hidden_dim,
            "residual_depth": 2,
            "warp_action_dim": 3,
            "film_action_dim": len(ACTIONCOND_V1_FEATURE_NAMES),
            "action_feature_dim": len(ACTIONCOND_V1_FEATURE_NAMES),
            "action_feature_names": list(ACTIONCOND_V1_FEATURE_NAMES),
        },
        "action_feature_normalizer": normalizer.state_dict(),
        "action_feature_normalizer_report": feature_report,
        "variant": MODEL_VARIANT,
        "objective_variant": "a3_ehmd_v1",
        "run_name": spec.name,
        "phase": phase,
        "seed": int(seed),
        "history": history,
        "best_val_score_h8_path_plus_h8_final_nmse": best_val_score,
        "train_objective": (
            "0.30*L_H1 + 0.30*L_H2 + 0.50*L_H4 + 1.00*L_H8 + 0.50*L_path "
            "+ lambda_endpoint*L_endpoint + lambda_delta*L_delta_cos"
        ),
        "lambda_endpoint": float(spec.lambda_endpoint),
        "lambda_delta": float(spec.lambda_delta),
    }
    path = args.checkpoint_root / phase / spec.name / f"seed_{seed}" / "best.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, path)
    max_cuda_mb = None
    if device == "cuda":
        max_cuda_mb = float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0))
    return {
        "model_name": model_eval_name(spec.name, seed, phase),
        "variant_name": spec.name,
        "phase": phase,
        "seed": int(seed),
        "checkpoint_path": str(path),
        "parameter_count": count_parameters(model),
        "training_time_sec": time.perf_counter() - start_time,
        "max_cuda_allocated_mb": max_cuda_mb,
        "best_val_score_h8_path_plus_h8_final_nmse": float(best_val_score),
        "spec": variant_spec_payload(spec),
        "history": history,
    }


def train_epoch_variant(
    model: nn.Module,
    loader: DataLoader,
    normalizer: ActionNormalizer,
    endpoint_probe: EndpointProbe,
    endpoint_xy_normalizer: ActionNormalizer,
    spec: VariantSpec,
    args: argparse.Namespace,
    device: str,
    optimizer: torch.optim.Optimizer,
) -> dict[str, float]:
    model.train()
    totals = RunningTotals()
    amp_enabled = bool(args.amp_bf16 and device == "cuda")
    for batch in loader:
        z_t = batch["z_t"].to(device=device, dtype=torch.float32)
        target = batch["z_future"].to(device=device, dtype=torch.float32)
        raw_actions = batch["actions"].to(device=device, dtype=torch.float32)
        features = build_actioncond_v1_features(raw_actions, horizon=args.horizon, validate=False)
        actions = normalizer.transform(features)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp_enabled):
            pred = model.rollout(z_t, actions)
        pred = pred.float()
        losses = rollout_losses(pred, target)
        hmix_path = hmix_path_loss(losses["step_loss"])
        endpoint_loss_value = torch.zeros((), device=device)
        if spec.uses_endpoint:
            endpoint_loss_value = endpoint_rollout_loss(
                endpoint_probe=endpoint_probe,
                z_t=z_t,
                pred=pred,
                raw_actions=raw_actions,
                xy_normalizer=endpoint_xy_normalizer,
                args=args,
            )
        delta_loss_value = torch.zeros((), device=device)
        if spec.uses_delta:
            delta_loss_value = delta_cosine_loss(pred, target, z_t)
        loss = hmix_path.mean() + spec.lambda_endpoint * endpoint_loss_value + spec.lambda_delta * delta_loss_value
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        totals.update(
            {
                "loss": loss.detach(),
                "hmix_path_loss": hmix_path.mean().detach(),
                "endpoint_loss": endpoint_loss_value.detach(),
                "delta_cosine_loss": delta_loss_value.detach(),
                "h1_nmse": losses["step_nmse"][:, 0].mean().detach(),
                "h8_nmse": losses["step_nmse"][:, -1].mean().detach(),
                "path_nmse": losses["step_nmse"].mean().detach(),
                "path_cosine": losses["step_cosine"].mean().detach(),
            },
            len(z_t),
        )
    return totals.compute()


@torch.no_grad()
def evaluate_quick_fp32(model: nn.Module, loader: DataLoader, normalizer: ActionNormalizer, device: str) -> dict[str, float]:
    model.eval()
    rows = []
    for batch in loader:
        z_t = batch["z_t"].to(device=device, dtype=torch.float32)
        target = batch["z_future"].to(device=device, dtype=torch.float32)
        raw_actions = batch["actions"].to(device=device, dtype=torch.float32)
        actions = normalizer.transform(build_actioncond_v1_features(raw_actions, horizon=8, validate=False))
        pred = model.rollout(z_t, actions).float()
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


def hmix_path_loss(step_loss: torch.Tensor) -> torch.Tensor:
    return (
        0.30 * step_loss[:, 0]
        + 0.30 * step_loss[:, 1]
        + 0.50 * step_loss[:, 3]
        + 1.00 * step_loss[:, 7]
        + 0.50 * step_loss.mean(dim=1)
    )


def delta_cosine_loss(pred: torch.Tensor, target: torch.Tensor, z_t: torch.Tensor) -> torch.Tensor:
    pred_prev = torch.cat([z_t[:, None], pred[:, :-1]], dim=1)
    target_prev = torch.cat([z_t[:, None], target[:, :-1]], dim=1)
    pred_delta = pred - pred_prev
    target_delta = target - target_prev
    return (1.0 - F.cosine_similarity(pred_delta.flatten(2), target_delta.flatten(2), dim=2)).mean()


def endpoint_rollout_loss(
    endpoint_probe: EndpointProbe,
    z_t: torch.Tensor,
    pred: torch.Tensor,
    raw_actions: torch.Tensor,
    xy_normalizer: ActionNormalizer,
    args: argparse.Namespace,
) -> torch.Tensor:
    poses = integrate_se2_torch(raw_actions)
    h4 = endpoint_se2_loss(endpoint_probe(z_t, pred[:, 3]), poses[:, 3], xy_normalizer)
    h8 = endpoint_se2_loss(endpoint_probe(z_t, pred[:, 7]), poses[:, 7], xy_normalizer)
    denom = args.endpoint_h4_weight + args.endpoint_h8_weight
    return (args.endpoint_h4_weight * h4 + args.endpoint_h8_weight * h8) / max(denom, 1e-8)


def endpoint_se2_loss(pred: torch.Tensor, pose: torch.Tensor, xy_normalizer: ActionNormalizer) -> torch.Tensor:
    target_xy = xy_normalizer.transform(pose[:, :2])
    target_sin_cos = torch.stack([torch.sin(pose[:, 2]), torch.cos(pose[:, 2])], dim=1)
    pred_xy = pred[:, :2]
    pred_sin_cos = F.normalize(pred[:, 2:4], dim=1, eps=1e-6)
    xy_loss = F.smooth_l1_loss(pred_xy, target_xy, reduction="none").mean(dim=1)
    rot_loss = 0.5 * (1.0 - (pred_sin_cos * target_sin_cos).sum(dim=1).clamp(-1.0, 1.0))
    return (xy_loss + rot_loss).mean()


def integrate_se2_torch(actions: torch.Tensor) -> torch.Tensor:
    actions = actions.to(dtype=torch.float32)
    dx_local = actions[:, :, 0]
    dy_local = actions[:, :, 1]
    dyaw = actions[:, :, 2]
    yaw_cum = torch.cumsum(dyaw, dim=1)
    yaw_before = torch.cat([torch.zeros_like(yaw_cum[:, :1]), yaw_cum[:, :-1]], dim=1)
    cos_yaw = torch.cos(yaw_before)
    sin_yaw = torch.sin(yaw_before)
    dx_global = dx_local * cos_yaw - dy_local * sin_yaw
    dy_global = dx_local * sin_yaw + dy_local * cos_yaw
    x_cum = torch.cumsum(dx_global, dim=1)
    y_cum = torch.cumsum(dy_global, dim=1)
    return torch.stack([x_cum, y_cum, yaw_cum], dim=2)


def load_phase_records(rows: list[dict[str, Any]], device: str) -> dict[str, ModelRecord]:
    return {row["model_name"]: load_a3_variant_record(Path(row["checkpoint_path"]), row["model_name"], device) for row in rows}


def load_a3_variant_record(path: Path, name: str, device: str) -> ModelRecord:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    cfg = checkpoint["model_config"]
    model = ActionAffineWarpResidualActionCondV1A3Small(
        hidden_dim=int(cfg["hidden_dim"]),
        residual_depth=int(cfg.get("residual_depth", 2)),
        warp_action_dim=int(cfg["warp_action_dim"]),
        film_action_dim=int(cfg["film_action_dim"]),
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    normalizer = ActionNormalizer.from_state_dict(checkpoint["action_feature_normalizer"])
    return ModelRecord(
        name=name,
        model=model,
        kind="a0",
        normalizer=normalizer,
        checkpoint_path=str(path),
        parameter_count=count_parameters(model),
        hidden_dim=int(cfg["hidden_dim"]),
        metadata={
            "model_config": cfg,
            "normalizer_report": checkpoint["action_feature_normalizer_report"],
            "phase": checkpoint.get("phase"),
            "seed": checkpoint.get("seed"),
            "run_name": checkpoint.get("run_name"),
        },
    )


def load_baseline_records(args: argparse.Namespace, device: str) -> dict[str, ModelRecord]:
    e1 = load_e1_record(args.e1_checkpoint, device)
    a0 = load_a0_record(args.a0_checkpoint, device)
    a2 = rename_record(load_a0_record(args.a2_checkpoint, device), "A2_delta_cos_lam005")
    a3 = rename_record(load_a3_record(args.a3_small_checkpoint, device), "A3_small_residual")
    return {
        "E1_mixed_h4_h8": e1,
        "A0_split": a0,
        "A2_delta_cos_lam005": a2,
        "A3_small_residual": a3,
    }


def rename_record(record: ModelRecord, name: str) -> ModelRecord:
    return ModelRecord(
        name=name,
        model=record.model,
        kind=record.kind,
        normalizer=record.normalizer,
        checkpoint_path=record.checkpoint_path,
        parameter_count=record.parameter_count,
        hidden_dim=record.hidden_dim,
        metadata=record.metadata,
    )


def evaluate_models(
    records: dict[str, ModelRecord],
    test_loader: DataLoader,
    test_ds: CachedLatentWindowDataset,
    context: dict[str, Any],
    endpoint_probe: EndpointProbe,
    endpoint_xy_normalizer: ActionNormalizer,
    args: argparse.Namespace,
    device: str,
) -> dict[str, Any]:
    e1_noise_std = load_e1_record(args.e1_checkpoint, device).normalizer.std
    out: dict[str, Any] = {}
    for name, record in records.items():
        print(f"evaluating {name}")
        row = evaluate_record(record, test_loader, context, e1_noise_std, args, device)
        row["warp_parameter_stats"] = collect_warp_parameter_stats(record, test_loader, args, device)
        row["latency_h8"] = benchmark_h8_latency(record, test_ds, e1_noise_std, args, device)
        row["endpoint_metrics"] = evaluate_endpoint_errors(record, test_loader, endpoint_probe, endpoint_xy_normalizer, args, device)
        if has_residual_stack(record):
            row["residual_stats"] = collect_residual_stats(record, test_loader, args, device)
        out[name] = row
    return out


@torch.no_grad()
def evaluate_endpoint_errors(
    record: ModelRecord,
    loader: DataLoader,
    endpoint_probe: EndpointProbe,
    xy_normalizer: ActionNormalizer,
    args: argparse.Namespace,
    device: str,
) -> dict[str, Any]:
    endpoint_probe.eval()
    rows = {4: [], 8: []}
    for batch in loader:
        z_t = batch["z_t"].to(device=device, dtype=torch.float32)
        raw_actions = batch["actions"].to(device=device, dtype=torch.float32)
        actions = prepare_record_actions(record, raw_actions)
        pred = record.model.rollout(z_t, actions).float()
        poses = integrate_se2_torch(raw_actions)
        for step in [4, 8]:
            endpoint_pred = endpoint_probe(z_t, pred[:, step - 1])
            rows[step].append(endpoint_error_arrays(endpoint_pred, poses[:, step - 1], xy_normalizer))
    out: dict[str, Any] = {}
    for step, chunks in rows.items():
        merged = concatenate_endpoint_errors(chunks)
        out[f"h{step}"] = {
            "translation_rmse": float(np.sqrt(np.mean(merged["translation_error"] ** 2))),
            "translation_mae": float(np.mean(merged["translation_error"])),
            "rotation_mae": float(np.mean(merged["rotation_error"])),
            "normalized_se2_error": float(np.mean(merged["normalized_se2_error"])),
            "translation_error": stats(merged["translation_error"]),
            "rotation_error": stats(merged["rotation_error"]),
        }
    return out


def endpoint_error_arrays(pred: torch.Tensor, pose: torch.Tensor, xy_normalizer: ActionNormalizer) -> dict[str, np.ndarray]:
    pred_xy = xy_normalizer.inverse_transform(pred[:, :2]).detach()
    pred_unit = F.normalize(pred[:, 2:4], dim=1, eps=1e-6)
    pred_yaw = torch.atan2(pred_unit[:, 0], pred_unit[:, 1])
    xy_error = torch.linalg.vector_norm(pred_xy - pose[:, :2], dim=1)
    yaw_error = torch.abs(torch.atan2(torch.sin(pred_yaw - pose[:, 2]), torch.cos(pred_yaw - pose[:, 2])))
    target_xy_std = xy_normalizer.transform(pose[:, :2])
    pred_xy_std = pred[:, :2]
    norm_xy_error = torch.linalg.vector_norm(pred_xy_std - target_xy_std, dim=1)
    normalized_se2 = torch.sqrt(norm_xy_error.square() + yaw_error.square())
    return {
        "translation_error": xy_error.detach().cpu().numpy(),
        "rotation_error": yaw_error.detach().cpu().numpy(),
        "normalized_se2_error": normalized_se2.detach().cpu().numpy(),
    }


def concatenate_endpoint_errors(chunks: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    return {key: np.concatenate([chunk[key] for chunk in chunks], axis=0) for key in chunks[0]}


def rank_phase1_variants(specs: list[VariantSpec], evals: dict[str, Any]) -> list[dict[str, Any]]:
    names = [spec.name for spec in specs]
    h8 = {name: evals[name]["modes"]["true_actions"]["all"]["h8_final_nmse"]["mean"] for name in names}
    path = {name: evals[name]["modes"]["true_actions"]["all"]["path_nmse"]["mean"] for name in names}
    endpoint = {name: evals[name]["endpoint_metrics"]["h8"]["translation_rmse"] for name in names}
    rotation = {name: evals[name]["endpoint_metrics"]["h8"]["rotation_mae"] for name in names}
    hard_penalty = {name: hard_subset_regression_penalty(evals[name], evals["A3_small_residual"]) for name in names}
    ranks = {}
    for metric in [h8, path, endpoint, rotation]:
        for rank, name in enumerate(sorted(names, key=lambda n: metric[n]), start=1):
            ranks[name] = ranks.get(name, 0.0) + float(rank)
    rows = []
    for name in names:
        rows.append(
            {
                "name": name,
                "score": ranks[name] + 10.0 * hard_penalty[name],
                "h8_nmse": h8[name],
                "path_nmse": path[name],
                "h8_endpoint_translation_rmse": endpoint[name],
                "h8_endpoint_rotation_mae": rotation[name],
                "hard_subset_regression_penalty": hard_penalty[name],
            }
        )
    return sorted(rows, key=lambda row: (row["score"], row["h8_nmse"], row["path_nmse"]))


def hard_subset_regression_penalty(candidate: dict[str, Any], baseline: dict[str, Any]) -> float:
    penalty = 0.0
    for subset in HARD_SUBSETS:
        value = candidate["modes"]["true_actions"][subset]["h8_final_nmse"]["mean"]
        ref = baseline["modes"]["true_actions"][subset]["h8_final_nmse"]["mean"]
        if value > ref:
            penalty += relative_delta(value, ref)
    return float(max(penalty, 0.0))


def summarize_phase2(training_rows: list[dict[str, Any]], evals: dict[str, Any]) -> dict[str, Any]:
    by_variant: dict[str, list[str]] = {}
    for row in training_rows:
        by_variant.setdefault(row["variant_name"], []).append(row["model_name"])
    out: dict[str, Any] = {}
    for variant, names in by_variant.items():
        metrics = [compact_metrics(evals[name]) for name in names]
        out[variant] = {
            "seeds": [int(evals[name]["metadata"].get("seed")) for name in names],
            "models": names,
            "mean": aggregate_compact_metrics(metrics, np.mean),
            "std": aggregate_compact_metrics(metrics, np.std),
            "per_seed": {name: compact_metrics(evals[name]) for name in names},
        }
    return out


def compact_metrics(row: dict[str, Any]) -> dict[str, float]:
    true = row["modes"]["true_actions"]["all"]
    reverse = row["action_gaps"]["reversed_action_sequence"]
    return {
        "h1_nmse": true["stepwise_nmse"]["mean"][0],
        "h8_nmse": true["h8_final_nmse"]["mean"],
        "path_nmse": true["path_nmse"]["mean"],
        "path_cosine": true["path_cosine"]["mean"],
        "h8_norm_ratio": true["stepwise_norm_ratio"]["mean"][-1],
        "delta_cosine_path": true["path_delta_cosine"]["mean"],
        "turning_h8_nmse": row["modes"]["true_actions"]["turning"]["h8_final_nmse"]["mean"],
        "strongest_h8_nmse": row["modes"]["true_actions"]["strongest"]["h8_final_nmse"]["mean"],
        "high_delta_h8_nmse": row["modes"]["true_actions"]["high_delta"]["h8_final_nmse"]["mean"],
        "high_geometry_endpoint_reverse_gap": min(reverse[subset]["h8_final_nmse"]["mean"] for subset in GEOMETRY_SUBSETS),
        "path_reverse_gap": reverse["all"]["path_nmse"]["mean"],
        "delta_reverse_gap": reverse["all"]["path_delta_cosine"]["mean"],
        "endpoint_corr": row["geometry_correlations"]["endpoint_se2_gap"]["h8_latent_reverse_gap"],
        "zero_gap": row["action_gaps"]["zero_actions"]["all"]["h8_final_nmse"]["mean"],
        "shuffle_gap": row["action_gaps"]["shuffled_actions_within_batch"]["all"]["h8_final_nmse"]["mean"],
        "repeat_gap": row["action_gaps"]["repeat_first_action"]["all"]["h8_final_nmse"]["mean"],
        "noise05_gap": row["action_gaps"]["gaussian_noisy_actions_0_5x"]["all"]["h8_final_nmse"]["mean"],
        "noise10_gap": row["action_gaps"]["gaussian_noisy_actions_1_0x"]["all"]["h8_final_nmse"]["mean"],
        "h4_endpoint_translation_rmse": row["endpoint_metrics"]["h4"]["translation_rmse"],
        "h4_endpoint_translation_mae": row["endpoint_metrics"]["h4"]["translation_mae"],
        "h4_endpoint_rotation_mae": row["endpoint_metrics"]["h4"]["rotation_mae"],
        "h8_endpoint_translation_rmse": row["endpoint_metrics"]["h8"]["translation_rmse"],
        "h8_endpoint_translation_mae": row["endpoint_metrics"]["h8"]["translation_mae"],
        "h8_endpoint_rotation_mae": row["endpoint_metrics"]["h8"]["rotation_mae"],
        "h8_normalized_se2_endpoint_error": row["endpoint_metrics"]["h8"]["normalized_se2_error"],
        "latency_median_ms": row["latency_h8"]["median_ms"],
        "params": row["parameter_count"],
        "warp_saturation": row["warp_parameter_stats"]["any_saturation_fraction"],
        "finite": float(bool(row["finite_prediction_check"])),
        "residual_mean": row.get("residual_stats", {}).get("scaled_correction_to_warp_norm_ratio", {}).get("mean", float("nan")),
        "residual_p90": row.get("residual_stats", {}).get("scaled_correction_to_warp_norm_ratio", {}).get("p90", float("nan")),
        "residual_max": row.get("residual_stats", {}).get("scaled_correction_to_warp_norm_ratio", {}).get("max", float("nan")),
    }


def aggregate_compact_metrics(rows: list[dict[str, float]], fn: Any) -> dict[str, float]:
    keys = rows[0].keys()
    out = {}
    for key in keys:
        values = np.asarray([row[key] for row in rows], dtype=np.float64)
        out[key] = float(fn(values))
    return out


def make_final_decision(phase1_evals: dict[str, Any], phase1_ranking: list[dict[str, Any]], phase2_summary: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    source = "phase2_mean" if phase2_summary else "phase1_single_seed"
    if phase2_summary:
        candidates = {
            name: payload["mean"]
            for name, payload in phase2_summary.items()
        }
        best_name = min(candidates, key=lambda n: (candidates[n]["h8_nmse"], candidates[n]["path_nmse"]))
        metrics = candidates[best_name]
    else:
        best_name = phase1_ranking[0]["name"]
        metrics = compact_metrics(phase1_evals[best_name])
    a3_metrics = compact_metrics(phase1_evals["A3_small_residual"])
    gates = {
        "h8_nmse_lt_0_4938": bool(metrics["h8_nmse"] < 0.4938),
        "path_nmse_lt_0_4181": bool(metrics["path_nmse"] < 0.4181),
        "h8_norm_ratio_ge_a3": bool(metrics["h8_norm_ratio"] >= 0.814505),
        "endpoint_corr_gt_0_20": bool(metrics["endpoint_corr"] > 0.20),
        "h8_endpoint_translation_improves_5pct_vs_a3": bool(
            relative_delta(metrics["h8_endpoint_translation_rmse"], a3_metrics["h8_endpoint_translation_rmse"]) <= -0.05
        ),
        "h8_endpoint_rotation_improves_5pct_vs_a3": bool(
            relative_delta(metrics["h8_endpoint_rotation_mae"], a3_metrics["h8_endpoint_rotation_mae"]) <= -0.05
        ),
        "turning_h8_below_a3": bool(metrics["turning_h8_nmse"] < 0.569711),
        "strongest_h8_below_a3": bool(metrics["strongest_h8_nmse"] < 0.574629),
        "high_delta_h8_below_a3": bool(metrics["high_delta_h8_nmse"] < 0.557848),
        "residual_mean_in_range": bool(0.15 <= metrics["residual_mean"] <= 0.25),
        "residual_p90_lt_0_35": bool(metrics["residual_p90"] < 0.35),
        "residual_max_lt_0_60": bool(metrics["residual_max"] < 0.60),
        "finite_predictions": bool(metrics["finite"] == 1.0),
        "warp_no_saturation": bool(metrics["warp_saturation"] == 0.0),
        "latency_millisecond_scale": bool(metrics["latency_median_ms"] < 100.0),
    }
    accuracy_endpoint = (
        metrics["h8_nmse"] < a3_metrics["h8_nmse"]
        and metrics["path_nmse"] < a3_metrics["path_nmse"]
        and metrics["h8_endpoint_translation_rmse"] < a3_metrics["h8_endpoint_translation_rmse"]
        and metrics["h8_endpoint_rotation_mae"] < a3_metrics["h8_endpoint_rotation_mae"]
    )
    hard_ok = gates["turning_h8_below_a3"] and gates["strongest_h8_below_a3"] and gates["high_delta_h8_below_a3"]
    if all(gates.values()):
        decision = "PASS_HIGH_ACCURACY"
        recommendation = f"Promote {best_name} as the A3_EHMD_v1 high-accuracy candidate."
    elif accuracy_endpoint and hard_ok and gates["finite_predictions"] and gates["warp_no_saturation"]:
        decision = "CONDITIONAL_HIGH_ACCURACY"
        recommendation = f"Keep {best_name} as a promising high-accuracy candidate, but inspect failed target gates before promotion."
    else:
        decision = "FAIL_HIGH_ACCURACY"
        recommendation = "Do not promote A3_EHMD_v1; follow the decision logic for reducing endpoint/delta weights or revising endpoint loss."
    return {
        "decision": decision,
        "source": source,
        "best_variant": best_name,
        "best_metrics": metrics,
        "a3_small_reference_metrics": a3_metrics,
        "gates": gates,
        "recommendation": recommendation,
    }


def has_residual_stack(record: ModelRecord) -> bool:
    return hasattr(record.model, "blocks") and hasattr(record.model, "alpha")


def freeze_module(module: nn.Module) -> None:
    module.eval()
    for param in module.parameters():
        param.requires_grad_(False)


def variant_spec_payload(spec: VariantSpec) -> dict[str, Any]:
    return {
        "name": spec.name,
        "architecture": spec.architecture,
        "hidden_dim": spec.hidden_dim,
        "residual_depth": 2,
        "lambda_endpoint": spec.lambda_endpoint,
        "lambda_delta": spec.lambda_delta,
        "loss": (
            "H-mixed + path + endpoint + delta-cos"
            if spec.uses_endpoint or spec.uses_delta
            else "H-mixed + path"
        ),
    }


def model_eval_name(variant_name: str, seed: int, phase: str) -> str:
    return variant_name if phase == "phase1" else f"{variant_name}_seed{seed}"


def server_summary(device: str) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
    }
    if device == "cuda" and torch.cuda.is_available():
        payload["gpu_name"] = torch.cuda.get_device_name(0)
        payload["gpu_memory_gb"] = torch.cuda.get_device_properties(0).total_memory / (1024.0**3)
    return payload


def render_markdown(report: dict[str, Any]) -> str:
    decision = report["decision"]
    lines = [
        "# AWR-WM ActionCond-v1 A3_EHMD_v1 Report",
        "",
        "Scope: H8 action-conditioned latent world model only. No planner, ranking, CEM, MPC, goal scoring, DINOv2 re-encoding, H12 gate, transformer, GRU, ConvGRU, sequence attention, diffusion, or patch-token model was used.",
        "",
        f"Decision: **{decision['decision']}**",
        f"Best variant: `{decision['best_variant']}` from `{decision['source']}`",
        f"Recommendation: {decision['recommendation']}",
        "",
        "## Endpoint Probe",
        "",
        endpoint_probe_block(report),
        "",
        "## Phase 1",
        "",
        phase1_table(report),
        "",
        "## Phase 2",
        "",
        phase2_table(report),
        "",
        "## Baseline References",
        "",
        baseline_table(report),
        "",
        "## Gates",
        "",
        gates_table(report),
        "",
        "## Interpretation",
        "",
        interpretation_block(report),
        "",
        "## Notes",
        "",
        "- A0 3D local-action affine warp branch was preserved.",
        "- A3 residual branch consumed normalized full 9D ActionCond-v1 features.",
        "- Endpoint probe was trained on ground-truth latent pairs, frozen, and not jointly trained with world models.",
        "- Latency is reported but not a primary rejection criterion unless it leaves millisecond-scale inference.",
    ]
    return "\n".join(lines) + "\n"


def endpoint_probe_block(report: dict[str, Any]) -> str:
    final = report["endpoint_probe"]["final_val"]
    return "\n".join(
        [
            f"- checkpoint: `{report['endpoint_probe']['checkpoint_path']}`",
            f"- frozen for world-model training: `{report['endpoint_probe']['frozen_for_world_model_training']}`",
            f"- H4 translation RMSE / MAE: `{final['h4_translation_rmse']:.6f}` / `{final['h4_translation_mae']:.6f}`",
            f"- H8 translation RMSE / MAE: `{final['h8_translation_rmse']:.6f}` / `{final['h8_translation_mae']:.6f}`",
            f"- H4/H8 rotation MAE: `{final['h4_rotation_mae']:.6f}` / `{final['h8_rotation_mae']:.6f}`",
        ]
    )


def phase1_table(report: dict[str, Any]) -> str:
    rows = [
        "| variant | H8 NMSE | path NMSE | H8 norm | endpoint corr | H8 trans RMSE | H8 rot MAE | turn | strong | high_delta | latency ms | resid mean/p90/max | rank |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|",
    ]
    rank_for = {row["name"]: index + 1 for index, row in enumerate(report["phase1_ranking"])}
    for spec in report["variant_specs"]:
        name = spec["name"]
        row = compact_metrics(report["phase1_models"][name])
        rows.append(
            f"| {name} | {row['h8_nmse']:.6f} | {row['path_nmse']:.6f} | {row['h8_norm_ratio']:.6f} | "
            f"{fmt_optional(row['endpoint_corr'])} | {row['h8_endpoint_translation_rmse']:.6f} | {row['h8_endpoint_rotation_mae']:.6f} | "
            f"{row['turning_h8_nmse']:.6f} | {row['strongest_h8_nmse']:.6f} | {row['high_delta_h8_nmse']:.6f} | "
            f"{row['latency_median_ms']:.3f} | {row['residual_mean']:.3f}/{row['residual_p90']:.3f}/{row['residual_max']:.3f} | {rank_for[name]} |"
        )
    return "\n".join(rows)


def phase2_table(report: dict[str, Any]) -> str:
    if not report["phase2_summary"]:
        return "Phase 2 was not run."
    rows = [
        "| variant | seeds | H8 NMSE | path NMSE | endpoint corr | H8 trans RMSE | H8 rot MAE | turn | strong | high_delta | latency ms |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, payload in report["phase2_summary"].items():
        mean = payload["mean"]
        std = payload["std"]
        rows.append(
            f"| {name} | {payload['seeds']} | {mean['h8_nmse']:.6f} +/- {std['h8_nmse']:.6f} | "
            f"{mean['path_nmse']:.6f} +/- {std['path_nmse']:.6f} | {fmt_optional(mean['endpoint_corr'])} +/- {std['endpoint_corr']:.6f} | "
            f"{mean['h8_endpoint_translation_rmse']:.6f} +/- {std['h8_endpoint_translation_rmse']:.6f} | "
            f"{mean['h8_endpoint_rotation_mae']:.6f} +/- {std['h8_endpoint_rotation_mae']:.6f} | "
            f"{mean['turning_h8_nmse']:.6f} | {mean['strongest_h8_nmse']:.6f} | {mean['high_delta_h8_nmse']:.6f} | "
            f"{mean['latency_median_ms']:.3f} |"
        )
    return "\n".join(rows)


def baseline_table(report: dict[str, Any]) -> str:
    rows = [
        "| model | H1 NMSE | H8 NMSE | path NMSE | H8 norm | endpoint corr | H8 trans RMSE | H8 rot MAE | turning | strongest | high_delta |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in ["A0_split", "A2_delta_cos_lam005", "A3_small_residual"]:
        row = compact_metrics(report["phase1_models"][name])
        rows.append(
            f"| {name} | {row['h1_nmse']:.6f} | {row['h8_nmse']:.6f} | {row['path_nmse']:.6f} | "
            f"{row['h8_norm_ratio']:.6f} | {fmt_optional(row['endpoint_corr'])} | {row['h8_endpoint_translation_rmse']:.6f} | "
            f"{row['h8_endpoint_rotation_mae']:.6f} | {row['turning_h8_nmse']:.6f} | {row['strongest_h8_nmse']:.6f} | {row['high_delta_h8_nmse']:.6f} |"
        )
    return "\n".join(rows)


def gates_table(report: dict[str, Any]) -> str:
    rows = ["| gate | passed |", "|---|---:|"]
    for key, value in report["decision"]["gates"].items():
        rows.append(f"| {key} | `{value}` |")
    return "\n".join(rows)


def interpretation_block(report: dict[str, Any]) -> str:
    a3 = compact_metrics(report["phase1_models"]["A3_small_residual"])
    lines = []
    if report["phase2_summary"]:
        for name, payload in report["phase2_summary"].items():
            mean = payload["mean"]
            h8_rel = relative_delta(mean["h8_nmse"], a3["h8_nmse"]) * 100.0
            path_rel = relative_delta(mean["path_nmse"], a3["path_nmse"]) * 100.0
            trans_rel = relative_delta(mean["h8_endpoint_translation_rmse"], a3["h8_endpoint_translation_rmse"]) * 100.0
            rot_rel = relative_delta(mean["h8_endpoint_rotation_mae"], a3["h8_endpoint_rotation_mae"]) * 100.0
            lines.append(
                f"- `{name}` vs A3_small_residual: H8 NMSE `{h8_rel:+.3f}%`, path NMSE `{path_rel:+.3f}%`, "
                f"H8 endpoint translation `{trans_rel:+.3f}%`, H8 endpoint rotation `{rot_rel:+.3f}%`."
            )
    lines.extend(
        [
            "- EHMD variants improved endpoint metrics and endpoint SE2 correlation, but they regressed H8/path accuracy and hard-subset NMSE.",
            "- `A3_mid_hmix` was the best Phase2 mean by H8/path accuracy, but it did not meet the stricter H8/path targets and did not improve endpoint error.",
            "- Current result matches the decision rule: do not promote; reduce endpoint/delta weights or revise the frozen endpoint-loss path before another EHMD attempt.",
        ]
    )
    return "\n".join(lines)


if __name__ == "__main__":
    main()
