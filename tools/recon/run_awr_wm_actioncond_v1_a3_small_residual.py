#!/usr/bin/env python3
"""Train and evaluate ActionCond-v1 A3_small deeper residual transition."""

from __future__ import annotations

import argparse
import copy
from pathlib import Path
import platform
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
    ACTIONCOND_V1_FEATURE_NAMES,
    ActionAffineWarpResidualActionCondV1A3Small,
    ActionNormalizer,
    build_actioncond_v1_features,
    count_parameters,
)
from recon_latents.io import write_json  # noqa: E402
from benchmark_actioncond_v1_latency import (  # noqa: E402
    benchmark_a0 as benchmark_actioncond_record,
    build_actioncond_v1_features_reference,
    load_inputs as load_latency_inputs,
)
from run_awr_wm_actioncond_v1_a0_split import (  # noqa: E402
    COUNTERFACTUAL_MODES,
    E1_CHECKPOINT,
    GEOMETRY_KEYS,
    PARAM_NAMES,
    SUBSETS,
    ModelRecord,
    RunningTotals,
    benchmark_h8_latency,
    build_eval_context,
    choose_device,
    collect_warp_parameter_stats,
    evaluate_quick,
    evaluate_record,
    fit_actioncond_feature_normalizer,
    load_a0_record,
    load_e1_record,
    prepare_a0_batch,
    prepare_record_actions,
    relative_delta,
    rollout_losses,
    set_seed,
    stats,
)
from latent_window_utils import CachedLatentWindowDataset  # noqa: E402


A0_CHECKPOINT = Path("checkpoints/recon_awr_wm_actioncond_v1/a0_split/best.pt")
A1B_CHECKPOINT = Path("checkpoints/recon_awr_wm_actioncond_v1/a1b_mixed_path/best.pt")
A2_BEST_CHECKPOINT = Path("checkpoints/recon_awr_wm_actioncond_v1/a2_delta_cos_lam005/best.pt")
MODEL_VARIANT = "action_affine_warp_residual_actioncond_v1_a3_small"
GEOMETRY_SUBSETS = [
    "top_20_reverse_endpoint_se2_gap",
    "top_20_reverse_path_se2_gap",
    "top_20_reverse_endpoint_translation_gap",
    "top_20_reverse_path_translation_gap",
]
CONTENT_MODES = [
    "zero_actions",
    "shuffled_actions_within_batch",
    "repeat_first_action",
    "gaussian_noisy_actions_0_5x",
    "gaussian_noisy_actions_1_0x",
]
COMPARISON_MODEL_ORDER = ["E1_mixed_h4_h8", "A0_split", "A2_delta_cos_lam005", "A1b_mixed_path", "A3_small_residual"]


def main() -> None:
    args = parse_args()
    if args.horizon != 8:
        raise ValueError(f"A3_small is H8-only; got --horizon {args.horizon}")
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
    trained = train_a3_small(train_loader, val_loader, feature_normalizer, e1_cpu.hidden_dim, feature_report, args, train_device)

    e1_record = load_e1_record(args.e1_checkpoint, eval_device)
    a0_record = load_a0_record(args.a0_checkpoint, eval_device)
    a3_record = load_a3_record(Path(trained["checkpoint_path"]), eval_device)
    records = {
        "E1_mixed_h4_h8": e1_record,
        "A0_split": a0_record,
        "A3_small_residual": a3_record,
    }
    optional_comparisons: dict[str, str] = {}
    if args.a2_checkpoint.exists():
        records["A2_delta_cos_lam005"] = load_a0_record(args.a2_checkpoint, eval_device)
    else:
        optional_comparisons["A2_delta_cos_lam005"] = f"missing checkpoint: {args.a2_checkpoint}"
    if args.a1b_checkpoint.exists():
        records["A1b_mixed_path"] = load_a0_record(args.a1b_checkpoint, eval_device)
    else:
        optional_comparisons["A1b_mixed_path"] = f"missing checkpoint: {args.a1b_checkpoint}"
    model_order = [name for name in COMPARISON_MODEL_ORDER if name in records]
    context = build_eval_context(test_ds, args)
    evals = {
        name: evaluate_record(record, test_loader, context, e1_record.normalizer.std, args, eval_device)
        for name, record in records.items()
    }
    for name, record in records.items():
        evals[name]["warp_parameter_stats"] = collect_warp_parameter_stats(record, test_loader, args, eval_device)
        evals[name]["latency_h8"] = benchmark_h8_latency(record, test_ds, e1_record.normalizer.std, args, eval_device)
    evals["A3_small_residual"]["residual_stats"] = collect_residual_stats(a3_record, test_loader, args, eval_device)
    robust_latency = benchmark_a0_a3_latency(a0_record, a3_record, test_ds, args, eval_device)
    feature_check = feature_builder_correctness(a3_record, test_ds, args, eval_device)
    decision = make_a3_decision(evals, robust_latency)

    report = {
        "scope": "H8 action-conditioned latent world model A3_small deeper residual transition",
        "server": server_summary(eval_device),
        "latent_root": str(args.latent_root),
        "train_device": train_device,
        "eval_device": eval_device,
        "history_len": args.history_len,
        "horizon": args.horizon,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "seed": args.seed,
        "e1_checkpoint": str(args.e1_checkpoint),
        "a0_checkpoint": str(args.a0_checkpoint),
        "a2_checkpoint": str(args.a2_checkpoint),
        "a1b_checkpoint": str(args.a1b_checkpoint),
        "a3_checkpoint": trained["checkpoint_path"],
        "feature_builder": {
            "feature_names": list(ACTIONCOND_V1_FEATURE_NAMES),
            "action_feature_dim": len(ACTIONCOND_V1_FEATURE_NAMES),
            "warp_action_dim": 3,
            "film_action_dim": len(ACTIONCOND_V1_FEATURE_NAMES),
            "note": "A3 reuses A0 ActionCond-v1 split features and changes only the residual branch capacity.",
        },
        "feature_builder_correctness": feature_check,
        "feature_normalizer": feature_report,
        "architecture": {
            "variant": MODEL_VARIANT,
            "residual_depth": args.residual_depth,
            "hidden_dim": e1_cpu.hidden_dim,
            "block": "1x1 projection + 2 depthwise-separable FiLM residual blocks + 1x1 output projection",
            "warp_branch": "unchanged A0 3D local-action affine warp",
            "loss": "A0 objective only; no delta, norm, endpoint reverse, ranking, or raw delta NMSE loss",
        },
        "training": trained,
        "models": evals,
        "model_order": model_order,
        "optional_comparisons": optional_comparisons,
        "robust_latency_h8": robust_latency,
        "decision": decision,
    }
    write_json(args.report_path, report)
    args.markdown_path.write_text(render_markdown(report), encoding="utf-8")
    print("A3 small residual:", decision["decision"])
    print(f"  H8 relative delta vs A0: {decision['h8_true_nmse_relative_delta_vs_a0'] * 100.0:+.3f}%")
    print(f"  path relative delta vs A0: {decision['path_nmse_relative_delta_vs_a0'] * 100.0:+.3f}%")
    print(f"  wrote JSON: {args.report_path}")
    print(f"  wrote Markdown: {args.markdown_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--latent-root", type=Path, default=Path("data/processed/recon_dinov2_vits14_224"))
    parser.add_argument("--e1-checkpoint", type=Path, default=E1_CHECKPOINT)
    parser.add_argument("--a0-checkpoint", type=Path, default=A0_CHECKPOINT)
    parser.add_argument("--a2-checkpoint", type=Path, default=A2_BEST_CHECKPOINT)
    parser.add_argument("--a1b-checkpoint", type=Path, default=A1B_CHECKPOINT)
    parser.add_argument("--history-len", type=int, default=1)
    parser.add_argument("--horizon", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--train-device", choices=["auto", "cpu", "mps", "cuda"], default="cuda")
    parser.add_argument("--eval-device", choices=["auto", "cpu", "mps", "cuda"], default="cuda")
    parser.add_argument("--lambda-h4", type=float, default=0.5)
    parser.add_argument("--lambda-h8", type=float, default=0.25)
    parser.add_argument("--residual-depth", type=int, default=2)
    parser.add_argument("--latency-warmup-iters", type=int, default=5)
    parser.add_argument("--latency-timed-iters", type=int, default=30)
    parser.add_argument("--robust-latency-warmup-iters", type=int, default=10)
    parser.add_argument("--robust-latency-timed-iters", type=int, default=30)
    parser.add_argument("--robust-latency-repeats", type=int, default=5)
    parser.add_argument("--feature-check-tolerance", type=float, default=1e-5)
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints/recon_awr_wm_actioncond_v1/a3_small_residual"))
    parser.add_argument(
        "--report-path",
        type=Path,
        default=Path("reports/recon_dinov2/awr_wm_actioncond_v1_a3_small_residual_report.json"),
    )
    parser.add_argument(
        "--markdown-path",
        type=Path,
        default=Path("reports/recon_dinov2/awr_wm_actioncond_v1_a3_small_residual_report.md"),
    )
    return parser.parse_args()


def train_a3_small(
    train_loader: DataLoader,
    val_loader: DataLoader,
    normalizer: ActionNormalizer,
    hidden_dim: int,
    feature_report: dict[str, Any],
    args: argparse.Namespace,
    device: str,
) -> dict[str, Any]:
    set_seed(args.seed)
    model = ActionAffineWarpResidualActionCondV1A3Small(hidden_dim=hidden_dim, residual_depth=args.residual_depth).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    best_state = None
    best_val_score = float("inf")
    history = []
    start = time.perf_counter()
    print(f"training A3_small_residual on {device}")
    for epoch in range(1, args.epochs + 1):
        train_metrics = train_epoch_a3(model, train_loader, normalizer, args, device, optimizer)
        val_metrics = evaluate_quick(model, val_loader, normalizer, device)
        val_score = val_metrics["h4_cumulative_nmse"] + val_metrics["h8_cumulative_nmse"]
        row = {
            "epoch": epoch,
            "train": train_metrics,
            "val": val_metrics,
            "val_score_h4_plus_h8_path_nmse": val_score,
            "elapsed_sec": time.perf_counter() - start,
        }
        history.append(row)
        print(
            f"A3_small_residual epoch {epoch:03d} "
            f"loss={train_metrics['loss']:.6f} "
            f"valH4={val_metrics['h4_cumulative_nmse']:.6f}/{val_metrics['h4_final_nmse']:.6f} "
            f"valH8={val_metrics['h8_cumulative_nmse']:.6f}/{val_metrics['h8_final_nmse']:.6f}"
        )
        if val_score < best_val_score:
            best_val_score = val_score
            best_state = copy.deepcopy(model.state_dict())
    if best_state is None:
        raise RuntimeError("no best A3_small state captured")
    checkpoint = {
        "model_state": best_state,
        "model_config": {
            "variant": MODEL_VARIANT,
            "model": MODEL_VARIANT,
            "objective_variant": "actioncond_v1_a3_small_residual",
            "hidden_dim": hidden_dim,
            "residual_depth": args.residual_depth,
            "warp_action_dim": 3,
            "film_action_dim": len(ACTIONCOND_V1_FEATURE_NAMES),
            "action_feature_dim": len(ACTIONCOND_V1_FEATURE_NAMES),
            "action_feature_names": list(ACTIONCOND_V1_FEATURE_NAMES),
        },
        "action_feature_normalizer": normalizer.state_dict(),
        "action_feature_normalizer_report": feature_report,
        "variant": MODEL_VARIANT,
        "objective_variant": "actioncond_v1_a3_small_residual",
        "run_name": "a3_small_residual",
        "history": history,
        "best_val_score_h4_plus_h8_path_nmse": best_val_score,
        "train_objective": "A0 objective only: L_H1 + 0.5 * mean(H1...H4) + 0.25 * mean(H1...H8)",
        "lambda_h4": float(args.lambda_h4),
        "lambda_h8": float(args.lambda_h8),
    }
    path = args.checkpoint_dir / "best.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, path)
    return {
        "checkpoint_path": str(path),
        "parameter_count": count_parameters(model),
        "training_time_sec": time.perf_counter() - start,
        "best_val_score_h4_plus_h8_path_nmse": best_val_score,
        "history": history,
    }


def train_epoch_a3(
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
        sample_loss = (
            losses["step_loss"][:, 0]
            + args.lambda_h4 * losses["step_loss"][:, :4].mean(dim=1)
            + args.lambda_h8 * losses["step_loss"].mean(dim=1)
        )
        loss = sample_loss.mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        totals.update(
            {
                "loss": loss.detach(),
                "one_step_nmse": losses["step_nmse"][:, 0].mean().detach(),
                "h4_nmse": losses["step_nmse"][:, :4].mean().detach(),
                "path_nmse": losses["step_nmse"].mean().detach(),
                "path_cosine": losses["step_cosine"].mean().detach(),
            },
            len(z_t),
        )
    return totals.compute()


@torch.no_grad()
def feature_builder_correctness(record: ModelRecord, dataset: CachedLatentWindowDataset, args: argparse.Namespace, device: str) -> dict[str, Any]:
    sample_count = min(args.eval_batch_size, len(dataset))
    samples = [dataset[index] for index in range(sample_count)]
    z = torch.stack([sample["z_t"] for sample in samples], dim=0).to(device=device, dtype=torch.float32)
    raw = torch.stack([sample["actions"] for sample in samples], dim=0).to(device=device, dtype=torch.float32)
    features_vec = build_actioncond_v1_features(raw, horizon=args.horizon)
    features_ref = build_actioncond_v1_features_reference(raw)
    feature_diff = torch.max(torch.abs(features_vec - features_ref)).detach().cpu().item()
    pred_vec = record.model.rollout(z, record.normalizer.transform(features_vec))
    pred_ref = record.model.rollout(z, record.normalizer.transform(features_ref))
    prediction_diff = torch.max(torch.abs(pred_vec - pred_ref)).detach().cpu().item()
    return {
        "feature_shape": list(features_vec.shape),
        "all_features_finite": bool(torch.isfinite(features_vec).all()),
        "feature_max_abs_diff_vs_loop_reference": float(feature_diff),
        "prediction_max_abs_diff_vs_loop_reference": float(prediction_diff),
        "features_match_reference": bool(feature_diff <= args.feature_check_tolerance),
        "predictions_match_reference": bool(prediction_diff <= args.feature_check_tolerance),
        "tolerance": float(args.feature_check_tolerance),
    }


def load_a3_record(path: Path, device: str) -> ModelRecord:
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
        name="A3_small_residual",
        model=model,
        kind="a0",
        normalizer=normalizer,
        checkpoint_path=str(path),
        parameter_count=count_parameters(model),
        hidden_dim=int(cfg["hidden_dim"]),
        metadata={"model_config": cfg, "normalizer_report": checkpoint["action_feature_normalizer_report"]},
    )


@torch.no_grad()
def collect_residual_stats(record: ModelRecord, loader: DataLoader, args: argparse.Namespace, device: str) -> dict[str, Any]:
    correction_norms = []
    scaled_norms = []
    warp_norms = []
    ratios = []
    finite = True
    for batch in loader:
        current = batch["z_t"].to(device=device, dtype=torch.float32)
        raw_actions = batch["actions"].to(device=device, dtype=torch.float32)
        actions = prepare_record_actions(record, raw_actions)
        for step in range(args.horizon):
            details = record.model.forward_with_diagnostics(current, actions[:, step])
            correction = details["correction"]
            z_warp = details["z_warp"]
            scaled = record.model.alpha * correction
            c_norm = torch.linalg.vector_norm(correction.flatten(1), dim=1)
            s_norm = torch.linalg.vector_norm(scaled.flatten(1), dim=1)
            w_norm = torch.linalg.vector_norm(z_warp.flatten(1), dim=1).clamp_min(1e-8)
            correction_norms.append(c_norm.detach().cpu().numpy())
            scaled_norms.append(s_norm.detach().cpu().numpy())
            warp_norms.append(w_norm.detach().cpu().numpy())
            ratios.append((s_norm / w_norm).detach().cpu().numpy())
            finite = finite and bool(torch.isfinite(correction).all()) and bool(torch.isfinite(scaled).all())
            current = details["pred"]
    return {
        "finite": bool(finite),
        "alpha": float(record.model.alpha.detach().cpu()),
        "block_scales": [float(block.block_scale.detach().cpu()) for block in record.model.blocks],
        "correction_norm": stats(np.concatenate(correction_norms, axis=0)),
        "scaled_correction_norm": stats(np.concatenate(scaled_norms, axis=0)),
        "warp_norm": stats(np.concatenate(warp_norms, axis=0)),
        "scaled_correction_to_warp_norm_ratio": stats(np.concatenate(ratios, axis=0)),
    }


def benchmark_a0_a3_latency(
    a0_record: ModelRecord,
    a3_record: ModelRecord,
    dataset: CachedLatentWindowDataset,
    args: argparse.Namespace,
    device: str,
) -> dict[str, Any]:
    latency_args = argparse.Namespace(
        horizon=args.horizon,
        warmup_iters=args.robust_latency_warmup_iters,
        timed_iters=args.robust_latency_timed_iters,
        repeats=args.robust_latency_repeats,
    )
    z, raw_actions = load_latency_inputs(dataset, args.eval_batch_size, device)
    parts = {
        "A0_split": benchmark_actioncond_record(a0_record, z, raw_actions, device, latency_args),
        "A3_small_residual": benchmark_actioncond_record(a3_record, z, raw_actions, device, latency_args),
    }
    overhead = relative_delta(parts["A3_small_residual"]["end_to_end"]["median_ms"], parts["A0_split"]["end_to_end"]["median_ms"])
    return {
        "device": device,
        "batch_size": int(z.shape[0]),
        "warmup_iters": args.robust_latency_warmup_iters,
        "timed_iters": args.robust_latency_timed_iters,
        "repeats": args.robust_latency_repeats,
        "models": parts,
        "a3_end_to_end_median_overhead_relative_vs_a0": overhead,
        "a3_model_rollout_median_overhead_relative_vs_a0": relative_delta(
            parts["A3_small_residual"]["model_rollout"]["median_ms"],
            parts["A0_split"]["model_rollout"]["median_ms"],
        ),
        "latency_overhead_le_25pct_vs_a0": bool(overhead <= 0.25),
    }


def make_a3_decision(evals: dict[str, Any], robust_latency: dict[str, Any]) -> dict[str, Any]:
    a0 = evals["A0_split"]
    a3 = evals["A3_small_residual"]
    a0_true = a0["modes"]["true_actions"]["all"]
    a3_true = a3["modes"]["true_actions"]["all"]
    h8_rel = relative_delta(a3_true["h8_final_nmse"]["mean"], a0_true["h8_final_nmse"]["mean"])
    path_rel = relative_delta(a3_true["path_nmse"]["mean"], a0_true["path_nmse"]["mean"])
    h1_rel = relative_delta(a3_true["stepwise_nmse"]["mean"][0], a0_true["stepwise_nmse"]["mean"][0])
    norm_rel = relative_delta(a3_true["stepwise_norm_ratio"]["mean"][-1], a0_true["stepwise_norm_ratio"]["mean"][-1])
    hard_subset_rel = {
        subset: relative_delta(
            a3["modes"]["true_actions"][subset]["h8_final_nmse"]["mean"],
            a0["modes"]["true_actions"][subset]["h8_final_nmse"]["mean"],
        )
        for subset in ["turning", "strongest", "high_delta"]
    }
    reverse = a3["action_gaps"]["reversed_action_sequence"]
    high_geometry_gap = min(reverse[subset]["h8_final_nmse"]["mean"] for subset in GEOMETRY_SUBSETS)
    endpoint_corr = a3["geometry_correlations"]["endpoint_se2_gap"]["h8_latent_reverse_gap"]
    a0_corr = a0["geometry_correlations"]["endpoint_se2_gap"]["h8_latent_reverse_gap"]
    content_gaps = {mode: a3["action_gaps"][mode]["all"]["h8_final_nmse"]["mean"] for mode in CONTENT_MODES}
    latency_overhead = robust_latency["a3_end_to_end_median_overhead_relative_vs_a0"]
    sat = a3["warp_parameter_stats"]["any_saturation_fraction"]
    accuracy_pass = h8_rel <= -0.02 or (path_rel <= -0.01 and h8_rel <= 0.003)
    hard_subsets_stable = all(value <= 0.003 for value in hard_subset_rel.values())
    gates = {
        "accuracy_gate_h8_ge_2pct_or_path_ge_1pct": bool(accuracy_pass),
        "h8_true_nmse_not_worse_0_3pct_vs_a0": bool(h8_rel <= 0.003),
        "path_nmse_not_worse_vs_a0": bool(path_rel <= 0.0),
        "h1_nmse_regression_le_1pct_vs_a0": bool(h1_rel <= 0.01),
        "h8_norm_ratio_drop_le_1pct_vs_a0": bool(norm_rel >= -0.01),
        "hard_subsets_not_worse_0_3pct_vs_a0": bool(hard_subsets_stable),
        "endpoint_corr_positive": bool(endpoint_corr is not None and endpoint_corr > 0.0),
        "endpoint_corr_ge_a0": bool(endpoint_corr is not None and a0_corr is not None and endpoint_corr >= a0_corr),
        "high_geometry_endpoint_reverse_gap_positive": bool(high_geometry_gap > 0.0),
        "content_gaps_positive": bool(all(value > 0.0 for value in content_gaps.values())),
        "latency_overhead_le_25pct_vs_a0": bool(latency_overhead <= 0.25),
        "finite_predictions": bool(a3["finite_prediction_check"]),
        "warp_params_no_saturation": bool(a3["warp_parameter_stats"]["finite"] and sat == 0.0),
        "residual_stats_finite": bool(a3["residual_stats"]["finite"]),
    }
    strict_keys = [
        "accuracy_gate_h8_ge_2pct_or_path_ge_1pct",
        "h1_nmse_regression_le_1pct_vs_a0",
        "h8_norm_ratio_drop_le_1pct_vs_a0",
        "hard_subsets_not_worse_0_3pct_vs_a0",
        "endpoint_corr_positive",
        "high_geometry_endpoint_reverse_gap_positive",
        "content_gaps_positive",
        "latency_overhead_le_25pct_vs_a0",
        "finite_predictions",
        "warp_params_no_saturation",
        "residual_stats_finite",
    ]
    critical_keys = [
        "h8_true_nmse_not_worse_0_3pct_vs_a0",
        "path_nmse_not_worse_vs_a0",
        "h1_nmse_regression_le_1pct_vs_a0",
        "h8_norm_ratio_drop_le_1pct_vs_a0",
        "hard_subsets_not_worse_0_3pct_vs_a0",
        "endpoint_corr_positive",
        "high_geometry_endpoint_reverse_gap_positive",
        "content_gaps_positive",
        "finite_predictions",
        "warp_params_no_saturation",
        "residual_stats_finite",
    ]
    if all(gates[key] for key in strict_keys):
        decision = "PASS"
        recommendation = "Promote A3_small as the high-accuracy server baseline."
        reason = "A3_small clears the A0-relative accuracy, stability, action, geometry, and latency gates."
    elif all(gates[key] for key in critical_keys) and (h8_rel < 0.0 or path_rel < 0.0 or (endpoint_corr or 0.0) > (a0_corr or 0.0)):
        decision = "CONDITIONAL_PASS"
        recommendation = "Consider A3_mid or A3_small plus the best A2 delta loss."
        reason = "A3_small clears the primary accuracy, stability, action, and geometry gates, but exceeds the <=25% H8 latency target."
    else:
        decision = "FAIL"
        recommendation = "Move to A4 patch-token transformer transition."
        reason = "A3_small violates at least one critical A0-relative gate."
    return {
        "decision": decision,
        "reason": reason,
        "recommendation": recommendation,
        "gates": gates,
        "h8_true_nmse_relative_delta_vs_a0": h8_rel,
        "path_nmse_relative_delta_vs_a0": path_rel,
        "h1_nmse_relative_delta_vs_a0": h1_rel,
        "h8_norm_ratio_relative_delta_vs_a0": norm_rel,
        "hard_subset_h8_relative_delta_vs_a0": hard_subset_rel,
        "endpoint_se2_to_h8_reverse_corr": endpoint_corr,
        "a0_endpoint_se2_to_h8_reverse_corr": a0_corr,
        "high_geometry_endpoint_reverse_gap_min": high_geometry_gap,
        "content_gaps": content_gaps,
        "latency_overhead_relative_vs_a0": latency_overhead,
        "warp_saturation_fraction": sat,
    }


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


def fmt_optional(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.6f}"


def render_markdown(report: dict[str, Any]) -> str:
    decision = report["decision"]
    lines = [
        "# AWR-WM ActionCond-v1 A3 Small Residual Report",
        "",
        "Scope: H8 action-conditioned latent world model only. No planner, ranking, CEM, MPC, goal scoring, DINOv2 re-encoding, H12 acceptance gate, A1/A1b tuning, A2 lambda tuning, delta loss, norm loss, endpoint reverse loss, raw delta NMSE loss, transformer, GRU, ConvGRU, sequence attention, diffusion, or patch-token model was used.",
        "",
        f"Decision: **{decision['decision']}**",
        f"Reason: {decision['reason']}",
        f"Recommendation: {decision['recommendation']}",
        "",
        "## Context",
        "",
        "`A0_split` is the accepted lightweight H8 ActionCond-v1 baseline because it fixed the main action-conditioning weakness with 9D ActionCond features while preserving the original 3D local action for the affine warp branch.",
        "",
        optional_comparison_block(report),
        "",
        "## A3 Architecture",
        "",
        "- Warp branch: unchanged A0 3D local-action affine warp.",
        "- Residual branch: 1x1 projection, two depthwise-separable FiLM residual blocks, 1x1 output projection.",
        "- FiLM/residual branch input: normalized full 9D ActionCond-v1 feature.",
        "- Training loss: A0 objective only.",
        f"- Parameter count: `{report['models']['A3_small_residual']['parameter_count']}`.",
        "",
        "## True-Action Comparison",
        "",
        stepwise_table(report),
        "",
        "## H8 Subsets",
        "",
        subset_table(report),
        "",
        "## Action And Geometry Diagnostics",
        "",
        diagnostic_table(report),
        "",
        "## Engineering",
        "",
        engineering_table(report),
        "",
        "## Residual Scale Stats",
        "",
        residual_stats_block(report),
        "",
        "## Gates",
        "",
        gates_table(report),
    ]
    return "\n".join(lines) + "\n"


def stepwise_table(report: dict[str, Any]) -> str:
    lines = ["| model | metric | H1 | H2 | H3 | H4 | H5 | H6 | H7 | H8 | path |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name in report["model_order"]:
        true = report["models"][name]["modes"]["true_actions"]["all"]
        for key, label, path_key in [
            ("stepwise_nmse", "NMSE", "path_nmse"),
            ("stepwise_cosine", "cosine", "path_cosine"),
            ("stepwise_norm_ratio", "norm ratio", None),
            ("delta_stepwise_cosine", "delta cosine", "path_delta_cosine"),
        ]:
            values = true[key]["mean"]
            path_value = true[path_key]["mean"] if path_key else float(np.mean(values))
            lines.append(f"| {name} | {label} | " + " | ".join(f"{v:.6f}" for v in values) + f" | {path_value:.6f} |")
    return "\n".join(lines)


def subset_table(report: dict[str, Any]) -> str:
    lines = ["| model | subset | count | H8 NMSE |", "|---|---|---:|---:|"]
    for name in [model for model in ["A0_split", "A2_delta_cos_lam005", "A3_small_residual"] if model in report["models"]]:
        true = report["models"][name]["modes"]["true_actions"]
        for subset in SUBSETS:
            row = true[subset]
            lines.append(f"| {name} | {subset} | {row['count']} | {row['h8_final_nmse']['mean']:.6f} |")
    return "\n".join(lines)


def diagnostic_table(report: dict[str, Any]) -> str:
    lines = [
        "| model | high-geom endpoint reverse gap | path reverse gap | delta reverse gap | endpoint SE2 -> H8 corr | zero gap | shuffle gap | repeat gap | noise0.5 gap | noise1.0 gap |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in [model for model in ["A0_split", "A2_delta_cos_lam005", "A3_small_residual"] if model in report["models"]]:
        model = report["models"][name]
        reverse = model["action_gaps"]["reversed_action_sequence"]
        high_gap = min(reverse[subset]["h8_final_nmse"]["mean"] for subset in GEOMETRY_SUBSETS)
        gaps = model["action_gaps"]
        lines.append(
            f"| {name} | {high_gap:+.6f} | {reverse['all']['path_nmse']['mean']:+.6f} | "
            f"{reverse['all']['path_delta_cosine']['mean']:+.6f} | "
            f"{fmt_optional(model['geometry_correlations']['endpoint_se2_gap']['h8_latent_reverse_gap'])} | "
            f"{gaps['zero_actions']['all']['h8_final_nmse']['mean']:+.6f} | "
            f"{gaps['shuffled_actions_within_batch']['all']['h8_final_nmse']['mean']:+.6f} | "
            f"{gaps['repeat_first_action']['all']['h8_final_nmse']['mean']:+.6f} | "
            f"{gaps['gaussian_noisy_actions_0_5x']['all']['h8_final_nmse']['mean']:+.6f} | "
            f"{gaps['gaussian_noisy_actions_1_0x']['all']['h8_final_nmse']['mean']:+.6f} |"
        )
    return "\n".join(lines)


def engineering_table(report: dict[str, Any]) -> str:
    lines = ["| model | params | median H8 ms | robust overhead vs A0 | finite | warp saturation |", "|---|---:|---:|---:|---:|---:|"]
    for name in [model for model in ["A0_split", "A2_delta_cos_lam005", "A3_small_residual"] if model in report["models"]]:
        model = report["models"][name]
        lat = model["latency_h8"]
        if name == "A3_small_residual":
            overhead = report["robust_latency_h8"]["a3_end_to_end_median_overhead_relative_vs_a0"]
        else:
            overhead = 0.0
        lines.append(
            f"| {name} | {model['parameter_count']} | {lat['median_ms']:.6f} | "
            f"{overhead * 100.0:+.3f}% | `{model['finite_prediction_check']}` | "
            f"{model['warp_parameter_stats']['any_saturation_fraction']:.6f} |"
        )
    return "\n".join(lines)


def optional_comparison_block(report: dict[str, Any]) -> str:
    skipped = report.get("optional_comparisons", {})
    if not skipped:
        return "Optional historical comparisons were available and included."
    lines = ["Optional historical comparisons skipped because their archived checkpoints are not in the live checkpoint tree:"]
    lines.extend(f"- `{name}`: {reason}" for name, reason in skipped.items())
    return "\n".join(lines)


def residual_stats_block(report: dict[str, Any]) -> str:
    stats_row = report["models"]["A3_small_residual"]["residual_stats"]
    ratio = stats_row["scaled_correction_to_warp_norm_ratio"]
    return "\n".join(
        [
            f"- finite: `{stats_row['finite']}`",
            f"- alpha: `{stats_row['alpha']:.6f}`",
            f"- block scales: `{stats_row['block_scales']}`",
            f"- scaled correction / warp norm mean: `{ratio['mean']:.6f}`",
            f"- scaled correction / warp norm p90: `{ratio['p90']:.6f}`",
            f"- scaled correction / warp norm max: `{ratio['max']:.6f}`",
        ]
    )


def gates_table(report: dict[str, Any]) -> str:
    lines = ["| gate | passed |", "|---|---:|"]
    for key, value in report["decision"]["gates"].items():
        lines.append(f"| {key} | `{value}` |")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
