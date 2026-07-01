#!/usr/bin/env python3
"""Train and evaluate ActionCond-v1 A1b mixed-horizon plus full-path objective."""

from __future__ import annotations

import argparse
import copy
from pathlib import Path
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
    ActionAffineWarpResidualActionCondV1A0Split,
    count_parameters,
)
from recon_latents.io import write_json  # noqa: E402
from benchmark_actioncond_v1_latency import (  # noqa: E402
    benchmark_a0 as benchmark_actioncond_record,
    load_inputs as load_latency_inputs,
)
from run_awr_wm_actioncond_v1_a0_split import (  # noqa: E402
    COUNTERFACTUAL_MODES,
    E1_CHECKPOINT,
    GEOMETRY_KEYS,
    PARAM_NAMES,
    SUBSETS,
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
    relative_delta,
    rollout_losses,
    set_seed,
)
from run_awr_wm_actioncond_v1_a1_path import (  # noqa: E402
    feature_builder_correctness,
    fmt_optional,
)
from run_latent_action_ablations import CachedLatentWindowDataset  # noqa: E402


A0_CHECKPOINT = Path("checkpoints/recon_awr_wm_actioncond_v1/a0_split/best.pt")
A1_CHECKPOINT = Path("checkpoints/recon_awr_wm_actioncond_v1/a1_path/best.pt")
VARIANT_NAME = "actioncond_v1_a1b_mixed_path"
MODEL_VARIANT = "action_affine_warp_residual_actioncond_v1_a0_split"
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
COMPARISON_MODELS = ["E1_mixed_h4_h8", "A0_split", "A1_path", "A1b_mixed_path"]


def main() -> None:
    args = parse_args()
    if args.horizon != 8:
        raise ValueError(f"ActionCond-v1 A1b is H8-only; got --horizon {args.horizon}")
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
    if args.skip_training:
        trained = load_existing_a1b_summary(args.checkpoint_dir / "best.pt")
    else:
        trained = train_a1b_mixed_path(train_loader, val_loader, feature_normalizer, e1_cpu.hidden_dim, feature_report, args, train_device)

    e1_record = load_e1_record(args.e1_checkpoint, eval_device)
    a0_record = load_a0_record(args.a0_checkpoint, eval_device)
    a1_record = load_a0_record(args.a1_checkpoint, eval_device)
    a1b_record = load_a0_record(Path(trained["checkpoint_path"]), eval_device)
    context = build_eval_context(test_ds, args)
    records = {
        "E1_mixed_h4_h8": e1_record,
        "A0_split": a0_record,
        "A1_path": a1_record,
        "A1b_mixed_path": a1b_record,
    }
    evals = {
        name: evaluate_record(record, test_loader, context, e1_record.normalizer.std, args, eval_device)
        for name, record in records.items()
    }
    for name, record in records.items():
        evals[name]["warp_parameter_stats"] = collect_warp_parameter_stats(record, test_loader, args, eval_device)
        evals[name]["latency_h8"] = benchmark_h8_latency(record, test_ds, e1_record.normalizer.std, args, eval_device)
    robust_latency = benchmark_a0_a1b_latency(a0_record, a1b_record, test_ds, args, eval_device)

    report = {
        "latent_root": str(args.latent_root),
        "scope": "H8 action-conditioned latent world model only",
        "objective_variant": VARIANT_NAME,
        "train_device": train_device,
        "eval_device": eval_device,
        "history_len": args.history_len,
        "horizon": args.horizon,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "seed": args.seed,
        "e1_checkpoint": str(args.e1_checkpoint),
        "a0_checkpoint": str(args.a0_checkpoint),
        "a1_checkpoint": str(args.a1_checkpoint),
        "a1b_checkpoint": trained["checkpoint_path"],
        "a1_not_promoted_reason": (
            "A1_path was not promoted because path NMSE improved only 0.204% vs A0, below the 0.5% PASS gate, "
            "and H1/H2/H3 plus the strongest subset regressed slightly."
        ),
        "feature_builder": {
            "feature_names": list(ACTIONCOND_V1_FEATURE_NAMES),
            "action_feature_dim": len(ACTIONCOND_V1_FEATURE_NAMES),
            "warp_action_dim": 3,
            "film_action_dim": len(ACTIONCOND_V1_FEATURE_NAMES),
            "note": "SE(2) cumulative pose is computed from raw unnormalized actions before 9D feature normalization.",
        },
        "feature_builder_correctness": feature_builder_correctness(a1b_record, test_ds, args, eval_device),
        "feature_normalizer": feature_report,
        "training": trained["summary"],
        "eval_context": context["summary"],
        "models": evals,
        "robust_latency_h8": robust_latency,
        "decision": make_a1b_decision(evals, robust_latency),
    }
    write_json(args.report_path, report)
    args.markdown_path.write_text(render_markdown(report), encoding="utf-8")
    print_summary(report, args.report_path, args.markdown_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--latent-root", type=Path, default=Path("data/processed/recon_dinov2_vits14_224"))
    parser.add_argument("--e1-checkpoint", type=Path, default=E1_CHECKPOINT)
    parser.add_argument("--a0-checkpoint", type=Path, default=A0_CHECKPOINT)
    parser.add_argument("--a1-checkpoint", type=Path, default=A1_CHECKPOINT)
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
    parser.add_argument("--lambda-full-path", type=float, default=0.25)
    parser.add_argument("--latency-warmup-iters", type=int, default=5)
    parser.add_argument("--latency-timed-iters", type=int, default=30)
    parser.add_argument("--robust-latency-warmup-iters", type=int, default=10)
    parser.add_argument("--robust-latency-timed-iters", type=int, default=50)
    parser.add_argument("--robust-latency-repeats", type=int, default=7)
    parser.add_argument("--feature-check-tolerance", type=float, default=1e-5)
    parser.add_argument("--skip-training", action="store_true")
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints/recon_awr_wm_actioncond_v1/a1b_mixed_path"))
    parser.add_argument(
        "--report-path",
        type=Path,
        default=Path("reports/recon_dinov2/awr_wm_actioncond_v1_a1b_mixed_path_report.json"),
    )
    parser.add_argument(
        "--markdown-path",
        type=Path,
        default=Path("reports/recon_dinov2/awr_wm_actioncond_v1_a1b_mixed_path_report.md"),
    )
    return parser.parse_args()


def load_existing_a1b_summary(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"missing A1b checkpoint for --skip-training: {path}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    cfg = checkpoint["model_config"]
    model = ActionAffineWarpResidualActionCondV1A0Split(
        hidden_dim=int(cfg["hidden_dim"]),
        warp_action_dim=int(cfg["warp_action_dim"]),
        film_action_dim=int(cfg["film_action_dim"]),
    )
    return {
        "checkpoint_path": str(path),
        "summary": {
            "checkpoint_path": str(path),
            "parameter_count": count_parameters(model),
            "training_time_sec": None,
            "lambda_h4": float(checkpoint.get("lambda_h4", 0.5)),
            "lambda_h8": float(checkpoint.get("lambda_h8", 0.25)),
            "lambda_full_path": float(checkpoint.get("lambda_full_path", 0.25)),
            "best_val_score_h4_plus_h8_path_nmse": checkpoint.get("best_val_score_h4_plus_h8_path_nmse"),
            "history": checkpoint.get("history", []),
            "loaded_existing_checkpoint": True,
        },
    }


def train_a1b_mixed_path(
    train_loader: DataLoader,
    val_loader: DataLoader,
    normalizer: Any,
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
    print(f"training A1b_mixed_path on {device}")
    for epoch in range(1, args.epochs + 1):
        train_metrics = train_epoch_a1b(model, train_loader, normalizer, args, device, optimizer)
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
            f"A1b_mixed_path epoch {epoch:03d} "
            f"loss={train_metrics['loss']:.6f} "
            f"valH4={val_metrics['h4_cumulative_nmse']:.6f}/{val_metrics['h4_final_nmse']:.6f} "
            f"valH8={val_metrics['h8_cumulative_nmse']:.6f}/{val_metrics['h8_final_nmse']:.6f}"
        )
        if val_score < best_val_score:
            best_val_score = val_score
            best_state = copy.deepcopy(model.state_dict())
    if best_state is None:
        raise RuntimeError("no best A1b state captured")
    checkpoint = {
        "model_state": best_state,
        "model_config": {
            "variant": MODEL_VARIANT,
            "model": MODEL_VARIANT,
            "objective_variant": VARIANT_NAME,
            "hidden_dim": hidden_dim,
            "warp_action_dim": 3,
            "film_action_dim": len(ACTIONCOND_V1_FEATURE_NAMES),
            "action_feature_dim": len(ACTIONCOND_V1_FEATURE_NAMES),
            "action_feature_names": list(ACTIONCOND_V1_FEATURE_NAMES),
        },
        "action_feature_normalizer": normalizer.state_dict(),
        "action_feature_normalizer_report": feature_report,
        "variant": MODEL_VARIANT,
        "objective_variant": VARIANT_NAME,
        "run_name": "a1b_mixed_path",
        "history": history,
        "best_val_score_h4_plus_h8_path_nmse": best_val_score,
        "train_objective": (
            "L_H1 + 0.5 * mean(L_H1 ... L_H4) + 0.25 * mean(L_H1 ... L_H8) "
            "+ 0.25 * mean(L_H1 ... L_H8), each step loss = NMSE + cosine_distance"
        ),
        "lambda_h4": float(args.lambda_h4),
        "lambda_h8": float(args.lambda_h8),
        "lambda_full_path": float(args.lambda_full_path),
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
            "lambda_h4": float(args.lambda_h4),
            "lambda_h8": float(args.lambda_h8),
            "lambda_full_path": float(args.lambda_full_path),
            "best_val_score_h4_plus_h8_path_nmse": best_val_score,
            "history": history,
        },
    }


def train_epoch_a1b(
    model: torch.nn.Module,
    loader: DataLoader,
    normalizer: Any,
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
        path_h8 = losses["step_loss"].mean(dim=1)
        sample_loss = (
            losses["step_loss"][:, 0]
            + args.lambda_h4 * losses["step_loss"][:, :4].mean(dim=1)
            + args.lambda_h8 * path_h8
            + args.lambda_full_path * path_h8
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


def benchmark_a0_a1b_latency(
    a0_record: Any,
    a1b_record: Any,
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
    a0_parts = benchmark_actioncond_record(a0_record, z, raw_actions, device, latency_args)
    a1b_parts = benchmark_actioncond_record(a1b_record, z, raw_actions, device, latency_args)
    overhead = relative_delta(a1b_parts["end_to_end"]["median_ms"], a0_parts["end_to_end"]["median_ms"])
    rollout_overhead = relative_delta(a1b_parts["model_rollout"]["median_ms"], a0_parts["model_rollout"]["median_ms"])
    return {
        "device": device,
        "batch_size": int(z.shape[0]),
        "warmup_iters": args.robust_latency_warmup_iters,
        "timed_iters": args.robust_latency_timed_iters,
        "repeats": args.robust_latency_repeats,
        "models": {
            "A0_split": a0_parts,
            "A1b_mixed_path": a1b_parts,
        },
        "a1b_end_to_end_median_overhead_relative_vs_a0": overhead,
        "a1b_model_rollout_median_overhead_relative_vs_a0": rollout_overhead,
        "latency_overhead_le_3pct_vs_a0": bool(overhead <= 0.03),
        "interpretation": (
            "robust_latency_pass"
            if overhead <= 0.03
            else "latency_overhead_above_gate_in_robust_repeat_benchmark"
        ),
    }


def make_a1b_decision(evals: dict[str, Any], robust_latency: dict[str, Any]) -> dict[str, Any]:
    a0 = evals["A0_split"]
    a1b = evals["A1b_mixed_path"]
    a0_true = a0["modes"]["true_actions"]["all"]
    a1b_true = a1b["modes"]["true_actions"]["all"]
    h8_rel = relative_delta(a1b_true["h8_final_nmse"]["mean"], a0_true["h8_final_nmse"]["mean"])
    path_rel = relative_delta(a1b_true["path_nmse"]["mean"], a0_true["path_nmse"]["mean"])
    h1_rel = relative_delta(a1b_true["stepwise_nmse"]["mean"][0], a0_true["stepwise_nmse"]["mean"][0])
    a0_h8_norm = a0_true["stepwise_norm_ratio"]["mean"][-1]
    a1b_h8_norm = a1b_true["stepwise_norm_ratio"]["mean"][-1]
    h8_norm_rel = relative_delta(a1b_h8_norm, a0_h8_norm)
    a0_strongest = a0["modes"]["true_actions"]["strongest"]["h8_final_nmse"]["mean"]
    a1b_strongest = a1b["modes"]["true_actions"]["strongest"]["h8_final_nmse"]["mean"]
    strongest_rel = relative_delta(a1b_strongest, a0_strongest)
    a0_high_geometry = {
        subset: a0["action_gaps"]["reversed_action_sequence"][subset]["h8_final_nmse"]["mean"]
        for subset in GEOMETRY_SUBSETS
    }
    a1b_high_geometry = {
        subset: a1b["action_gaps"]["reversed_action_sequence"][subset]["h8_final_nmse"]["mean"]
        for subset in GEOMETRY_SUBSETS
    }
    a0_min_high_geometry = min(a0_high_geometry.values())
    a1b_min_high_geometry = min(a1b_high_geometry.values())
    a0_path_reverse = a0["action_gaps"]["reversed_action_sequence"]["all"]["path_nmse"]["mean"]
    a1b_path_reverse = a1b["action_gaps"]["reversed_action_sequence"]["all"]["path_nmse"]["mean"]
    a0_delta_reverse = a0["action_gaps"]["reversed_action_sequence"]["all"]["path_delta_cosine"]["mean"]
    a1b_delta_reverse = a1b["action_gaps"]["reversed_action_sequence"]["all"]["path_delta_cosine"]["mean"]
    a1b_corr = a1b["geometry_correlations"]["endpoint_se2_gap"]["h8_latent_reverse_gap"]
    content_gaps = {mode: a1b["action_gaps"][mode]["all"]["h8_final_nmse"]["mean"] for mode in CONTENT_MODES}
    a0_latency = a0["latency_h8"]["median_ms"]
    a1b_latency = a1b["latency_h8"]["median_ms"]
    latency_overhead = relative_delta(a1b_latency, a0_latency)
    robust_latency_overhead = robust_latency["a1b_end_to_end_median_overhead_relative_vs_a0"]
    a1b_sat = a1b["warp_parameter_stats"]["any_saturation_fraction"]
    gates = {
        "path_nmse_improves_ge_0_5pct_vs_a0": bool(path_rel <= -0.005),
        "path_nmse_improves_vs_a0": bool(path_rel < 0.0),
        "h8_true_nmse_not_worse_0_3pct_vs_a0": bool(h8_rel <= 0.003),
        "h1_nmse_regression_le_1pct_vs_a0": bool(h1_rel <= 0.01),
        "h8_norm_ratio_drop_le_1pct_vs_a0": bool(h8_norm_rel >= -0.01),
        "strongest_h8_nmse_not_worse_0_3pct_vs_a0": bool(strongest_rel <= 0.003),
        "high_geometry_endpoint_reverse_gap_positive": bool(a1b_min_high_geometry > 0.0),
        "high_geometry_endpoint_reverse_gap_ge_a0": bool(a1b_min_high_geometry >= a0_min_high_geometry),
        "path_reverse_gap_positive": bool(a1b_path_reverse > 0.0),
        "path_reverse_gap_ge_a0": bool(a1b_path_reverse >= a0_path_reverse),
        "delta_cosine_reverse_gap_not_down_more_than_10pct": bool(a1b_delta_reverse >= a0_delta_reverse * 0.90),
        "geometry_to_h8_reverse_corr_positive": bool(a1b_corr is not None and a1b_corr > 0.0),
        "content_gaps_positive": bool(all(value > 0.0 for value in content_gaps.values())),
        "latency_overhead_le_3pct_vs_a0": bool(robust_latency_overhead <= 0.03),
        "finite_predictions": bool(a1b["finite_prediction_check"]),
        "warp_params_no_saturation": bool(a1b["warp_parameter_stats"]["finite"] and a1b_sat == 0.0),
    }
    strict_pass_keys = [
        "path_nmse_improves_ge_0_5pct_vs_a0",
        "h8_true_nmse_not_worse_0_3pct_vs_a0",
        "h1_nmse_regression_le_1pct_vs_a0",
        "h8_norm_ratio_drop_le_1pct_vs_a0",
        "strongest_h8_nmse_not_worse_0_3pct_vs_a0",
        "high_geometry_endpoint_reverse_gap_positive",
        "path_reverse_gap_positive",
        "delta_cosine_reverse_gap_not_down_more_than_10pct",
        "geometry_to_h8_reverse_corr_positive",
        "content_gaps_positive",
        "latency_overhead_le_3pct_vs_a0",
        "finite_predictions",
        "warp_params_no_saturation",
    ]
    critical_keys = [
        "path_nmse_improves_vs_a0",
        "h8_true_nmse_not_worse_0_3pct_vs_a0",
        "h1_nmse_regression_le_1pct_vs_a0",
        "h8_norm_ratio_drop_le_1pct_vs_a0",
        "strongest_h8_nmse_not_worse_0_3pct_vs_a0",
        "high_geometry_endpoint_reverse_gap_positive",
        "path_reverse_gap_positive",
        "delta_cosine_reverse_gap_not_down_more_than_10pct",
        "geometry_to_h8_reverse_corr_positive",
        "content_gaps_positive",
        "latency_overhead_le_3pct_vs_a0",
        "finite_predictions",
        "warp_params_no_saturation",
    ]
    if all(gates[key] for key in strict_pass_keys):
        decision = "PASS"
        reason = "A1b clears the A0-relative path, accuracy, action, geometry, norm, latency, finite, and warp-stability gates."
    elif all(gates[key] for key in critical_keys):
        decision = "CONDITIONAL_PASS"
        if not gates["path_nmse_improves_ge_0_5pct_vs_a0"]:
            reason = "A1b improves path NMSE but remains below the 0.5% PASS gate."
        elif not gates["high_geometry_endpoint_reverse_gap_ge_a0"] or not gates["path_reverse_gap_ge_a0"]:
            reason = "A1b clears critical gates, but preferred action-order sensitivity gains over A0 are mixed."
        else:
            reason = "A1b clears critical gates but misses at least one preferred PASS condition."
    else:
        decision = "FAIL"
        reason = "A1b violates at least one critical A0-relative acceptance gate."
    return {
        "decision": decision,
        "reason": reason,
        "gates": gates,
        "h8_true_nmse_relative_delta_vs_a0": h8_rel,
        "path_nmse_relative_delta_vs_a0": path_rel,
        "h1_nmse_relative_delta_vs_a0": h1_rel,
        "a0_h8_norm_ratio": a0_h8_norm,
        "a1b_h8_norm_ratio": a1b_h8_norm,
        "h8_norm_ratio_relative_delta_vs_a0": h8_norm_rel,
        "a0_strongest_h8_nmse": a0_strongest,
        "a1b_strongest_h8_nmse": a1b_strongest,
        "strongest_h8_nmse_relative_delta_vs_a0": strongest_rel,
        "a0_high_geometry_h8_endpoint_reverse_gaps": a0_high_geometry,
        "a1b_high_geometry_h8_endpoint_reverse_gaps": a1b_high_geometry,
        "a0_min_high_geometry_h8_endpoint_reverse_gap": a0_min_high_geometry,
        "a1b_min_high_geometry_h8_endpoint_reverse_gap": a1b_min_high_geometry,
        "a0_path_reverse_gap": a0_path_reverse,
        "a1b_path_reverse_gap": a1b_path_reverse,
        "a0_delta_cosine_reverse_gap": a0_delta_reverse,
        "a1b_delta_cosine_reverse_gap": a1b_delta_reverse,
        "a1b_endpoint_se2_to_h8_corr": a1b_corr,
        "content_gaps": content_gaps,
        "latency_overhead_relative_vs_a0": latency_overhead,
        "robust_latency_overhead_relative_vs_a0": robust_latency_overhead,
        "a0_latency_median_ms": a0_latency,
        "a1b_latency_median_ms": a1b_latency,
        "a0_robust_latency_median_ms": robust_latency["models"]["A0_split"]["end_to_end"]["median_ms"],
        "a1b_robust_latency_median_ms": robust_latency["models"]["A1b_mixed_path"]["end_to_end"]["median_ms"],
        "a1b_robust_model_rollout_overhead_relative_vs_a0": robust_latency[
            "a1b_model_rollout_median_overhead_relative_vs_a0"
        ],
        "a1b_warp_saturation_fraction": a1b_sat,
    }


def render_markdown(report: dict[str, Any]) -> str:
    d = report["decision"]
    lines = [
        "# AWR-WM ActionCond-v1 A1b Mixed-Path Report",
        "",
        "Scope: H8 action-conditioned latent prediction only. No planner, ranking, CEM, MPC, goal scoring, DINOv2 re-encoding, H12 acceptance gate, A2 delta loss, norm loss, endpoint reverse loss, contrastive/ranking loss, or downstream action-selection logic was used.",
        "",
        report["a1_not_promoted_reason"],
        "",
        "A1b keeps the accepted A0-split architecture and restores the original mixed H4/H8 anchors, then adds a small full-path regularizer. This tests whether path supervision can help without diluting early and mid-step supervision.",
        "",
        f"Decision: **{d['decision']}**",
        f"Reason: {d['reason']}",
        f"Train device: `{report['train_device']}`; eval device: `{report['eval_device']}`",
        f"A1b checkpoint: `{report['a1b_checkpoint']}`",
        "",
        "## Objective",
        "",
        f"- Architecture: A0-split (`{MODEL_VARIANT}`), unchanged.",
        "- Warp branch input: normalized first three local action features only.",
        "- FiLM/residual branch input: full normalized 9D ActionCond-v1 vector.",
        "- Objective: `L_H1 + 0.5 * mean(L_H1...L_H4) + 0.25 * mean(L_H1...L_H8) + 0.25 * mean(L_H1...L_H8)`.",
        "- No delta, norm, endpoint reverse, contrastive, ranking, planner-aware, CEM, or MPC loss was added.",
        "",
        "## Feature Builder Check",
        "",
        feature_check_table(report),
        "",
        "## True-Action Stepwise Metrics",
        "",
        stepwise_true_table(report),
        "",
        "## H8 Final NMSE Subsets",
        "",
        h8_subset_table(report),
        "",
        "## A0 Vs A1 Vs A1b Action Gaps",
        "",
        action_gap_table(report),
        "",
        "## A0 Vs A1 Vs A1b Geometry Correlations",
        "",
        correlation_table(report),
        "",
        "## Latency, Params, And Memory",
        "",
        latency_table(report),
        "",
        "## Robust Latency Cross-Check",
        "",
        robust_latency_table(report),
        "",
        "## Warp Parameter Stability",
        "",
        warp_table(report),
        "",
        "## Norm Shrink Monitoring",
        "",
        norm_monitoring(report),
        "",
        "## Acceptance Gates",
        "",
        gates_table(report),
        "",
        "## Final Recommendation",
        "",
        final_recommendation(report),
    ]
    return "\n".join(lines) + "\n"


def feature_check_table(report: dict[str, Any]) -> str:
    check = report["feature_builder_correctness"]
    lines = [
        "| check | value |",
        "|---|---:|",
        f"| feature shape | `{check['feature_shape']}` |",
        f"| all features finite | `{check['all_features_finite']}` |",
        f"| feature max abs diff vs loop reference | {check['feature_max_abs_diff_vs_loop_reference']:.8f} |",
        f"| prediction max abs diff vs loop reference | {check['prediction_max_abs_diff_vs_loop_reference']:.8f} |",
        f"| features match tolerance | `{check['features_match_reference']}` |",
        f"| predictions match tolerance | `{check['predictions_match_reference']}` |",
    ]
    return "\n".join(lines)


def stepwise_true_table(report: dict[str, Any]) -> str:
    lines = ["| model | metric | H1 | H2 | H3 | H4 | H5 | H6 | H7 | H8 | path |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for model_name in COMPARISON_MODELS:
        row = report["models"][model_name]["modes"]["true_actions"]["all"]
        for metric_key, label, path_key in [
            ("stepwise_nmse", "NMSE", "path_nmse"),
            ("stepwise_cosine", "cosine", "path_cosine"),
            ("stepwise_norm_ratio", "norm ratio", None),
        ]:
            values = row[metric_key]["mean"]
            path_value = row[path_key]["mean"] if path_key else float(np.mean(values))
            lines.append(f"| {model_name} | {label} | " + " | ".join(f"{v:.6f}" for v in values) + f" | {path_value:.6f} |")
    return "\n".join(lines)


def h8_subset_table(report: dict[str, Any]) -> str:
    lines = ["| model | subset | count | H8 final NMSE |", "|---|---|---:|---:|"]
    for model_name in COMPARISON_MODELS:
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
    for model_name in ["A0_split", "A1_path", "A1b_mixed_path"]:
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
    for model_name in ["A0_split", "A1_path", "A1b_mixed_path"]:
        corr = report["models"][model_name]["geometry_correlations"]
        for key in GEOMETRY_KEYS:
            row = corr[key]
            lines.append(
                f"| {model_name} | {key} | {fmt_optional(row['h8_latent_reverse_gap'])} | "
                f"{fmt_optional(row['path_latent_reverse_gap'])} |"
            )
    return "\n".join(lines)


def latency_table(report: dict[str, Any]) -> str:
    lines = ["| model | params | median H8 ms | mean H8 ms | p90 H8 ms | memory RSS MB |", "|---|---:|---:|---:|---:|---:|"]
    for model_name in ["A0_split", "A1_path", "A1b_mixed_path"]:
        model = report["models"][model_name]
        lat = model["latency_h8"]
        lines.append(
            f"| {model_name} | {model['parameter_count']} | {lat['median_ms']:.6f} | "
            f"{lat['mean_ms']:.6f} | {lat['p90_ms']:.6f} | {lat['max_rss_mb']:.1f} |"
        )
    return "\n".join(lines)


def robust_latency_table(report: dict[str, Any]) -> str:
    robust = report["robust_latency_h8"]
    lines = [
        (
            f"Robust timing uses `{robust['repeats']}` repeats with `{robust['timed_iters']}` timed calls per repeat "
            f"after `{robust['warmup_iters']}` warmup calls on `{robust['device']}`."
        ),
        "",
        "| model | component | median ms | mean ms | std ms | p95 ms |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for model_name in ["A0_split", "A1b_mixed_path"]:
        model = robust["models"][model_name]
        for component in ["feature_construction", "normalization", "model_rollout", "end_to_end"]:
            row = model[component]
            lines.append(
                f"| {model_name} | {component} | {row['median_ms']:.6f} | {row['mean_ms']:.6f} | "
                f"{row['std_ms']:.6f} | {row['p95_ms']:.6f} |"
            )
    lines.extend(
        [
            "",
            f"- Robust A1b end-to-end median overhead vs A0: `{robust['a1b_end_to_end_median_overhead_relative_vs_a0'] * 100.0:+.3f}%`.",
            f"- Robust A1b model-rollout median overhead vs A0: `{robust['a1b_model_rollout_median_overhead_relative_vs_a0'] * 100.0:+.3f}%`.",
            f"- Robust latency gate passed: `{robust['latency_overhead_le_3pct_vs_a0']}`.",
        ]
    )
    return "\n".join(lines)


def warp_table(report: dict[str, Any]) -> str:
    lines = ["| model | param | mean | std | max abs | saturation frac |", "|---|---|---:|---:|---:|---:|"]
    for model_name in ["A0_split", "A1_path", "A1b_mixed_path"]:
        params = report["models"][model_name]["warp_parameter_stats"]["per_param"]
        for name in PARAM_NAMES:
            row = params[name]
            lines.append(
                f"| {model_name} | {name} | {row['mean']:.6f} | {row['std']:.6f} | "
                f"{row['max_abs']:.6f} | {row['saturation_fraction_abs_ge_95pct_bound']:.6f} |"
            )
    return "\n".join(lines)


def norm_monitoring(report: dict[str, Any]) -> str:
    d = report["decision"]
    dropped = d["h8_norm_ratio_relative_delta_vs_a0"] < -0.01
    lines = [
        f"- A0 H8 norm ratio: `{d['a0_h8_norm_ratio']:.6f}`.",
        f"- A1b H8 norm ratio: `{d['a1b_h8_norm_ratio']:.6f}`.",
        f"- Relative change vs A0: `{d['h8_norm_ratio_relative_delta_vs_a0'] * 100.0:+.3f}%`.",
        f"- Drops by more than 1% relative to A0: `{dropped}`.",
    ]
    return "\n".join(lines)


def gates_table(report: dict[str, Any]) -> str:
    lines = ["| gate | passed |", "|---|---:|"]
    for key, value in report["decision"]["gates"].items():
        lines.append(f"| {key} | `{value}` |")
    return "\n".join(lines)


def final_recommendation(report: dict[str, Any]) -> str:
    decision = report["decision"]["decision"]
    if decision == "PASS":
        return "Promote A1b as the current H8 ActionCond-v1 baseline."
    if decision == "CONDITIONAL_PASS":
        failed = [key for key, value in report["decision"]["gates"].items() if not value]
        return "Keep A0 unless there is a strong H8/action-order reason. A1b missed these PASS gates: `" + "`, `".join(failed) + "`."
    return "Stop path-objective experiments and keep A0."


def print_summary(report: dict[str, Any], json_path: Path, md_path: Path) -> None:
    decision = report["decision"]
    print("AWR-WM ActionCond-v1 A1b mixed path")
    print("  decision:", decision["decision"])
    print(f"  H8 true NMSE relative delta vs A0: {decision['h8_true_nmse_relative_delta_vs_a0'] * 100.0:+.3f}%")
    print(f"  path NMSE relative delta vs A0: {decision['path_nmse_relative_delta_vs_a0'] * 100.0:+.3f}%")
    print(f"  H1 NMSE relative delta vs A0: {decision['h1_nmse_relative_delta_vs_a0'] * 100.0:+.3f}%")
    print(f"  strongest H8 relative delta vs A0: {decision['strongest_h8_nmse_relative_delta_vs_a0'] * 100.0:+.3f}%")
    print(f"  H8 norm ratio relative delta vs A0: {decision['h8_norm_ratio_relative_delta_vs_a0'] * 100.0:+.3f}%")
    print(f"  wrote JSON: {json_path}")
    print(f"  wrote Markdown: {md_path}")


if __name__ == "__main__":
    main()
