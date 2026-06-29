#!/usr/bin/env python3
"""Train and evaluate ActionCond-v1 A1 path supervision on H8 latents."""

from __future__ import annotations

import argparse
import copy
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
sys.path.insert(0, str(Path(__file__).resolve().parent))

from recon_latents import (  # noqa: E402
    ACTIONCOND_V1_FEATURE_NAMES,
    ActionAffineWarpResidualActionCondV1A0Split,
    count_parameters,
    build_actioncond_v1_features,
)
from recon_latents.io import write_json  # noqa: E402
from benchmark_actioncond_v1_latency import build_actioncond_v1_features_reference  # noqa: E402
from run_awr_wm_actioncond_v1_a0_split import (  # noqa: E402
    ACTION_MODES,
    COUNTERFACTUAL_MODES,
    E1_CHECKPOINT,
    GEOMETRY_KEYS,
    PARAM_NAMES,
    SUBSETS,
    RunningTotals,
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
    stats,
    step_stats,
    benchmark_h8_latency,
)
from run_latent_action_ablations import CachedLatentWindowDataset  # noqa: E402


A0_CHECKPOINT = Path("checkpoints/recon_awr_wm_actioncond_v1/a0_split/best.pt")
VARIANT_NAME = "actioncond_v1_a1_path"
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


def main() -> None:
    args = parse_args()
    if args.horizon != 8:
        raise ValueError(f"ActionCond-v1 A1 path supervision is H8-only; got --horizon {args.horizon}")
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
    trained = train_a1_path(train_loader, val_loader, feature_normalizer, e1_cpu.hidden_dim, feature_report, args, train_device)

    e1_record = load_e1_record(args.e1_checkpoint, eval_device)
    a0_record = load_a0_record(args.a0_checkpoint, eval_device)
    a1_record = load_a0_record(Path(trained["checkpoint_path"]), eval_device)
    context = build_eval_context(test_ds, args)
    records = {"E1_mixed_h4_h8": e1_record, "A0_split": a0_record, "A1_path": a1_record}
    evals = {
        name: evaluate_record(record, test_loader, context, e1_record.normalizer.std, args, eval_device)
        for name, record in records.items()
    }
    for name, record in records.items():
        evals[name]["warp_parameter_stats"] = collect_warp_parameter_stats(record, test_loader, args, eval_device)
        evals[name]["latency_h8"] = benchmark_h8_latency(record, test_ds, e1_record.normalizer.std, args, eval_device)

    feature_check = feature_builder_correctness(a1_record, test_ds, args, eval_device)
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
        "a1_checkpoint": trained["checkpoint_path"],
        "feature_builder": {
            "feature_names": list(ACTIONCOND_V1_FEATURE_NAMES),
            "action_feature_dim": len(ACTIONCOND_V1_FEATURE_NAMES),
            "warp_action_dim": 3,
            "film_action_dim": len(ACTIONCOND_V1_FEATURE_NAMES),
            "note": "SE(2) cumulative pose is computed from raw unnormalized actions before 9D feature normalization.",
        },
        "feature_builder_correctness": feature_check,
        "feature_normalizer": feature_report,
        "training": trained["summary"],
        "eval_context": context["summary"],
        "models": evals,
        "decision": make_a1_decision(evals),
    }
    write_json(args.report_path, report)
    args.markdown_path.write_text(render_markdown(report), encoding="utf-8")
    print_summary(report, args.report_path, args.markdown_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--latent-root", type=Path, default=Path("data/processed/recon_dinov2_vits14_224"))
    parser.add_argument("--e1-checkpoint", type=Path, default=E1_CHECKPOINT)
    parser.add_argument("--a0-checkpoint", type=Path, default=A0_CHECKPOINT)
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
    parser.add_argument("--lambda-path", type=float, default=0.5)
    parser.add_argument("--latency-warmup-iters", type=int, default=5)
    parser.add_argument("--latency-timed-iters", type=int, default=30)
    parser.add_argument("--feature-check-tolerance", type=float, default=1e-5)
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints/recon_awr_wm_actioncond_v1/a1_path"))
    parser.add_argument("--report-path", type=Path, default=Path("reports/recon_dinov2/awr_wm_actioncond_v1_a1_path_report.json"))
    parser.add_argument("--markdown-path", type=Path, default=Path("reports/recon_dinov2/awr_wm_actioncond_v1_a1_path_report.md"))
    return parser.parse_args()


def train_a1_path(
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
    print(f"training A1_path on {device}")
    for epoch in range(1, args.epochs + 1):
        train_metrics = train_epoch_a1(model, train_loader, normalizer, args, device, optimizer)
        val_metrics = evaluate_quick(model, val_loader, normalizer, device)
        val_score = val_metrics["h8_cumulative_nmse"] + val_metrics["h8_cumulative_cosine"]
        row = {
            "epoch": epoch,
            "train": train_metrics,
            "val": val_metrics,
            "val_score_h8_path_nmse_plus_cosine": val_score,
            "elapsed_sec": time.perf_counter() - start,
        }
        history.append(row)
        print(
            f"A1_path epoch {epoch:03d} "
            f"loss={train_metrics['loss']:.6f} "
            f"valPath={val_metrics['h8_cumulative_nmse']:.6f}/{val_metrics['h8_cumulative_cosine']:.6f} "
            f"valH8={val_metrics['h8_final_nmse']:.6f}"
        )
        if val_score < best_val_score:
            best_val_score = val_score
            best_state = copy.deepcopy(model.state_dict())
    if best_state is None:
        raise RuntimeError("no best A1 path state captured")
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
        "run_name": "a1_path",
        "history": history,
        "best_val_score_h8_path_nmse_plus_cosine": best_val_score,
        "train_objective": "L_H1 + 0.5 * mean(L_H1 ... L_H8), each step loss = NMSE + cosine_distance",
        "lambda_path": float(args.lambda_path),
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
            "lambda_path": float(args.lambda_path),
            "best_val_score_h8_path_nmse_plus_cosine": best_val_score,
            "history": history,
        },
    }


def train_epoch_a1(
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
        sample_loss = losses["step_loss"][:, 0] + args.lambda_path * losses["step_loss"].mean(dim=1)
        loss = sample_loss.mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        totals.update(
            {
                "loss": loss.detach(),
                "one_step_nmse": losses["step_nmse"][:, 0].mean().detach(),
                "path_nmse": losses["step_nmse"].mean().detach(),
                "path_cosine": losses["step_cosine"].mean().detach(),
            },
            len(z_t),
        )
    return totals.compute()


@torch.no_grad()
def feature_builder_correctness(record: Any, dataset: CachedLatentWindowDataset, args: argparse.Namespace, device: str) -> dict[str, Any]:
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


def make_a1_decision(evals: dict[str, Any]) -> dict[str, Any]:
    a0 = evals["A0_split"]
    a1 = evals["A1_path"]
    a0_true = a0["modes"]["true_actions"]["all"]
    a1_true = a1["modes"]["true_actions"]["all"]
    h8_rel = relative_delta(a1_true["h8_final_nmse"]["mean"], a0_true["h8_final_nmse"]["mean"])
    path_rel = relative_delta(a1_true["path_nmse"]["mean"], a0_true["path_nmse"]["mean"])
    h1_rel = relative_delta(a1_true["stepwise_nmse"]["mean"][0], a0_true["stepwise_nmse"]["mean"][0])
    a0_h8_norm = a0_true["stepwise_norm_ratio"]["mean"][-1]
    a1_h8_norm = a1_true["stepwise_norm_ratio"]["mean"][-1]
    h8_norm_rel = relative_delta(a1_h8_norm, a0_h8_norm)
    a0_high_geometry = {
        subset: a0["action_gaps"]["reversed_action_sequence"][subset]["h8_final_nmse"]["mean"]
        for subset in GEOMETRY_SUBSETS
    }
    a1_high_geometry = {
        subset: a1["action_gaps"]["reversed_action_sequence"][subset]["h8_final_nmse"]["mean"]
        for subset in GEOMETRY_SUBSETS
    }
    a0_min_high_geometry = min(a0_high_geometry.values())
    a1_min_high_geometry = min(a1_high_geometry.values())
    a0_path_reverse = a0["action_gaps"]["reversed_action_sequence"]["all"]["path_nmse"]["mean"]
    a1_path_reverse = a1["action_gaps"]["reversed_action_sequence"]["all"]["path_nmse"]["mean"]
    a0_delta_reverse = a0["action_gaps"]["reversed_action_sequence"]["all"]["path_delta_cosine"]["mean"]
    a1_delta_reverse = a1["action_gaps"]["reversed_action_sequence"]["all"]["path_delta_cosine"]["mean"]
    a0_corr = a0["geometry_correlations"]["endpoint_se2_gap"]["h8_latent_reverse_gap"]
    a1_corr = a1["geometry_correlations"]["endpoint_se2_gap"]["h8_latent_reverse_gap"]
    content_gaps = {mode: a1["action_gaps"][mode]["all"]["h8_final_nmse"]["mean"] for mode in CONTENT_MODES}
    a0_latency = a0["latency_h8"]["median_ms"]
    a1_latency = a1["latency_h8"]["median_ms"]
    latency_overhead = relative_delta(a1_latency, a0_latency)
    a1_sat = a1["warp_parameter_stats"]["any_saturation_fraction"]
    gates = {
        "h8_true_nmse_not_worse_0_3pct_vs_a0": bool(h8_rel <= 0.003),
        "path_nmse_improves_ge_0_5pct_vs_a0": bool(path_rel <= -0.005),
        "path_nmse_not_worse_vs_a0": bool(path_rel <= 0.0),
        "h1_nmse_regression_le_1pct_vs_a0": bool(h1_rel <= 0.01),
        "h8_norm_ratio_drop_le_1pct_vs_a0": bool(h8_norm_rel >= -0.01),
        "high_geometry_endpoint_reverse_gap_positive": bool(a1_min_high_geometry > 0.0),
        "high_geometry_endpoint_reverse_gap_ge_a0": bool(a1_min_high_geometry >= a0_min_high_geometry),
        "path_reverse_gap_positive": bool(a1_path_reverse > 0.0),
        "path_reverse_gap_ge_a0": bool(a1_path_reverse >= a0_path_reverse),
        "delta_cosine_reverse_gap_not_down_more_than_10pct": bool(a1_delta_reverse >= a0_delta_reverse * 0.90),
        "geometry_to_h8_reverse_corr_positive": bool(a1_corr is not None and a1_corr > 0.05),
        "content_gaps_positive": bool(all(value > 0.0 for value in content_gaps.values())),
        "latency_overhead_le_3pct_vs_a0": bool(latency_overhead <= 0.03),
        "finite_predictions": bool(a1["finite_prediction_check"]),
        "warp_params_no_saturation": bool(a1["warp_parameter_stats"]["finite"] and a1_sat == 0.0),
    }
    strict_pass_keys = [
        "h8_true_nmse_not_worse_0_3pct_vs_a0",
        "path_nmse_improves_ge_0_5pct_vs_a0",
        "h1_nmse_regression_le_1pct_vs_a0",
        "h8_norm_ratio_drop_le_1pct_vs_a0",
        "high_geometry_endpoint_reverse_gap_positive",
        "high_geometry_endpoint_reverse_gap_ge_a0",
        "path_reverse_gap_positive",
        "path_reverse_gap_ge_a0",
        "delta_cosine_reverse_gap_not_down_more_than_10pct",
        "geometry_to_h8_reverse_corr_positive",
        "content_gaps_positive",
        "latency_overhead_le_3pct_vs_a0",
        "finite_predictions",
        "warp_params_no_saturation",
    ]
    fail_keys = [
        "h8_true_nmse_not_worse_0_3pct_vs_a0",
        "path_nmse_not_worse_vs_a0",
        "h1_nmse_regression_le_1pct_vs_a0",
        "h8_norm_ratio_drop_le_1pct_vs_a0",
        "high_geometry_endpoint_reverse_gap_positive",
        "path_reverse_gap_positive",
        "delta_cosine_reverse_gap_not_down_more_than_10pct",
        "geometry_to_h8_reverse_corr_positive",
        "content_gaps_positive",
        "finite_predictions",
        "warp_params_no_saturation",
    ]
    if all(gates[key] for key in strict_pass_keys):
        decision = "PASS"
        reason = "A1 improves path NMSE and preserves A0 accuracy, action sensitivity, geometry correlation, latency, finite checks, and warp stability."
    elif all(gates[key] for key in fail_keys):
        decision = "CONDITIONAL_PASS"
        if not gates["path_nmse_improves_ge_0_5pct_vs_a0"]:
            reason = "A1 remains stable but path NMSE improvement is below the 0.5% PASS gate."
        elif not gates["high_geometry_endpoint_reverse_gap_ge_a0"]:
            reason = "A1 improves or preserves stability but endpoint reverse sensitivity does not improve over A0."
        elif not gates["path_reverse_gap_ge_a0"]:
            reason = "A1 passes critical safety gates but path reverse sensitivity does not improve over A0."
        elif not gates["latency_overhead_le_3pct_vs_a0"]:
            reason = "A1 passes critical quality gates, but latency overhead is above the 3% PASS gate."
        else:
            reason = "A1 passes critical gates but misses at least one preferred PASS condition."
    else:
        decision = "FAIL"
        reason = "A1 violates at least one critical acceptance gate."
    return {
        "decision": decision,
        "reason": reason,
        "gates": gates,
        "h8_true_nmse_relative_delta_vs_a0": h8_rel,
        "path_nmse_relative_delta_vs_a0": path_rel,
        "h1_nmse_relative_delta_vs_a0": h1_rel,
        "a0_h8_norm_ratio": a0_h8_norm,
        "a1_h8_norm_ratio": a1_h8_norm,
        "h8_norm_ratio_relative_delta_vs_a0": h8_norm_rel,
        "a0_high_geometry_h8_endpoint_reverse_gaps": a0_high_geometry,
        "a1_high_geometry_h8_endpoint_reverse_gaps": a1_high_geometry,
        "a0_min_high_geometry_h8_endpoint_reverse_gap": a0_min_high_geometry,
        "a1_min_high_geometry_h8_endpoint_reverse_gap": a1_min_high_geometry,
        "a0_path_reverse_gap": a0_path_reverse,
        "a1_path_reverse_gap": a1_path_reverse,
        "a0_delta_cosine_reverse_gap": a0_delta_reverse,
        "a1_delta_cosine_reverse_gap": a1_delta_reverse,
        "a0_endpoint_se2_to_h8_corr": a0_corr,
        "a1_endpoint_se2_to_h8_corr": a1_corr,
        "content_gaps": content_gaps,
        "latency_overhead_relative_vs_a0": latency_overhead,
        "a0_latency_median_ms": a0_latency,
        "a1_latency_median_ms": a1_latency,
        "a1_warp_saturation_fraction": a1_sat,
    }


def render_markdown(report: dict[str, Any]) -> str:
    d = report["decision"]
    lines = [
        "# AWR-WM ActionCond-v1 A1 Path Report",
        "",
        "Scope: H8 action-conditioned latent prediction only. No planner, ranking, CEM, MPC, goal scoring, DINOv2 re-encoding, H12 acceptance gate, A2 delta loss, norm loss, contrastive/ranking loss, or downstream action-selection logic was used.",
        "",
        "A1 is motivated by multi-step latent prediction and action-conditioned self-predictive dynamics, but this pass implements only a local H1-H8 path-supervision objective on top of the accepted A0-split architecture.",
        "",
        f"Decision: **{d['decision']}**",
        f"Reason: {d['reason']}",
        f"Train device: `{report['train_device']}`; eval device: `{report['eval_device']}`",
        f"A1 checkpoint: `{report['a1_checkpoint']}`",
        "",
        "## Objective",
        "",
        f"- Architecture: A0-split (`{MODEL_VARIANT}`), unchanged.",
        "- Warp branch input: normalized first three local action features only.",
        "- FiLM/residual branch input: full normalized 9D ActionCond-v1 vector.",
        f"- Objective: `L_H1 + {report['training']['lambda_path']:.3f} * mean(L_H1 ... L_H8)`, where each step loss is `NMSE + cosine_distance`.",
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
        "## A0 Vs A1 Action Gaps",
        "",
        action_gap_table(report),
        "",
        "## A0 Vs A1 Geometry Correlations",
        "",
        correlation_table(report),
        "",
        "## Latency, Params, And Memory",
        "",
        latency_table(report),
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
    for model_name in ["E1_mixed_h4_h8", "A0_split", "A1_path"]:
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
    for model_name in ["E1_mixed_h4_h8", "A0_split", "A1_path"]:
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
    for model_name in ["A0_split", "A1_path"]:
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
    for model_name in ["A0_split", "A1_path"]:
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
    for model_name in ["A0_split", "A1_path"]:
        model = report["models"][model_name]
        lat = model["latency_h8"]
        lines.append(
            f"| {model_name} | {model['parameter_count']} | {lat['median_ms']:.6f} | "
            f"{lat['mean_ms']:.6f} | {lat['p90_ms']:.6f} | {lat['max_rss_mb']:.1f} |"
        )
    return "\n".join(lines)


def warp_table(report: dict[str, Any]) -> str:
    lines = ["| model | param | mean | std | max abs | saturation frac |", "|---|---|---:|---:|---:|---:|"]
    for model_name in ["A0_split", "A1_path"]:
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
        f"- A1 H8 norm ratio: `{d['a1_h8_norm_ratio']:.6f}`.",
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
        return "Promote A1 as the current H8 ActionCond-v1 baseline, then decide whether A2 delta cosine is still needed."
    if decision == "CONDITIONAL_PASS":
        failed = [key for key, value in report["decision"]["gates"].items() if not value]
        return "Keep A0 as the main baseline for now. A1 missed these PASS gates: `" + "`, `".join(failed) + "`."
    return "Keep A0 as the main baseline and do not proceed to A2."


def fmt_optional(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.6f}"


def print_summary(report: dict[str, Any], json_path: Path, md_path: Path) -> None:
    decision = report["decision"]
    print("AWR-WM ActionCond-v1 A1 path")
    print("  decision:", decision["decision"])
    print(f"  H8 true NMSE relative delta vs A0: {decision['h8_true_nmse_relative_delta_vs_a0'] * 100.0:+.3f}%")
    print(f"  path NMSE relative delta vs A0: {decision['path_nmse_relative_delta_vs_a0'] * 100.0:+.3f}%")
    print(f"  H1 NMSE relative delta vs A0: {decision['h1_nmse_relative_delta_vs_a0'] * 100.0:+.3f}%")
    print(f"  H8 norm ratio relative delta vs A0: {decision['h8_norm_ratio_relative_delta_vs_a0'] * 100.0:+.3f}%")
    print(f"  wrote JSON: {json_path}")
    print(f"  wrote Markdown: {md_path}")


if __name__ == "__main__":
    main()
