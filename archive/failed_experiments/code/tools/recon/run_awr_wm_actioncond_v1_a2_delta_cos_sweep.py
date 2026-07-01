#!/usr/bin/env python3
"""Train and evaluate ActionCond-v1 A2_from_A0 delta-cosine sweep."""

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
import torch.nn.functional as F
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from recon_latents import (  # noqa: E402
    ACTIONCOND_V1_FEATURE_NAMES,
    ActionAffineWarpResidualActionCondV1A0Split,
    count_parameters,
)
from recon_latents.io import read_json, write_json  # noqa: E402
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
A1B_CHECKPOINT = Path("checkpoints/recon_awr_wm_actioncond_v1/a1b_mixed_path/best.pt")
SERVER_A0_REPRO_REPORT = Path("reports/recon_dinov2/server_a0_repro_check.json")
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
BASELINE_MODELS = ["E1_mixed_h4_h8", "A0_split", "A1b_mixed_path"]


@dataclass(frozen=True)
class SweepSpec:
    lambda_delta: float

    @property
    def token(self) -> str:
        if self.lambda_delta == 0.005:
            return "lam0005"
        if self.lambda_delta == 0.01:
            return "lam001"
        if self.lambda_delta == 0.02:
            return "lam002"
        if self.lambda_delta == 0.05:
            return "lam005"
        return f"lam{str(self.lambda_delta).replace('.', '_')}"

    @property
    def model_name(self) -> str:
        return f"A2_delta_cos_{self.token}"


def main() -> None:
    args = parse_args()
    if args.horizon != 8:
        raise ValueError(f"A2_from_A0 is H8-only; got --horizon {args.horizon}")
    repro = read_json(args.server_a0_repro_report)
    if repro["decision"]["decision"] != "PASS_REPRO":
        raise RuntimeError(f"server A0 reproduction did not pass: {args.server_a0_repro_report}")
    set_seed(args.seed)
    train_device = choose_device(args.train_device)
    eval_device = choose_device(args.eval_device)
    args.checkpoint_root.mkdir(parents=True, exist_ok=True)
    args.report_path.parent.mkdir(parents=True, exist_ok=True)

    train_ds = CachedLatentWindowDataset(args.latent_root, "train", args.history_len, args.horizon)
    val_ds = CachedLatentWindowDataset(args.latent_root, "val", args.history_len, args.horizon)
    test_ds = CachedLatentWindowDataset(args.latent_root, "test", args.history_len, args.horizon)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    test_loader = DataLoader(test_ds, batch_size=args.eval_batch_size, shuffle=False, num_workers=args.num_workers)

    e1_cpu = load_e1_record(args.e1_checkpoint, "cpu")
    feature_normalizer, feature_report = fit_actioncond_feature_normalizer(args.latent_root, train_ds, e1_cpu.normalizer)
    specs = [SweepSpec(value) for value in args.lambda_delta]
    trained = [
        train_a2_variant(spec, train_loader, val_loader, feature_normalizer, e1_cpu.hidden_dim, feature_report, args, train_device)
        for spec in specs
    ]

    e1_record = load_e1_record(args.e1_checkpoint, eval_device)
    a0_record = load_a0_record(args.a0_checkpoint, eval_device)
    a1b_record = load_a0_record(args.a1b_checkpoint, eval_device)
    records = {
        "E1_mixed_h4_h8": e1_record,
        "A0_split": a0_record,
        "A1b_mixed_path": a1b_record,
    }
    for row in trained:
        records[row["model_name"]] = load_a0_record(Path(row["checkpoint_path"]), eval_device)

    context = build_eval_context(test_ds, args)
    evals = {
        name: evaluate_record(record, test_loader, context, e1_record.normalizer.std, args, eval_device)
        for name, record in records.items()
    }
    for name, record in records.items():
        evals[name]["warp_parameter_stats"] = collect_warp_parameter_stats(record, test_loader, args, eval_device)
        evals[name]["latency_h8"] = benchmark_h8_latency(record, test_ds, e1_record.normalizer.std, args, eval_device)
    robust_latency = benchmark_a0_a2_latency(records, test_ds, args, eval_device)
    feature_check = feature_builder_correctness(records[trained[0]["model_name"]], test_ds, args, eval_device)
    decisions = {row["model_name"]: make_variant_decision(row["model_name"], evals, robust_latency) for row in trained}
    best_name = select_best_variant(decisions, evals)
    overall = make_overall_decision(best_name, decisions)

    report = {
        "scope": "H8 action-conditioned latent world model A2_from_A0 delta-cosine sweep",
        "server": server_summary(eval_device),
        "server_a0_reproduction": repro,
        "latent_root": str(args.latent_root),
        "train_device": train_device,
        "eval_device": eval_device,
        "history_len": args.history_len,
        "horizon": args.horizon,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "seed": args.seed,
        "lambda_delta_values": [spec.lambda_delta for spec in specs],
        "e1_checkpoint": str(args.e1_checkpoint),
        "a0_checkpoint": str(args.a0_checkpoint),
        "a1b_checkpoint": str(args.a1b_checkpoint),
        "feature_builder": {
            "feature_names": list(ACTIONCOND_V1_FEATURE_NAMES),
            "action_feature_dim": len(ACTIONCOND_V1_FEATURE_NAMES),
            "warp_action_dim": 3,
            "film_action_dim": len(ACTIONCOND_V1_FEATURE_NAMES),
            "note": "A2 reuses A0-split exactly; SE(2) cumulative pose is computed from raw unnormalized actions before 9D feature normalization.",
        },
        "feature_builder_correctness": feature_check,
        "feature_normalizer": feature_report,
        "training": trained,
        "models": evals,
        "robust_latency_h8": robust_latency,
        "variant_decisions": decisions,
        "best_variant": best_name,
        "decision": overall,
    }
    write_json(args.report_path, report)
    args.markdown_path.write_text(render_markdown(report), encoding="utf-8")
    print("A2 delta-cos sweep:", overall["decision"])
    print("  best:", best_name)
    print(f"  wrote JSON: {args.report_path}")
    print(f"  wrote Markdown: {args.markdown_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--latent-root", type=Path, default=Path("data/processed/recon_dinov2_vits14_224"))
    parser.add_argument("--e1-checkpoint", type=Path, default=E1_CHECKPOINT)
    parser.add_argument("--a0-checkpoint", type=Path, default=A0_CHECKPOINT)
    parser.add_argument("--a1b-checkpoint", type=Path, default=A1B_CHECKPOINT)
    parser.add_argument("--server-a0-repro-report", type=Path, default=SERVER_A0_REPRO_REPORT)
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
    parser.add_argument("--lambda-delta", type=float, nargs="+", default=[0.005, 0.01, 0.02, 0.05])
    parser.add_argument("--lambda-h4", type=float, default=0.5)
    parser.add_argument("--lambda-h8", type=float, default=0.25)
    parser.add_argument("--latency-warmup-iters", type=int, default=5)
    parser.add_argument("--latency-timed-iters", type=int, default=30)
    parser.add_argument("--robust-latency-warmup-iters", type=int, default=10)
    parser.add_argument("--robust-latency-timed-iters", type=int, default=30)
    parser.add_argument("--robust-latency-repeats", type=int, default=5)
    parser.add_argument("--feature-check-tolerance", type=float, default=1e-5)
    parser.add_argument("--checkpoint-root", type=Path, default=Path("checkpoints/recon_awr_wm_actioncond_v1"))
    parser.add_argument(
        "--report-path",
        type=Path,
        default=Path("reports/recon_dinov2/awr_wm_actioncond_v1_a2_delta_cos_sweep_report.json"),
    )
    parser.add_argument(
        "--markdown-path",
        type=Path,
        default=Path("reports/recon_dinov2/awr_wm_actioncond_v1_a2_delta_cos_sweep_report.md"),
    )
    return parser.parse_args()


def train_a2_variant(
    spec: SweepSpec,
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
    print(f"training {spec.model_name} on {device}")
    for epoch in range(1, args.epochs + 1):
        train_metrics = train_epoch_a2(model, train_loader, normalizer, spec, args, device, optimizer)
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
            f"{spec.model_name} epoch {epoch:03d} "
            f"loss={train_metrics['loss']:.6f} delta={train_metrics['delta_cosine_loss']:.6f} "
            f"valH4={val_metrics['h4_cumulative_nmse']:.6f}/{val_metrics['h4_final_nmse']:.6f} "
            f"valH8={val_metrics['h8_cumulative_nmse']:.6f}/{val_metrics['h8_final_nmse']:.6f}"
        )
        if val_score < best_val_score:
            best_val_score = val_score
            best_state = copy.deepcopy(model.state_dict())
    if best_state is None:
        raise RuntimeError(f"no best state captured for {spec.model_name}")
    checkpoint = {
        "model_state": best_state,
        "model_config": {
            "variant": MODEL_VARIANT,
            "model": MODEL_VARIANT,
            "objective_variant": "actioncond_v1_a2_from_a0_delta_cos",
            "hidden_dim": hidden_dim,
            "warp_action_dim": 3,
            "film_action_dim": len(ACTIONCOND_V1_FEATURE_NAMES),
            "action_feature_dim": len(ACTIONCOND_V1_FEATURE_NAMES),
            "action_feature_names": list(ACTIONCOND_V1_FEATURE_NAMES),
        },
        "action_feature_normalizer": normalizer.state_dict(),
        "action_feature_normalizer_report": feature_report,
        "variant": MODEL_VARIANT,
        "objective_variant": "actioncond_v1_a2_from_a0_delta_cos",
        "run_name": spec.model_name,
        "history": history,
        "best_val_score_h4_plus_h8_path_nmse": best_val_score,
        "train_objective": "A0 objective + lambda_delta * mean delta cosine; no raw delta NMSE loss",
        "lambda_h4": float(args.lambda_h4),
        "lambda_h8": float(args.lambda_h8),
        "lambda_delta": float(spec.lambda_delta),
    }
    path = args.checkpoint_root / f"a2_delta_cos_{spec.token}" / "best.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, path)
    return {
        "model_name": spec.model_name,
        "lambda_delta": float(spec.lambda_delta),
        "checkpoint_path": str(path),
        "parameter_count": count_parameters(model),
        "training_time_sec": time.perf_counter() - start,
        "best_val_score_h4_plus_h8_path_nmse": best_val_score,
        "history": history,
    }


def train_epoch_a2(
    model: torch.nn.Module,
    loader: DataLoader,
    normalizer: Any,
    spec: SweepSpec,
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
        base = (
            losses["step_loss"][:, 0]
            + args.lambda_h4 * losses["step_loss"][:, :4].mean(dim=1)
            + args.lambda_h8 * losses["step_loss"].mean(dim=1)
        )
        delta_loss = delta_cosine_loss(pred, target, z_t)
        loss = base.mean() + spec.lambda_delta * delta_loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        totals.update(
            {
                "loss": loss.detach(),
                "base_loss": base.mean().detach(),
                "delta_cosine_loss": delta_loss.detach(),
                "one_step_nmse": losses["step_nmse"][:, 0].mean().detach(),
                "h4_nmse": losses["step_nmse"][:, :4].mean().detach(),
                "path_nmse": losses["step_nmse"].mean().detach(),
                "path_cosine": losses["step_cosine"].mean().detach(),
            },
            len(z_t),
        )
    return totals.compute()


def delta_cosine_loss(pred: torch.Tensor, target: torch.Tensor, z_t: torch.Tensor) -> torch.Tensor:
    pred_prev = torch.cat([z_t[:, None], pred[:, :-1]], dim=1)
    target_prev = torch.cat([z_t[:, None], target[:, :-1]], dim=1)
    pred_delta = pred - pred_prev
    target_delta = target - target_prev
    return (1.0 - F.cosine_similarity(pred_delta.flatten(2), target_delta.flatten(2), dim=2)).mean()


def benchmark_a0_a2_latency(
    records: dict[str, Any],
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
    model_names = ["A0_split"] + [name for name in records if name.startswith("A2_delta_cos_")]
    parts = {name: benchmark_actioncond_record(records[name], z, raw_actions, device, latency_args) for name in model_names}
    a0_median = parts["A0_split"]["end_to_end"]["median_ms"]
    return {
        "device": device,
        "batch_size": int(z.shape[0]),
        "warmup_iters": args.robust_latency_warmup_iters,
        "timed_iters": args.robust_latency_timed_iters,
        "repeats": args.robust_latency_repeats,
        "models": parts,
        "overhead_vs_a0": {
            name: relative_delta(parts[name]["end_to_end"]["median_ms"], a0_median)
            for name in parts
            if name != "A0_split"
        },
    }


def make_variant_decision(model_name: str, evals: dict[str, Any], robust_latency: dict[str, Any]) -> dict[str, Any]:
    a0 = evals["A0_split"]
    variant = evals[model_name]
    a0_true = a0["modes"]["true_actions"]["all"]
    var_true = variant["modes"]["true_actions"]["all"]
    h8_rel = relative_delta(var_true["h8_final_nmse"]["mean"], a0_true["h8_final_nmse"]["mean"])
    path_rel = relative_delta(var_true["path_nmse"]["mean"], a0_true["path_nmse"]["mean"])
    h1_rel = relative_delta(var_true["stepwise_nmse"]["mean"][0], a0_true["stepwise_nmse"]["mean"][0])
    norm_rel = relative_delta(var_true["stepwise_norm_ratio"]["mean"][-1], a0_true["stepwise_norm_ratio"]["mean"][-1])
    delta_rel = relative_delta(var_true["path_delta_cosine"]["mean"], a0_true["path_delta_cosine"]["mean"])
    a0_reverse = a0["action_gaps"]["reversed_action_sequence"]
    var_reverse = variant["action_gaps"]["reversed_action_sequence"]
    a0_delta_gap = a0_reverse["all"]["path_delta_cosine"]["mean"]
    var_delta_gap = var_reverse["all"]["path_delta_cosine"]["mean"]
    high_geometry_gap = min(var_reverse[subset]["h8_final_nmse"]["mean"] for subset in GEOMETRY_SUBSETS)
    endpoint_corr = variant["geometry_correlations"]["endpoint_se2_gap"]["h8_latent_reverse_gap"]
    content_gaps = {mode: variant["action_gaps"][mode]["all"]["h8_final_nmse"]["mean"] for mode in CONTENT_MODES}
    latency_overhead = robust_latency["overhead_vs_a0"][model_name]
    sat = variant["warp_parameter_stats"]["any_saturation_fraction"]
    h8_or_path_pass = h8_rel <= -0.0075 or (path_rel <= -0.005 and h8_rel <= 0.003)
    gates = {
        "h8_or_path_accuracy_gate": bool(h8_or_path_pass),
        "h8_true_nmse_not_worse_0_3pct_vs_a0": bool(h8_rel <= 0.003),
        "h1_nmse_regression_le_1pct_vs_a0": bool(h1_rel <= 0.01),
        "h8_norm_ratio_drop_le_1pct_vs_a0": bool(norm_rel >= -0.01),
        "true_delta_cosine_improves_vs_a0": bool(delta_rel < 0.0),
        "delta_cosine_reverse_gap_within_10pct_vs_a0": bool(var_delta_gap >= a0_delta_gap * 0.90),
        "endpoint_corr_positive_or_improves_with_h8": bool(
            endpoint_corr is not None and (endpoint_corr >= a0["geometry_correlations"]["endpoint_se2_gap"]["h8_latent_reverse_gap"] or (endpoint_corr > 0.0 and h8_rel < 0.0))
        ),
        "high_geometry_endpoint_reverse_gap_positive": bool(high_geometry_gap > 0.0),
        "content_gaps_positive": bool(all(value > 0.0 for value in content_gaps.values())),
        "latency_overhead_le_3pct_vs_a0": bool(latency_overhead <= 0.03),
        "finite_predictions": bool(variant["finite_prediction_check"]),
        "warp_params_no_saturation": bool(variant["warp_parameter_stats"]["finite"] and sat == 0.0),
    }
    strict = all(gates.values())
    no_regression = all(
        gates[key]
        for key in [
            "h8_true_nmse_not_worse_0_3pct_vs_a0",
            "h1_nmse_regression_le_1pct_vs_a0",
            "h8_norm_ratio_drop_le_1pct_vs_a0",
            "delta_cosine_reverse_gap_within_10pct_vs_a0",
            "high_geometry_endpoint_reverse_gap_positive",
            "content_gaps_positive",
            "latency_overhead_le_3pct_vs_a0",
            "finite_predictions",
            "warp_params_no_saturation",
        ]
    )
    if strict:
        decision = "PASS"
        reason = "A2 clears accuracy, delta, geometry, action, latency, finite, and warp-stability gates."
    elif no_regression and (h8_rel < 0.0 or path_rel < 0.0 or delta_rel < 0.0):
        decision = "CONDITIONAL_PASS"
        reason = "A2 has useful improvements but misses at least one primary PASS gate."
    else:
        decision = "FAIL"
        reason = "A2 violates at least one critical A0-relative gate."
    return {
        "decision": decision,
        "reason": reason,
        "gates": gates,
        "h8_true_nmse_relative_delta_vs_a0": h8_rel,
        "path_nmse_relative_delta_vs_a0": path_rel,
        "h1_nmse_relative_delta_vs_a0": h1_rel,
        "h8_norm_ratio_relative_delta_vs_a0": norm_rel,
        "true_delta_cosine_relative_delta_vs_a0": delta_rel,
        "a0_delta_cosine_reverse_gap": a0_delta_gap,
        "variant_delta_cosine_reverse_gap": var_delta_gap,
        "high_geometry_endpoint_reverse_gap_min": high_geometry_gap,
        "endpoint_se2_to_h8_reverse_corr": endpoint_corr,
        "content_gaps": content_gaps,
        "latency_overhead_relative_vs_a0": latency_overhead,
        "warp_saturation_fraction": sat,
    }


def select_best_variant(decisions: dict[str, Any], evals: dict[str, Any]) -> str:
    def score(name: str) -> tuple[int, float, float, float]:
        decision_rank = {"PASS": 0, "CONDITIONAL_PASS": 1, "FAIL": 2}[decisions[name]["decision"]]
        true_all = evals[name]["modes"]["true_actions"]["all"]
        return (
            decision_rank,
            true_all["h8_final_nmse"]["mean"],
            true_all["path_nmse"]["mean"],
            true_all["path_delta_cosine"]["mean"],
        )

    return min(decisions, key=score)


def make_overall_decision(best_name: str, decisions: dict[str, Any]) -> dict[str, Any]:
    best = decisions[best_name]
    if best["decision"] == "PASS":
        recommendation = "Promote best A2_from_A0 as the high-accuracy ActionCond-v1 baseline."
    elif best["decision"] == "CONDITIONAL_PASS":
        recommendation = "Keep A0 as main baseline and consider A3 deeper residual transition."
    else:
        recommendation = "Stop loss-based experiments and move to A3 deeper residual transition."
    return {
        "decision": best["decision"],
        "best_variant": best_name,
        "best_variant_reason": best["reason"],
        "recommendation": recommendation,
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


def render_markdown(report: dict[str, Any]) -> str:
    decision = report["decision"]
    lines = [
        "# AWR-WM ActionCond-v1 A2 Delta-Cosine Sweep",
        "",
        "Scope: H8 action-conditioned latent world model only. No planner, ranking, CEM, MPC, goal scoring, DINOv2 re-encoding, H12 acceptance gate, endpoint reverse loss, norm loss, raw delta NMSE training loss, or checkpoint commit was used.",
        "",
        f"Decision: **{decision['decision']}**",
        f"Best variant: `{decision['best_variant']}`",
        f"Recommendation: {decision['recommendation']}",
        "",
        "## Server Setup",
        "",
        f"- GPU: `{report['server'].get('gpu_name', 'n/a')}`",
        f"- GPU memory: `{report['server'].get('gpu_memory_gb', 'n/a')}` GB",
        f"- Torch: `{report['server']['torch']}`",
        f"- CUDA: `{report['server']['cuda_version']}`",
        f"- A0 reproduction: `{report['server_a0_reproduction']['decision']['decision']}`",
        "",
        "## Baseline Context",
        "",
        "`A0_split` is the accepted main H8 ActionCond-v1 baseline because the ActionCond-v1 structure fixed the main action-conditioning weakness. `A1_path` and `A1b_mixed_path` were retained as stable positive ablations but were not promoted because their path NMSE gains were below the 0.5% gate.",
        "",
        "## Lambda Results",
        "",
        lambda_table(report),
        "",
        "## True-Action Stepwise Metrics",
        "",
        stepwise_table(report),
        "",
        "## Action And Geometry Diagnostics",
        "",
        diagnostic_table(report),
        "",
        "## Latency And Stability",
        "",
        latency_table(report),
        "",
        "## Variant Gates",
        "",
        gates_table(report),
    ]
    return "\n".join(lines) + "\n"


def lambda_table(report: dict[str, Any]) -> str:
    lines = [
        "| variant | lambda_delta | decision | H8 NMSE | path NMSE | delta cosine path | H8 rel vs A0 | path rel vs A0 | delta rel vs A0 |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    a0 = report["models"]["A0_split"]["modes"]["true_actions"]["all"]
    for row in report["training"]:
        name = row["model_name"]
        true = report["models"][name]["modes"]["true_actions"]["all"]
        d = report["variant_decisions"][name]
        lines.append(
            f"| {name} | {row['lambda_delta']:.3f} | {d['decision']} | "
            f"{true['h8_final_nmse']['mean']:.6f} | {true['path_nmse']['mean']:.6f} | "
            f"{true['path_delta_cosine']['mean']:.6f} | "
            f"{relative_delta(true['h8_final_nmse']['mean'], a0['h8_final_nmse']['mean']) * 100.0:+.3f}% | "
            f"{relative_delta(true['path_nmse']['mean'], a0['path_nmse']['mean']) * 100.0:+.3f}% | "
            f"{relative_delta(true['path_delta_cosine']['mean'], a0['path_delta_cosine']['mean']) * 100.0:+.3f}% |"
        )
    return "\n".join(lines)


def stepwise_table(report: dict[str, Any]) -> str:
    names = BASELINE_MODELS + [row["model_name"] for row in report["training"]]
    lines = ["| model | metric | H1 | H2 | H3 | H4 | H5 | H6 | H7 | H8 | path |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name in names:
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


def diagnostic_table(report: dict[str, Any]) -> str:
    names = ["A0_split"] + [row["model_name"] for row in report["training"]]
    lines = [
        "| model | high-geom endpoint reverse gap | path reverse gap | delta reverse gap | endpoint SE2 -> H8 corr | zero gap | shuffle gap | repeat gap | noise0.5 gap | noise1.0 gap |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in names:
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


def latency_table(report: dict[str, Any]) -> str:
    names = ["A0_split"] + [row["model_name"] for row in report["training"]]
    lines = ["| model | params | median H8 ms | robust overhead vs A0 | finite | warp saturation |", "|---|---:|---:|---:|---:|---:|"]
    for name in names:
        model = report["models"][name]
        lat = model["latency_h8"]
        overhead = 0.0 if name == "A0_split" else report["robust_latency_h8"]["overhead_vs_a0"][name]
        lines.append(
            f"| {name} | {model['parameter_count']} | {lat['median_ms']:.6f} | "
            f"{overhead * 100.0:+.3f}% | `{model['finite_prediction_check']}` | "
            f"{model['warp_parameter_stats']['any_saturation_fraction']:.6f} |"
        )
    return "\n".join(lines)


def gates_table(report: dict[str, Any]) -> str:
    lines = ["| variant | gate | passed |", "|---|---|---:|"]
    for name, decision in report["variant_decisions"].items():
        for key, value in decision["gates"].items():
            lines.append(f"| {name} | {key} | `{value}` |")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
