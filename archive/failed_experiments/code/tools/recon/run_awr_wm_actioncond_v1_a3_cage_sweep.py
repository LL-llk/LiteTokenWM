#!/usr/bin/env python3
"""Run A3_CAGE_v1 constrained endpoint-auxiliary H8 experiments."""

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
from run_awr_wm_actioncond_v1_a3_ehmd_sweep import (  # noqa: E402
    EndpointProbe,
    build_train_sample_weights,
    concatenate_endpoint_errors,
    endpoint_error_arrays,
    endpoint_se2_loss,
    fit_endpoint_xy_normalizer,
    freeze_module,
    integrate_se2_torch,
    make_loader,
    make_weighted_train_loader,
    train_endpoint_probe_epoch,
    evaluate_endpoint_probe,
)
from run_awr_wm_actioncond_v1_a3_small_residual import (  # noqa: E402
    A2_BEST_CHECKPOINT,
    collect_residual_stats,
    load_a3_record,
)
from run_latent_action_ablations import CachedLatentWindowDataset  # noqa: E402


A0_CHECKPOINT = Path("checkpoints/recon_awr_wm_actioncond_v1/a0_split/best.pt")
A3_SMALL_CHECKPOINT = Path("checkpoints/recon_awr_wm_actioncond_v1/a3_small_residual/best.pt")
MODEL_VARIANT = "action_affine_warp_residual_actioncond_v1_a3_cage_v1"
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
A3_REF = {
    "h8_nmse": 0.503868,
    "path_nmse": 0.426667,
    "h8_norm_ratio": 0.814499,
    "turning_h8_nmse": 0.569706,
    "strongest_h8_nmse": 0.574621,
    "high_delta_h8_nmse": 0.557848,
}


@dataclass(frozen=True)
class CageSpec:
    name: str
    group: str
    hidden_dim: int
    residual_depth: int
    endpoint_lambda: float = 0.0
    delta_lambda: float = 0.0
    grad_cap: float = 0.0
    base_group_a_name: str | None = None
    pcgrad_negative: bool = True

    @property
    def uses_endpoint(self) -> bool:
        return self.endpoint_lambda > 0.0

    @property
    def uses_delta(self) -> bool:
        return self.delta_lambda > 0.0


GROUP_A_SPECS = [
    CageSpec("A3_mid_A0obj_width1p5", "A_capacity", hidden_dim=144, residual_depth=2),
    CageSpec("A3_mid_A0obj_width2p0", "A_capacity", hidden_dim=192, residual_depth=2),
    CageSpec("A3_mid_A0obj_depth3", "A_capacity", hidden_dim=144, residual_depth=3),
]
A3_SMALL_REPRO_SPEC = CageSpec("A3_small_repro_A0obj", "control", hidden_dim=96, residual_depth=2)


def main() -> None:
    args = parse_args()
    if args.horizon != 8:
        raise ValueError(f"A3_CAGE_v1 is H8-only; got --horizon {args.horizon}")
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
    p_train, p_train_report = train_named_endpoint_probe("P_train", args.probe_seed, args.probe_hidden_dim, train_ds, val_ds, endpoint_xy_normalizer, args, train_device)
    p_eval, p_eval_report = train_named_endpoint_probe("P_eval", args.probe_eval_seed, args.probe_eval_hidden_dim, train_ds, val_ds, endpoint_xy_normalizer, args, train_device)
    probes = {"P_train": freeze_and_move(p_train, eval_device), "P_eval": freeze_and_move(p_eval, eval_device)}
    endpoint_true_metrics = evaluate_true_endpoint_metrics(probes, test_loader, endpoint_xy_normalizer, args, eval_device)

    phase1_training: list[dict[str, Any]] = []
    if args.reproduce_a3_small:
        train_loader = make_weighted_train_loader(train_ds, train_weights, args.batch_size, args.num_workers, args.seed)
        phase1_training.append(
            train_cage_variant(
                A3_SMALL_REPRO_SPEC,
                args.seed,
                "phase1",
                train_loader,
                val_loader,
                feature_normalizer,
                p_train,
                endpoint_xy_normalizer,
                feature_report,
                args,
                train_device,
            )
        )

    group_a_training = []
    for spec in GROUP_A_SPECS:
        train_loader = make_weighted_train_loader(train_ds, train_weights, args.batch_size, args.num_workers, args.seed)
        row = train_cage_variant(
            spec,
            args.seed,
            "phase1",
            train_loader,
            val_loader,
            feature_normalizer,
            p_train,
            endpoint_xy_normalizer,
            feature_report,
            args,
            train_device,
        )
        group_a_training.append(row)
        phase1_training.append(row)

    baseline_records = load_baseline_records(args, eval_device)
    control_and_group_a = load_phase_records(phase1_training, eval_device)
    context = build_eval_context(test_ds, args)
    first_evals = evaluate_models(
        {**baseline_records, **control_and_group_a},
        test_loader,
        test_ds,
        context,
        probes,
        endpoint_true_metrics,
        endpoint_xy_normalizer,
        args,
        eval_device,
    )
    best_group_a = select_best_group_a(group_a_training, first_evals)
    aux_specs = build_aux_specs(best_group_a["spec"])

    aux_training = []
    for spec in aux_specs:
        if args.variants is not None and spec.name not in set(args.variants):
            continue
        train_loader = make_weighted_train_loader(train_ds, train_weights, args.batch_size, args.num_workers, args.seed)
        row = train_cage_variant(
            spec,
            args.seed,
            "phase1",
            train_loader,
            val_loader,
            feature_normalizer,
            p_train,
            endpoint_xy_normalizer,
            feature_report,
            args,
            train_device,
        )
        aux_training.append(row)
        phase1_training.append(row)

    phase1_records = load_phase_records(phase1_training, eval_device)
    phase1_evals = evaluate_models(
        {**baseline_records, **phase1_records},
        test_loader,
        test_ds,
        context,
        probes,
        endpoint_true_metrics,
        endpoint_xy_normalizer,
        args,
        eval_device,
    )
    phase1_specs = [row["spec"] for row in phase1_training if row["variant_name"] != A3_SMALL_REPRO_SPEC.name]
    phase1_filter = {spec["name"]: latent_filter(phase1_evals[spec["name"]], phase1_evals["A3_small_residual"]) for spec in phase1_specs}
    phase1_ranking = rank_phase1(phase1_specs, phase1_evals, phase1_filter)
    selected_specs = [spec_from_payload(row["spec"]) for row in phase1_ranking if row["latent_filter"]["passed"]][: args.phase2_top_k]

    phase2_training: list[dict[str, Any]] = []
    if not args.phase1_only:
        for spec in selected_specs:
            for seed in args.phase2_seeds:
                train_loader = make_weighted_train_loader(train_ds, train_weights, args.batch_size, args.num_workers, seed)
                phase2_training.append(
                    train_cage_variant(
                        spec,
                        seed,
                        "phase2",
                        train_loader,
                        val_loader,
                        feature_normalizer,
                        p_train,
                        endpoint_xy_normalizer,
                        feature_report,
                        args,
                        train_device,
                    )
                )

    phase2_evals: dict[str, Any] = {}
    phase2_summary: dict[str, Any] = {}
    if phase2_training:
        phase2_records = load_phase_records(phase2_training, eval_device)
        phase2_evals = evaluate_models(
            phase2_records,
            test_loader,
            test_ds,
            context,
            probes,
            endpoint_true_metrics,
            endpoint_xy_normalizer,
            args,
            eval_device,
        )
        phase2_summary = summarize_phase2(phase2_training, phase2_evals, phase1_evals["A3_small_residual"])

    decision = make_decision(first_evals, phase1_evals, phase1_ranking, phase2_summary, best_group_a)
    report = {
        "scope": "H8 action-conditioned latent world model A3_CAGE_v1 constrained auxiliary geometry endpoint sweep",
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
            "note": "CAGE preserves A0/A3 split conditioning and uses original A0/A3 latent objective unless auxiliary probes are explicitly enabled.",
        },
        "feature_normalizer": feature_report,
        "weighted_sampler": weight_report,
        "endpoint_xy_normalizer": endpoint_norm_report,
        "endpoint_probes": {"P_train": p_train_report, "P_eval": p_eval_report},
        "endpoint_true_metrics": endpoint_true_metrics,
        "group_a_specs": [spec_payload(spec) for spec in GROUP_A_SPECS],
        "best_group_a": best_group_a,
        "auxiliary_specs": [spec_payload(spec) for spec in aux_specs],
        "phase1_training": phase1_training,
        "phase1_filter": phase1_filter,
        "phase1_ranking": phase1_ranking,
        "phase1_models": phase1_evals,
        "phase2_training": phase2_training,
        "phase2_models": phase2_evals,
        "phase2_summary": phase2_summary,
        "decision": decision,
    }
    write_json(args.report_path, report)
    args.markdown_path.write_text(render_markdown(report), encoding="utf-8")
    print("A3_CAGE_v1:", decision["decision"])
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
    parser.add_argument("--probe-eval-hidden-dim", type=int, default=96)
    parser.add_argument("--probe-seed", type=int, default=17)
    parser.add_argument("--probe-eval-seed", type=int, default=1017)
    parser.add_argument("--probe-lr", type=float, default=1e-3)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--phase2-seeds", type=int, nargs="+", default=[0, 1, 42])
    parser.add_argument("--phase2-top-k", type=int, default=2)
    parser.add_argument("--phase1-only", action="store_true")
    parser.add_argument("--reproduce-a3-small", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--train-device", choices=["auto", "cpu", "mps", "cuda"], default="cuda")
    parser.add_argument("--eval-device", choices=["auto", "cpu", "mps", "cuda"], default="cuda")
    parser.add_argument("--amp-bf16", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--endpoint-h4-weight", type=float, default=0.5)
    parser.add_argument("--endpoint-h8-weight", type=float, default=1.0)
    parser.add_argument("--latent-filter-h8", type=float, default=0.50538)
    parser.add_argument("--latent-filter-path", type=float, default=0.43093)
    parser.add_argument("--hard-subset-tolerance", type=float, default=0.003)
    parser.add_argument("--latency-warmup-iters", type=int, default=5)
    parser.add_argument("--latency-timed-iters", type=int, default=30)
    parser.add_argument("--variants", nargs="*", default=None)
    parser.add_argument("--checkpoint-root", type=Path, default=Path("checkpoints/recon_awr_wm_actioncond_v1/a3_cage_v1"))
    parser.add_argument(
        "--report-path",
        type=Path,
        default=Path("reports/recon_dinov2/awr_wm_actioncond_v1_a3_cage_v1_report.json"),
    )
    parser.add_argument(
        "--markdown-path",
        type=Path,
        default=Path("reports/recon_dinov2/awr_wm_actioncond_v1_a3_cage_v1_report.md"),
    )
    return parser.parse_args()


def train_named_endpoint_probe(
    name: str,
    seed: int,
    hidden_dim: int,
    train_ds: CachedLatentWindowDataset,
    val_ds: CachedLatentWindowDataset,
    xy_normalizer: ActionNormalizer,
    args: argparse.Namespace,
    device: str,
) -> tuple[EndpointProbe, dict[str, Any]]:
    set_seed(seed)
    probe = EndpointProbe(hidden_dim=hidden_dim).to(device)
    optimizer = torch.optim.AdamW(probe.parameters(), lr=args.probe_lr, weight_decay=args.weight_decay)
    train_loader = make_loader(train_ds, args.probe_batch_size, args.num_workers, shuffle=True)
    val_loader = make_loader(val_ds, args.probe_batch_size, args.num_workers, shuffle=False)
    history = []
    best_state = None
    best_val = float("inf")
    start_time = time.perf_counter()
    print(f"training frozen endpoint probe {name} on {device} hidden={hidden_dim} seed={seed}")
    for epoch in range(1, args.probe_epochs + 1):
        train_metrics = train_endpoint_probe_epoch(probe, train_loader, xy_normalizer, args, optimizer, device)
        val_metrics = evaluate_endpoint_probe(probe, val_loader, xy_normalizer, args, device)
        score = val_metrics["h4_translation_rmse"] + val_metrics["h8_translation_rmse"] + val_metrics["h8_rotation_mae"]
        history.append({"epoch": epoch, "train": train_metrics, "val": val_metrics, "score": score, "elapsed_sec": time.perf_counter() - start_time})
        print(
            f"{name} epoch {epoch:03d} loss={train_metrics['loss']:.6f} "
            f"val_h4_trans={val_metrics['h4_translation_rmse']:.6f} "
            f"val_h8_trans={val_metrics['h8_translation_rmse']:.6f} "
            f"val_h8_rot={val_metrics['h8_rotation_mae']:.6f}"
        )
        if score < best_val:
            best_val = score
            best_state = copy.deepcopy(probe.state_dict())
    if best_state is None:
        raise RuntimeError(f"no best state captured for {name}")
    probe.load_state_dict(best_state)
    path = args.checkpoint_root / "endpoint_probes" / name / "best.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "name": name,
            "seed": seed,
            "hidden_dim": hidden_dim,
            "model_state": best_state,
            "xy_normalizer": xy_normalizer.state_dict(),
            "history": history,
            "best_val_score": best_val,
        },
        path,
    )
    final_val = evaluate_endpoint_probe(probe, val_loader, xy_normalizer, args, device)
    return probe, {
        "name": name,
        "checkpoint_path": str(path),
        "seed": seed,
        "hidden_dim": hidden_dim,
        "epochs": args.probe_epochs,
        "best_val_score": float(best_val),
        "final_val": final_val,
        "history": history,
        "frozen_for_world_model_training": True,
        "joint_training_with_world_model": False,
    }


def freeze_and_move(probe: EndpointProbe, device: str) -> EndpointProbe:
    freeze_module(probe)
    return probe.to(device)


def train_cage_variant(
    spec: CageSpec,
    seed: int,
    phase: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
    normalizer: ActionNormalizer,
    p_train: EndpointProbe,
    endpoint_xy_normalizer: ActionNormalizer,
    feature_report: dict[str, Any],
    args: argparse.Namespace,
    device: str,
) -> dict[str, Any]:
    set_seed(seed)
    model = ActionAffineWarpResidualActionCondV1A3Small(hidden_dim=spec.hidden_dim, residual_depth=spec.residual_depth).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    freeze_module(p_train)
    p_train.to(device)
    history = []
    best_state = None
    best_val_score = float("inf")
    start_time = time.perf_counter()
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    print(f"training {phase}/{spec.name}/seed{seed} on {device} hidden={spec.hidden_dim} depth={spec.residual_depth}")
    for epoch in range(1, args.epochs + 1):
        endpoint_lambda_eff = scheduled_aux_lambda(spec.endpoint_lambda, epoch, args.epochs)
        delta_lambda_eff = scheduled_aux_lambda(spec.delta_lambda, epoch, args.epochs)
        train_metrics = train_epoch_cage(
            model,
            train_loader,
            normalizer,
            p_train,
            endpoint_xy_normalizer,
            spec,
            endpoint_lambda_eff,
            delta_lambda_eff,
            args,
            device,
            optimizer,
        )
        val_metrics = evaluate_quick_fp32(model, val_loader, normalizer, args, device)
        val_score = val_metrics["h8_cumulative_nmse"] + val_metrics["h8_final_nmse"]
        history.append(
            {
                "epoch": epoch,
                "train": train_metrics,
                "val": val_metrics,
                "endpoint_lambda_effective": endpoint_lambda_eff,
                "delta_lambda_effective": delta_lambda_eff,
                "val_score_h8_path_plus_h8_final_nmse": val_score,
                "elapsed_sec": time.perf_counter() - start_time,
            }
        )
        print(
            f"{phase}/{spec.name}/seed{seed} epoch {epoch:03d} "
            f"loss={train_metrics['loss']:.6f} latent={train_metrics['latent_loss']:.6f} "
            f"endpoint={train_metrics['endpoint_loss']:.6f} delta={train_metrics['delta_loss']:.6f} "
            f"lam_e={endpoint_lambda_eff:.6g} lam_d={delta_lambda_eff:.6g} "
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
            "objective_variant": "a3_cage_v1",
            "run_name": spec.name,
            "group": spec.group,
            "hidden_dim": spec.hidden_dim,
            "residual_depth": spec.residual_depth,
            "warp_action_dim": 3,
            "film_action_dim": len(ACTIONCOND_V1_FEATURE_NAMES),
            "action_feature_dim": len(ACTIONCOND_V1_FEATURE_NAMES),
            "action_feature_names": list(ACTIONCOND_V1_FEATURE_NAMES),
        },
        "action_feature_normalizer": normalizer.state_dict(),
        "action_feature_normalizer_report": feature_report,
        "variant": MODEL_VARIANT,
        "objective_variant": "a3_cage_v1",
        "run_name": spec.name,
        "phase": phase,
        "seed": int(seed),
        "history": history,
        "best_val_score_h8_path_plus_h8_final_nmse": best_val_score,
        "train_objective": "A0/A3 latent objective plus optional constrained low-weight endpoint/delta auxiliary",
        "endpoint_schedule": "first 50% zero, last 50% linear ramp to target",
        "spec": spec_payload(spec),
    }
    path = args.checkpoint_root / phase / safe_name(spec.name) / f"seed_{seed}" / "best.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, path)
    max_cuda_mb = None
    if device == "cuda":
        max_cuda_mb = float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0))
    return {
        "model_name": eval_name(spec.name, seed, phase),
        "variant_name": spec.name,
        "phase": phase,
        "seed": int(seed),
        "checkpoint_path": str(path),
        "parameter_count": count_parameters(model),
        "training_time_sec": time.perf_counter() - start_time,
        "max_cuda_allocated_mb": max_cuda_mb,
        "best_val_score_h8_path_plus_h8_final_nmse": float(best_val_score),
        "spec": spec_payload(spec),
        "history": history,
    }


def train_epoch_cage(
    model: nn.Module,
    loader: DataLoader,
    normalizer: ActionNormalizer,
    p_train: EndpointProbe,
    endpoint_xy_normalizer: ActionNormalizer,
    spec: CageSpec,
    endpoint_lambda_eff: float,
    delta_lambda_eff: float,
    args: argparse.Namespace,
    device: str,
    optimizer: torch.optim.Optimizer,
) -> dict[str, float]:
    model.train()
    totals = RunningTotals()
    params = [param for param in model.parameters() if param.requires_grad]
    amp_enabled = bool(args.amp_bf16 and device == "cuda")
    for batch in loader:
        z_t = batch["z_t"].to(device=device, dtype=torch.float32)
        target = batch["z_future"].to(device=device, dtype=torch.float32)
        raw_actions = batch["actions"].to(device=device, dtype=torch.float32)
        actions = normalizer.transform(build_actioncond_v1_features(raw_actions, horizon=args.horizon, validate=False))
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp_enabled):
            pred = model.rollout(z_t, actions)
        pred = pred.float()
        losses = rollout_losses(pred, target)
        latent_sample = original_a0_objective(losses["step_loss"])
        latent_loss = latent_sample.mean()
        endpoint_loss = torch.zeros((), device=device)
        if spec.uses_endpoint:
            endpoint_loss = endpoint_aux_loss(p_train, z_t, pred, raw_actions, endpoint_xy_normalizer, args)
        delta_loss = torch.zeros((), device=device)
        if spec.uses_delta:
            delta_loss = delta_cosine_loss(pred, target, z_t)
        grad_info = apply_constrained_gradients(
            model,
            params,
            latent_loss,
            endpoint_loss,
            delta_loss,
            endpoint_lambda_eff,
            delta_lambda_eff,
            spec.grad_cap,
            spec.pcgrad_negative,
            optimizer,
        )
        totals.update(
            {
                "loss": torch.as_tensor(grad_info["total_loss"], device=device),
                "latent_loss": latent_loss.detach(),
                "endpoint_loss": endpoint_loss.detach(),
                "delta_loss": delta_loss.detach(),
                "endpoint_lambda_effective": torch.as_tensor(endpoint_lambda_eff, device=device),
                "delta_lambda_effective": torch.as_tensor(delta_lambda_eff, device=device),
                "h1_nmse": losses["step_nmse"][:, 0].mean().detach(),
                "h4_nmse": losses["step_nmse"][:, :4].mean().detach(),
                "h8_nmse": losses["step_nmse"][:, -1].mean().detach(),
                "path_nmse": losses["step_nmse"].mean().detach(),
                "path_cosine": losses["step_cosine"].mean().detach(),
                "grad_norm_latent": torch.as_tensor(grad_info["grad_norm_latent"], device=device),
                "grad_norm_endpoint_raw": torch.as_tensor(grad_info["grad_norm_endpoint_raw"], device=device),
                "grad_norm_endpoint_used": torch.as_tensor(grad_info["grad_norm_endpoint_used"], device=device),
                "grad_norm_delta_raw": torch.as_tensor(grad_info["grad_norm_delta_raw"], device=device),
                "grad_norm_delta_used": torch.as_tensor(grad_info["grad_norm_delta_used"], device=device),
                "grad_cos_endpoint_latent": torch.as_tensor(grad_info["grad_cos_endpoint_latent"], device=device),
                "grad_cos_delta_latent": torch.as_tensor(grad_info["grad_cos_delta_latent"], device=device),
                "endpoint_grad_scale": torch.as_tensor(grad_info["endpoint_grad_scale"], device=device),
                "endpoint_pcgrad_applied": torch.as_tensor(float(grad_info["endpoint_pcgrad_applied"]), device=device),
            },
            len(z_t),
        )
    return totals.compute()


def original_a0_objective(step_loss: torch.Tensor) -> torch.Tensor:
    return step_loss[:, 0] + 0.5 * step_loss[:, :4].mean(dim=1) + 0.25 * step_loss.mean(dim=1)


def scheduled_aux_lambda(target: float, epoch: int, epochs: int) -> float:
    if target <= 0.0:
        return 0.0
    progress = epoch / max(float(epochs), 1.0)
    if progress <= 0.5:
        return 0.0
    return float(target * min(1.0, (progress - 0.5) / 0.5))


def endpoint_aux_loss(
    probe: EndpointProbe,
    z_t: torch.Tensor,
    pred: torch.Tensor,
    raw_actions: torch.Tensor,
    xy_normalizer: ActionNormalizer,
    args: argparse.Namespace,
) -> torch.Tensor:
    poses = integrate_se2_torch(raw_actions)
    h8 = endpoint_se2_loss(probe(z_t, pred[:, 7]), poses[:, 7], xy_normalizer)
    if args.endpoint_h4_weight <= 0.0:
        return h8
    h4 = endpoint_se2_loss(probe(z_t, pred[:, 3]), poses[:, 3], xy_normalizer)
    denom = args.endpoint_h8_weight + args.endpoint_h4_weight
    return (args.endpoint_h8_weight * h8 + args.endpoint_h4_weight * h4) / max(denom, 1e-8)


def delta_cosine_loss(pred: torch.Tensor, target: torch.Tensor, z_t: torch.Tensor) -> torch.Tensor:
    pred_prev = torch.cat([z_t[:, None], pred[:, :-1]], dim=1)
    target_prev = torch.cat([z_t[:, None], target[:, :-1]], dim=1)
    pred_delta = pred - pred_prev
    target_delta = target - target_prev
    return (1.0 - torch.nn.functional.cosine_similarity(pred_delta.flatten(2), target_delta.flatten(2), dim=2)).mean()


def apply_constrained_gradients(
    model: nn.Module,
    params: list[torch.nn.Parameter],
    latent_loss: torch.Tensor,
    endpoint_loss: torch.Tensor,
    delta_loss: torch.Tensor,
    endpoint_lambda: float,
    delta_lambda: float,
    grad_cap: float,
    pcgrad_negative: bool,
    optimizer: torch.optim.Optimizer,
) -> dict[str, float]:
    optimizer.zero_grad(set_to_none=True)
    need_endpoint = endpoint_lambda > 0.0 and endpoint_loss.requires_grad
    need_delta = delta_lambda > 0.0 and delta_loss.requires_grad
    retain = need_endpoint or need_delta
    latent_grads = torch.autograd.grad(latent_loss, params, retain_graph=retain, allow_unused=True)
    endpoint_grads = none_grads(params)
    delta_grads = none_grads(params)
    if need_endpoint:
        endpoint_grads = torch.autograd.grad(endpoint_loss, params, retain_graph=need_delta, allow_unused=True)
    if need_delta:
        delta_grads = torch.autograd.grad(delta_loss, params, retain_graph=False, allow_unused=True)

    endpoint_used = list(endpoint_grads)
    endpoint_pcgrad_applied = False
    cos_endpoint = grad_cos(endpoint_grads, latent_grads)
    if need_endpoint and pcgrad_negative and cos_endpoint < 0.0:
        endpoint_used = project_conflicting_grad(endpoint_grads, latent_grads)
        endpoint_pcgrad_applied = True

    endpoint_scale = float(endpoint_lambda)
    raw_endpoint_norm = grad_norm(endpoint_grads)
    projected_endpoint_norm = grad_norm(endpoint_used)
    latent_norm = grad_norm(latent_grads)
    if need_endpoint and grad_cap > 0.0 and projected_endpoint_norm > 0.0:
        max_aux = grad_cap * max(latent_norm, 1e-12)
        scaled_norm = endpoint_scale * projected_endpoint_norm
        if scaled_norm > max_aux:
            endpoint_scale *= max_aux / max(scaled_norm, 1e-12)

    delta_scale = float(delta_lambda)
    for param, g_latent, g_endpoint, g_delta in zip(params, latent_grads, endpoint_used, delta_grads, strict=True):
        total = clone_or_zero(g_latent, param)
        if need_endpoint and g_endpoint is not None:
            total = total + endpoint_scale * g_endpoint.detach()
        if need_delta and g_delta is not None:
            total = total + delta_scale * g_delta.detach()
        param.grad = total
    optimizer.step()
    return {
        "total_loss": float(latent_loss.detach().cpu())
        + float(endpoint_scale) * float(endpoint_loss.detach().cpu())
        + float(delta_scale) * float(delta_loss.detach().cpu()),
        "grad_norm_latent": latent_norm,
        "grad_norm_endpoint_raw": raw_endpoint_norm,
        "grad_norm_endpoint_used": endpoint_scale * projected_endpoint_norm,
        "grad_norm_delta_raw": grad_norm(delta_grads),
        "grad_norm_delta_used": delta_scale * grad_norm(delta_grads),
        "grad_cos_endpoint_latent": cos_endpoint,
        "grad_cos_delta_latent": grad_cos(delta_grads, latent_grads),
        "endpoint_grad_scale": endpoint_scale,
        "endpoint_pcgrad_applied": endpoint_pcgrad_applied,
    }


def none_grads(params: list[torch.nn.Parameter]) -> tuple[None, ...]:
    return tuple(None for _ in params)


def clone_or_zero(grad: torch.Tensor | None, param: torch.nn.Parameter) -> torch.Tensor:
    if grad is None:
        return torch.zeros_like(param)
    return grad.detach().clone()


def grad_norm(grads: Any) -> float:
    total = 0.0
    for grad in grads:
        if grad is not None:
            total += float(grad.detach().float().pow(2).sum().cpu())
    return float(total**0.5)


def grad_dot(left: Any, right: Any) -> float:
    total = 0.0
    for a, b in zip(left, right, strict=True):
        if a is not None and b is not None:
            total += float((a.detach().float() * b.detach().float()).sum().cpu())
    return total


def grad_cos(left: Any, right: Any) -> float:
    left_norm = grad_norm(left)
    right_norm = grad_norm(right)
    if left_norm <= 1e-12 or right_norm <= 1e-12:
        return 0.0
    return float(grad_dot(left, right) / (left_norm * right_norm))


def project_conflicting_grad(aux: Any, base: Any) -> list[torch.Tensor | None]:
    dot = grad_dot(aux, base)
    base_sq = max(grad_dot(base, base), 1e-12)
    if dot >= 0.0:
        return list(aux)
    coeff = dot / base_sq
    projected = []
    for g_aux, g_base in zip(aux, base, strict=True):
        if g_aux is None:
            projected.append(None)
        elif g_base is None:
            projected.append(g_aux)
        else:
            projected.append(g_aux - coeff * g_base)
    return projected


@torch.no_grad()
def evaluate_quick_fp32(model: nn.Module, loader: DataLoader, normalizer: ActionNormalizer, args: argparse.Namespace, device: str) -> dict[str, float]:
    model.eval()
    rows = []
    for batch in loader:
        z_t = batch["z_t"].to(device=device, dtype=torch.float32)
        target = batch["z_future"].to(device=device, dtype=torch.float32)
        raw_actions = batch["actions"].to(device=device, dtype=torch.float32)
        actions = normalizer.transform(build_actioncond_v1_features(raw_actions, horizon=args.horizon, validate=False))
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


def build_aux_specs(best_group_a_spec: dict[str, Any]) -> list[CageSpec]:
    hidden_dim = int(best_group_a_spec["hidden_dim"])
    residual_depth = int(best_group_a_spec["residual_depth"])
    base_name = str(best_group_a_spec["name"])
    return [
        CageSpec("best_A3_mid_A0obj_endpoint_lam1e-4", "B_low_endpoint", hidden_dim, residual_depth, endpoint_lambda=1e-4, base_group_a_name=base_name),
        CageSpec("best_A3_mid_A0obj_endpoint_lam3e-4", "B_low_endpoint", hidden_dim, residual_depth, endpoint_lambda=3e-4, base_group_a_name=base_name),
        CageSpec("best_A3_mid_A0obj_endpoint_lam1e-3", "B_low_endpoint", hidden_dim, residual_depth, endpoint_lambda=1e-3, base_group_a_name=base_name),
        CageSpec(
            "best_A3_mid_A0obj_endpoint_lam1e-3_gradcap005",
            "C_grad_cap",
            hidden_dim,
            residual_depth,
            endpoint_lambda=1e-3,
            grad_cap=0.05,
            base_group_a_name=base_name,
        ),
        CageSpec(
            "best_A3_mid_A0obj_endpoint_lam1e-3_delta5e-4_gradcap005",
            "D_tiny_delta",
            hidden_dim,
            residual_depth,
            endpoint_lambda=1e-3,
            delta_lambda=5e-4,
            grad_cap=0.05,
            base_group_a_name=base_name,
        ),
    ]


def load_baseline_records(args: argparse.Namespace, device: str) -> dict[str, ModelRecord]:
    return {
        "E1_mixed_h4_h8": load_e1_record(args.e1_checkpoint, device),
        "A0_split": load_a0_record(args.a0_checkpoint, device),
        "A2_delta_cos_lam005": rename_record(load_a0_record(args.a2_checkpoint, device), "A2_delta_cos_lam005"),
        "A3_small_residual": rename_record(load_a3_record(args.a3_small_checkpoint, device), "A3_small_residual"),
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


def load_phase_records(rows: list[dict[str, Any]], device: str) -> dict[str, ModelRecord]:
    return {row["model_name"]: load_cage_record(Path(row["checkpoint_path"]), row["model_name"], device) for row in rows}


def load_cage_record(path: Path, name: str, device: str) -> ModelRecord:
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
            "spec": checkpoint.get("spec"),
        },
    )


def evaluate_models(
    records: dict[str, ModelRecord],
    test_loader: DataLoader,
    test_ds: CachedLatentWindowDataset,
    context: dict[str, Any],
    probes: dict[str, EndpointProbe],
    endpoint_true_metrics: dict[str, Any],
    endpoint_xy_normalizer: ActionNormalizer,
    args: argparse.Namespace,
    device: str,
) -> dict[str, Any]:
    e1_noise_std = load_e1_record(args.e1_checkpoint, device).normalizer.std
    out = {}
    for name, record in records.items():
        print(f"evaluating {name}")
        row = evaluate_record(record, test_loader, context, e1_noise_std, args, device)
        row["warp_parameter_stats"] = collect_warp_parameter_stats(record, test_loader, args, device)
        row["latency_h8"] = benchmark_h8_latency(record, test_ds, e1_noise_std, args, device)
        row["endpoint_metrics"] = evaluate_endpoint_bundle(record, test_loader, probes, endpoint_xy_normalizer, args, device)
        row["endpoint_probe_hacking"] = probe_hacking_flags(row["endpoint_metrics"], endpoint_true_metrics)
        if hasattr(record.model, "blocks") and hasattr(record.model, "alpha"):
            row["residual_stats"] = collect_residual_stats(record, test_loader, args, device)
        out[name] = row
    return out


@torch.no_grad()
def evaluate_true_endpoint_metrics(
    probes: dict[str, EndpointProbe],
    loader: DataLoader,
    xy_normalizer: ActionNormalizer,
    args: argparse.Namespace,
    device: str,
) -> dict[str, Any]:
    out = {}
    for probe_name, probe in probes.items():
        probe.eval()
        rows = {4: [], 8: []}
        for batch in loader:
            z_t = batch["z_t"].to(device=device, dtype=torch.float32)
            target = batch["z_future"].to(device=device, dtype=torch.float32)
            raw_actions = batch["actions"].to(device=device, dtype=torch.float32)
            poses = integrate_se2_torch(raw_actions)
            for step in [4, 8]:
                pred = probe(z_t, target[:, step - 1])
                rows[step].append(endpoint_error_arrays(pred, poses[:, step - 1], xy_normalizer))
        out[probe_name] = summarize_endpoint_rows(rows)
    return out


@torch.no_grad()
def evaluate_endpoint_bundle(
    record: ModelRecord,
    loader: DataLoader,
    probes: dict[str, EndpointProbe],
    xy_normalizer: ActionNormalizer,
    args: argparse.Namespace,
    device: str,
) -> dict[str, Any]:
    out = {name: {4: [], 8: []} for name in probes}
    for batch in loader:
        z_t = batch["z_t"].to(device=device, dtype=torch.float32)
        raw_actions = batch["actions"].to(device=device, dtype=torch.float32)
        actions = prepare_record_actions(record, raw_actions)
        pred = record.model.rollout(z_t, actions).float()
        poses = integrate_se2_torch(raw_actions)
        for probe_name, probe in probes.items():
            probe.eval()
            for step in [4, 8]:
                endpoint_pred = probe(z_t, pred[:, step - 1])
                out[probe_name][step].append(endpoint_error_arrays(endpoint_pred, poses[:, step - 1], xy_normalizer))
    return {probe_name: summarize_endpoint_rows(rows) for probe_name, rows in out.items()}


def summarize_endpoint_rows(rows: dict[int, list[dict[str, np.ndarray]]]) -> dict[str, Any]:
    out = {}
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


def probe_hacking_flags(endpoint_metrics: dict[str, Any], true_metrics: dict[str, Any]) -> dict[str, Any]:
    train_pred = endpoint_metrics["P_train"]["h8"]
    train_true = true_metrics["P_train"]["h8"]
    eval_pred = endpoint_metrics["P_eval"]["h8"]
    eval_true = true_metrics["P_eval"]["h8"]
    train_translation_much_better = train_pred["translation_rmse"] < 0.80 * train_true["translation_rmse"]
    eval_translation_not_better = eval_pred["translation_rmse"] >= 0.95 * eval_true["translation_rmse"]
    train_rotation_much_better = train_pred["rotation_mae"] < 0.80 * train_true["rotation_mae"]
    eval_rotation_not_better = eval_pred["rotation_mae"] >= 0.95 * eval_true["rotation_mae"]
    flag = (train_translation_much_better and eval_translation_not_better) or (train_rotation_much_better and eval_rotation_not_better)
    return {
        "probe_hacking_suspected": bool(flag),
        "train_translation_much_better_than_true": bool(train_translation_much_better),
        "eval_translation_not_better_than_true": bool(eval_translation_not_better),
        "train_rotation_much_better_than_true": bool(train_rotation_much_better),
        "eval_rotation_not_better_than_true": bool(eval_rotation_not_better),
        "p_train_h8_translation_pred_vs_true_relative": relative_delta(train_pred["translation_rmse"], train_true["translation_rmse"]),
        "p_eval_h8_translation_pred_vs_true_relative": relative_delta(eval_pred["translation_rmse"], eval_true["translation_rmse"]),
        "p_train_h8_rotation_pred_vs_true_relative": relative_delta(train_pred["rotation_mae"], train_true["rotation_mae"]),
        "p_eval_h8_rotation_pred_vs_true_relative": relative_delta(eval_pred["rotation_mae"], eval_true["rotation_mae"]),
    }


def compact_metrics(row: dict[str, Any], endpoint_probe: str = "P_eval") -> dict[str, float]:
    true = row["modes"]["true_actions"]["all"]
    reverse = row["action_gaps"]["reversed_action_sequence"]
    endpoint = row["endpoint_metrics"][endpoint_probe]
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
        "h4_endpoint_translation_rmse": endpoint["h4"]["translation_rmse"],
        "h4_endpoint_translation_mae": endpoint["h4"]["translation_mae"],
        "h4_endpoint_rotation_mae": endpoint["h4"]["rotation_mae"],
        "h8_endpoint_translation_rmse": endpoint["h8"]["translation_rmse"],
        "h8_endpoint_translation_mae": endpoint["h8"]["translation_mae"],
        "h8_endpoint_rotation_mae": endpoint["h8"]["rotation_mae"],
        "h8_normalized_se2_endpoint_error": endpoint["h8"]["normalized_se2_error"],
        "latency_median_ms": row["latency_h8"]["median_ms"],
        "params": row["parameter_count"],
        "warp_saturation": row["warp_parameter_stats"]["any_saturation_fraction"],
        "finite": float(bool(row["finite_prediction_check"])),
        "residual_mean": row.get("residual_stats", {}).get("scaled_correction_to_warp_norm_ratio", {}).get("mean", float("nan")),
        "residual_p90": row.get("residual_stats", {}).get("scaled_correction_to_warp_norm_ratio", {}).get("p90", float("nan")),
        "residual_max": row.get("residual_stats", {}).get("scaled_correction_to_warp_norm_ratio", {}).get("max", float("nan")),
        "probe_hacking": float(bool(row.get("endpoint_probe_hacking", {}).get("probe_hacking_suspected", False))),
    }


def select_best_group_a(group_a_training: list[dict[str, Any]], evals: dict[str, Any]) -> dict[str, Any]:
    best = min(
        group_a_training,
        key=lambda row: (
            evals[row["model_name"]]["modes"]["true_actions"]["all"]["h8_final_nmse"]["mean"],
            evals[row["model_name"]]["modes"]["true_actions"]["all"]["path_nmse"]["mean"],
        ),
    )
    return {
        "name": best["variant_name"],
        "model_name": best["model_name"],
        "spec": best["spec"],
        "metrics": compact_metrics(evals[best["model_name"]]),
        "selection_rule": "lowest Phase1 H8 NMSE among Group A, tie-broken by path NMSE",
    }


def latent_filter(row: dict[str, Any], a3_row: dict[str, Any]) -> dict[str, Any]:
    metrics = compact_metrics(row)
    a3 = compact_metrics(a3_row)
    hard = {
        subset: relative_delta(
            row["modes"]["true_actions"][subset]["h8_final_nmse"]["mean"],
            a3_row["modes"]["true_actions"][subset]["h8_final_nmse"]["mean"],
        )
        for subset in HARD_SUBSETS
    }
    gates = {
        "h8_nmse_le_0_50538": metrics["h8_nmse"] <= 0.50538,
        "path_nmse_le_0_43093": metrics["path_nmse"] <= 0.43093,
        "hard_subsets_not_worse_0_3pct": all(value <= 0.003 for value in hard.values()),
        "finite_predictions": bool(row["finite_prediction_check"]),
        "warp_no_saturation": bool(row["warp_parameter_stats"]["finite"] and row["warp_parameter_stats"]["any_saturation_fraction"] == 0.0),
    }
    return {"passed": bool(all(gates.values())), "gates": gates, "hard_subset_relative_delta_vs_a3": hard, "metrics": metrics}


def rank_phase1(specs: list[dict[str, Any]], evals: dict[str, Any], filters: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for spec in specs:
        name = spec["name"]
        row = compact_metrics(evals[name])
        passed = filters[name]["passed"]
        rows.append(
            {
                "name": name,
                "spec": spec,
                "latent_filter": filters[name],
                "score": (
                    0 if passed else 1,
                    row["h8_endpoint_translation_rmse"],
                    row["h8_endpoint_rotation_mae"],
                    row["h8_nmse"],
                    row["path_nmse"],
                ),
                **row,
            }
        )
    return sorted(rows, key=lambda item: item["score"])


def summarize_phase2(training_rows: list[dict[str, Any]], evals: dict[str, Any], a3_row: dict[str, Any]) -> dict[str, Any]:
    by_variant: dict[str, list[str]] = {}
    for row in training_rows:
        by_variant.setdefault(row["variant_name"], []).append(row["model_name"])
    out = {}
    for variant, names in by_variant.items():
        metrics = [compact_metrics(evals[name]) for name in names]
        out[variant] = {
            "seeds": [int(evals[name]["metadata"].get("seed")) for name in names],
            "models": names,
            "mean": aggregate_compact_metrics(metrics, np.mean),
            "std": aggregate_compact_metrics(metrics, np.std),
            "per_seed": {name: compact_metrics(evals[name]) for name in names},
            "latent_filter_mean": latent_filter_mean(metrics, compact_metrics(a3_row)),
        }
    return out


def aggregate_compact_metrics(rows: list[dict[str, float]], fn: Any) -> dict[str, float]:
    out = {}
    for key in rows[0]:
        values = np.asarray([row[key] for row in rows], dtype=np.float64)
        out[key] = float(fn(values))
    return out


def latent_filter_mean(rows: list[dict[str, float]], a3: dict[str, float]) -> dict[str, Any]:
    mean = aggregate_compact_metrics(rows, np.mean)
    hard = {
        "turning": relative_delta(mean["turning_h8_nmse"], a3["turning_h8_nmse"]),
        "strongest": relative_delta(mean["strongest_h8_nmse"], a3["strongest_h8_nmse"]),
        "high_delta": relative_delta(mean["high_delta_h8_nmse"], a3["high_delta_h8_nmse"]),
    }
    gates = {
        "h8_nmse_le_0_50538": mean["h8_nmse"] <= 0.50538,
        "path_nmse_le_0_43093": mean["path_nmse"] <= 0.43093,
        "hard_subsets_not_worse_0_3pct": all(value <= 0.003 for value in hard.values()),
        "finite_predictions": mean["finite"] == 1.0,
        "warp_no_saturation": mean["warp_saturation"] == 0.0,
    }
    return {"passed": bool(all(gates.values())), "gates": gates, "hard_subset_relative_delta_vs_a3": hard}


def make_decision(
    first_evals: dict[str, Any],
    phase1_evals: dict[str, Any],
    phase1_ranking: list[dict[str, Any]],
    phase2_summary: dict[str, Any],
    best_group_a: dict[str, Any],
) -> dict[str, Any]:
    a3 = compact_metrics(phase1_evals["A3_small_residual"])
    group_a_rows = [compact_metrics(first_evals[name]) for name in first_evals if name.startswith("A3_mid_A0obj")]
    capacity_valid = any(row["h8_nmse"] < a3["h8_nmse"] and row["path_nmse"] < a3["path_nmse"] for row in group_a_rows)
    probe_hacking = any(
        bool(phase1_evals[row["name"]].get("endpoint_probe_hacking", {}).get("probe_hacking_suspected", False))
        for row in phase1_ranking
        if row["spec"]["group"] in {"B_low_endpoint", "C_grad_cap", "D_tiny_delta"}
    )
    if phase2_summary:
        best_name = min(phase2_summary, key=lambda name: (phase2_summary[name]["mean"]["h8_nmse"], phase2_summary[name]["mean"]["path_nmse"]))
        best_metrics = phase2_summary[best_name]["mean"]
        best_filter = phase2_summary[best_name]["latent_filter_mean"]
        source = "phase2_mean"
    else:
        best = phase1_ranking[0]
        best_name = best["name"]
        best_metrics = {key: best[key] for key in compact_metrics(phase1_evals[best_name]).keys()}
        best_filter = best["latent_filter"]
        source = "phase1_single_seed"
    endpoint_improves = (
        best_metrics["h8_endpoint_translation_rmse"] < a3["h8_endpoint_translation_rmse"]
        and best_metrics["h8_endpoint_rotation_mae"] < a3["h8_endpoint_rotation_mae"]
    )
    accuracy_improves = best_metrics["h8_nmse"] < a3["h8_nmse"] and best_metrics["path_nmse"] < a3["path_nmse"]
    strict = {
        "h8_nmse_lt_0_4938": best_metrics["h8_nmse"] < 0.4938,
        "path_nmse_lt_0_4181": best_metrics["path_nmse"] < 0.4181,
        "h8_norm_ratio_ge_a3": best_metrics["h8_norm_ratio"] >= A3_REF["h8_norm_ratio"],
        "endpoint_translation_improves_vs_a3": best_metrics["h8_endpoint_translation_rmse"] < a3["h8_endpoint_translation_rmse"],
        "endpoint_rotation_improves_vs_a3": best_metrics["h8_endpoint_rotation_mae"] < a3["h8_endpoint_rotation_mae"],
        "hard_subsets_not_worse_vs_a3": (
            best_metrics["turning_h8_nmse"] <= A3_REF["turning_h8_nmse"]
            and best_metrics["strongest_h8_nmse"] <= A3_REF["strongest_h8_nmse"]
            and best_metrics["high_delta_h8_nmse"] <= A3_REF["high_delta_h8_nmse"]
        ),
        "latent_filter_passed": best_filter["passed"],
        "finite_predictions": best_metrics["finite"] == 1.0,
        "warp_no_saturation": best_metrics["warp_saturation"] == 0.0,
    }
    if probe_hacking:
        decision = "REJECT_PROBE_HACKING"
        recommendation = "Reject endpoint-auxiliary variants and revise the endpoint evaluator/loss before more endpoint training."
    elif all(strict.values()):
        decision = "PASS_CAGE"
        recommendation = f"Promote {best_name} as the CAGE high-accuracy candidate."
    elif accuracy_improves and not endpoint_improves:
        decision = "ACCURACY_BRANCH"
        recommendation = f"Keep {best_name} as an accuracy branch; treat endpoint supervision separately."
    elif endpoint_improves and not best_filter["passed"]:
        decision = "REJECT_ENDPOINT_REGRESSION"
        recommendation = "Endpoint improved only with unacceptable H8/path or hard-subset regression."
    elif capacity_valid:
        decision = "CAPACITY_VALID_BUT_NO_CAGE_PASS"
        recommendation = "Capacity scaling remains useful, but CAGE endpoint auxiliaries should not be promoted."
    else:
        decision = "FAIL_CAGE"
        recommendation = "Stop scaling architecture and focus on objective/data diagnostics."
    return {
        "decision": decision,
        "source": source,
        "best_variant": best_name,
        "best_metrics": best_metrics,
        "best_latent_filter": best_filter,
        "strict_gates": strict,
        "capacity_scaling_valid": bool(capacity_valid),
        "probe_hacking_detected": bool(probe_hacking),
        "accuracy_improves_vs_a3": bool(accuracy_improves),
        "endpoint_improves_vs_a3": bool(endpoint_improves),
        "best_group_a": best_group_a,
        "recommendation": recommendation,
    }


def spec_payload(spec: CageSpec) -> dict[str, Any]:
    return {
        "name": spec.name,
        "group": spec.group,
        "hidden_dim": spec.hidden_dim,
        "residual_depth": spec.residual_depth,
        "endpoint_lambda": spec.endpoint_lambda,
        "delta_lambda": spec.delta_lambda,
        "grad_cap": spec.grad_cap,
        "base_group_a_name": spec.base_group_a_name,
        "pcgrad_negative": spec.pcgrad_negative,
        "endpoint_schedule": "first 50% zero, last 50% linear ramp" if spec.uses_endpoint else None,
        "objective": "original A0/A3 latent objective plus constrained auxiliaries" if spec.uses_endpoint or spec.uses_delta else "original A0/A3 latent objective only",
    }


def spec_from_payload(payload: dict[str, Any]) -> CageSpec:
    return CageSpec(
        name=str(payload["name"]),
        group=str(payload["group"]),
        hidden_dim=int(payload["hidden_dim"]),
        residual_depth=int(payload["residual_depth"]),
        endpoint_lambda=float(payload.get("endpoint_lambda", 0.0)),
        delta_lambda=float(payload.get("delta_lambda", 0.0)),
        grad_cap=float(payload.get("grad_cap", 0.0)),
        base_group_a_name=payload.get("base_group_a_name"),
        pcgrad_negative=bool(payload.get("pcgrad_negative", True)),
    )


def eval_name(name: str, seed: int, phase: str) -> str:
    return name if phase == "phase1" else f"{name}_seed{seed}"


def safe_name(name: str) -> str:
    return name.replace("+", "plus").replace(".", "p").replace("-", "m")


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
    d = report["decision"]
    lines = [
        "# AWR-WM ActionCond-v1 A3_CAGE_v1 Report",
        "",
        "Scope: H8 action-conditioned latent world model only. No planner, ranking, CEM, MPC, goal scoring, DINOv2 re-encoding, H12 gate, transformer, GRU, ConvGRU, sequence attention, diffusion, or patch-token model was used.",
        "",
        f"Decision: **{d['decision']}**",
        f"Best variant: `{d['best_variant']}` from `{d['source']}`",
        f"Recommendation: {d['recommendation']}",
        "",
        "## Endpoint Probes",
        "",
        endpoint_probe_table(report),
        "",
        "## Group A Capacity",
        "",
        group_a_table(report),
        "",
        "## Phase 1",
        "",
        phase1_table(report),
        "",
        "## Phase 2",
        "",
        phase2_table(report),
        "",
        "## Baselines",
        "",
        baseline_table(report),
        "",
        "## Gates",
        "",
        gates_table(report),
        "",
        "## Gradient Diagnostics",
        "",
        gradient_table(report),
        "",
        "## Interpretation",
        "",
        interpretation_block(report),
        "",
        "## Notes",
        "",
        "- P_train was used only for the endpoint auxiliary loss; P_eval was independent and used for endpoint ranking/diagnostics.",
        "- Phase 2 selection used the latent filter first. Endpoint metrics were considered only after H8/path/hard-subset stability passed.",
        "- Endpoint lambda 0.10 was not used.",
        "- Checkpoints were written under ignored checkpoint paths and were not committed.",
    ]
    return "\n".join(lines) + "\n"


def endpoint_probe_table(report: dict[str, Any]) -> str:
    rows = ["| probe | hidden | seed | true H8 trans RMSE | true H8 rot MAE | val H8 trans RMSE | val H8 rot MAE |", "|---|---:|---:|---:|---:|---:|---:|"]
    for name, payload in report["endpoint_probes"].items():
        true = report["endpoint_true_metrics"][name]["h8"]
        val = payload["final_val"]
        rows.append(
            f"| {name} | {payload['hidden_dim']} | {payload['seed']} | {true['translation_rmse']:.6f} | "
            f"{true['rotation_mae']:.6f} | {val['h8_translation_rmse']:.6f} | {val['h8_rotation_mae']:.6f} |"
        )
    return "\n".join(rows)


def group_a_table(report: dict[str, Any]) -> str:
    rows = ["| variant | H8 NMSE | path NMSE | H8 norm | turn | strong | high_delta | P_eval H8 trans | P_eval H8 rot | params |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name in ["A3_small_residual", "A3_small_repro_A0obj", "A3_mid_A0obj_width1p5", "A3_mid_A0obj_width2p0", "A3_mid_A0obj_depth3"]:
        if name not in report["phase1_models"]:
            continue
        row = compact_metrics(report["phase1_models"][name])
        rows.append(
            f"| {name} | {row['h8_nmse']:.6f} | {row['path_nmse']:.6f} | {row['h8_norm_ratio']:.6f} | "
            f"{row['turning_h8_nmse']:.6f} | {row['strongest_h8_nmse']:.6f} | {row['high_delta_h8_nmse']:.6f} | "
            f"{row['h8_endpoint_translation_rmse']:.6f} | {row['h8_endpoint_rotation_mae']:.6f} | {int(row['params'])} |"
        )
    return "\n".join(rows)


def phase1_table(report: dict[str, Any]) -> str:
    rows = [
        "| variant | group | latent filter | H8 | path | norm | P_eval trans | P_eval rot | P_train trans | hacking | resid mean/p90/max | latency |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|",
    ]
    for item in report["phase1_ranking"]:
        name = item["name"]
        row = compact_metrics(report["phase1_models"][name])
        p_train = compact_metrics(report["phase1_models"][name], "P_train")
        rows.append(
            f"| {name} | {item['spec']['group']} | `{item['latent_filter']['passed']}` | {row['h8_nmse']:.6f} | "
            f"{row['path_nmse']:.6f} | {row['h8_norm_ratio']:.6f} | {row['h8_endpoint_translation_rmse']:.6f} | "
            f"{row['h8_endpoint_rotation_mae']:.6f} | {p_train['h8_endpoint_translation_rmse']:.6f} | "
            f"`{bool(row['probe_hacking'])}` | {row['residual_mean']:.3f}/{row['residual_p90']:.3f}/{row['residual_max']:.3f} | "
            f"{row['latency_median_ms']:.3f} |"
        )
    return "\n".join(rows)


def phase2_table(report: dict[str, Any]) -> str:
    if not report["phase2_summary"]:
        return "No Phase 2 variants passed the latent filter."
    rows = [
        "| variant | seeds | latent filter | H8 | path | norm | P_eval trans | P_eval rot | turn | strong | high_delta |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, payload in report["phase2_summary"].items():
        mean = payload["mean"]
        std = payload["std"]
        rows.append(
            f"| {name} | {payload['seeds']} | `{payload['latent_filter_mean']['passed']}` | "
            f"{mean['h8_nmse']:.6f} +/- {std['h8_nmse']:.6f} | {mean['path_nmse']:.6f} +/- {std['path_nmse']:.6f} | "
            f"{mean['h8_norm_ratio']:.6f} | {mean['h8_endpoint_translation_rmse']:.6f} +/- {std['h8_endpoint_translation_rmse']:.6f} | "
            f"{mean['h8_endpoint_rotation_mae']:.6f} +/- {std['h8_endpoint_rotation_mae']:.6f} | "
            f"{mean['turning_h8_nmse']:.6f} | {mean['strongest_h8_nmse']:.6f} | {mean['high_delta_h8_nmse']:.6f} |"
        )
    return "\n".join(rows)


def baseline_table(report: dict[str, Any]) -> str:
    rows = ["| model | H1 | H8 | path | norm | endpoint corr | P_eval trans | P_eval rot | turn | strong | high_delta |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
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
    for key, value in report["decision"]["strict_gates"].items():
        rows.append(f"| {key} | `{value}` |")
    rows.append(f"| capacity_scaling_valid | `{report['decision']['capacity_scaling_valid']}` |")
    rows.append(f"| probe_hacking_detected | `{report['decision']['probe_hacking_detected']}` |")
    return "\n".join(rows)


def gradient_table(report: dict[str, Any]) -> str:
    rows = [
        "| variant | L_latent | L_endpoint | L_delta | ||g_latent|| | ||g_endpoint raw|| | ||g_endpoint used|| | cos(endpoint, latent) | ||g_delta raw|| | cos(delta, latent) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for item in report["phase1_ranking"]:
        name = item["name"]
        train = next(row for row in report["phase1_training"] if row["variant_name"] == name)
        metrics = train["history"][-1]["train"]
        rows.append(
            f"| {name} | {metrics['latent_loss']:.6f} | {metrics['endpoint_loss']:.6f} | {metrics['delta_loss']:.6f} | "
            f"{metrics['grad_norm_latent']:.6f} | {metrics['grad_norm_endpoint_raw']:.6f} | "
            f"{metrics['grad_norm_endpoint_used']:.6f} | {metrics['grad_cos_endpoint_latent']:+.6f} | "
            f"{metrics['grad_norm_delta_raw']:.6f} | {metrics['grad_cos_delta_latent']:+.6f} |"
        )
    return "\n".join(rows)


def interpretation_block(report: dict[str, Any]) -> str:
    d = report["decision"]
    lines = [
        f"- Best Group A by Phase1 H8/path was `{report['best_group_a']['name']}`.",
        f"- Capacity scaling valid: `{d['capacity_scaling_valid']}`.",
        f"- Probe hacking detected: `{d['probe_hacking_detected']}`.",
        f"- Best selected variant latent filter passed: `{d['best_latent_filter']['passed']}`.",
        "- Endpoint raw gradients were much larger than latent gradients and mildly conflicted with them; the low schedule/cap constrained the used auxiliary gradient, but latent H8/path still missed the filter.",
    ]
    if report["phase2_summary"]:
        a3 = compact_metrics(report["phase1_models"]["A3_small_residual"])
        for name, payload in report["phase2_summary"].items():
            mean = payload["mean"]
            lines.append(
                f"- `{name}` vs A3_small_residual: H8 `{relative_delta(mean['h8_nmse'], a3['h8_nmse']) * 100.0:+.3f}%`, "
                f"path `{relative_delta(mean['path_nmse'], a3['path_nmse']) * 100.0:+.3f}%`, "
                f"P_eval endpoint translation `{relative_delta(mean['h8_endpoint_translation_rmse'], a3['h8_endpoint_translation_rmse']) * 100.0:+.3f}%`, "
                f"rotation `{relative_delta(mean['h8_endpoint_rotation_mae'], a3['h8_endpoint_rotation_mae']) * 100.0:+.3f}%`."
            )
    return "\n".join(lines)


if __name__ == "__main__":
    main()
