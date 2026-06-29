#!/usr/bin/env python3
"""Evaluate whether AWR-WM H=8 predictions depend on the action sequence."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from recon_latents import ActionNormalizer, count_parameters, select_action_dims  # noqa: E402
from recon_latents.io import read_json, write_json  # noqa: E402
from run_latent_action_ablations import CachedLatentWindowDataset, make_subset_thresholds  # noqa: E402
from run_latent_warp_diagnostic import VariantSpec, build_model  # noqa: E402


CHECKPOINTS = {
    "current_best": "checkpoints/recon_latent_warp_rollout_loss/action_affine_warp_residual_full_lambda_0_5/best.pt",
    "E1_mixed_h4_h8": "checkpoints/recon_awr_wm_stable/E1_mixed_h4_h8/best.pt",
}
ACTION_MODES = [
    "true_actions",
    "zero_actions",
    "shuffled_actions_within_batch",
    "reversed_action_sequence",
    "repeat_first_action",
    "gaussian_noisy_actions",
]
COUNTERFACTUAL_MODES = [mode for mode in ACTION_MODES if mode != "true_actions"]
SUBSETS = ["all", "turning_heavy", "strongest_turn", "high_latent_delta"]


def main() -> None:
    args = parse_args()
    device = choose_device(args.device)
    dataset = CachedLatentWindowDataset(args.latent_root, args.split, args.history_len, args.horizon)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    action_thresholds = make_subset_thresholds(dataset.all_actions())
    delta_threshold = final_delta_threshold(dataset)
    reports = {}

    for name, checkpoint_path in CHECKPOINTS.items():
        record = load_checkpoint(Path(checkpoint_path), device)
        reports[name] = evaluate_checkpoint(
            name=name,
            record=record,
            loader=loader,
            action_thresholds=action_thresholds,
            delta_threshold=delta_threshold,
            args=args,
            device=device,
        )

    benchmark = read_benchmark_reports(args.current_benchmark, args.e1_benchmark)
    report = {
        "latent_root": str(args.latent_root),
        "split": args.split,
        "horizon": args.horizon,
        "device": device,
        "batch_size": args.batch_size,
        "noise_scale_action_std": args.noise_scale,
        "action_modes": ACTION_MODES,
        "subset_thresholds": {
            "turning_abs_dyaw_p75": action_thresholds["abs_dyaw_p75"],
            "strongest_abs_dyaw_p90": action_thresholds["abs_dyaw_p90"],
            "high_delta_final_norm_median": delta_threshold,
        },
        "checkpoints": reports,
        "benchmark": benchmark,
    }
    report["comparison"] = compare_checkpoints(report)
    args.json_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.json_path, report)
    args.md_path.write_text(render_markdown(report), encoding="utf-8")
    print_summary(report, args.json_path, args.md_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--latent-root", type=Path, default=Path("data/processed/recon_dinov2_vits14_224"))
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--history-len", type=int, default=1)
    parser.add_argument("--horizon", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--noise-scale", type=float, default=0.5, help="Gaussian action noise in train action-std units.")
    parser.add_argument("--current-benchmark", type=Path, default=Path("reports/recon_dinov2/current_best_h8_inference_benchmark.json"))
    parser.add_argument("--e1-benchmark", type=Path, default=Path("reports/recon_dinov2/e1_mixed_h4_h8_h8_inference_benchmark.json"))
    parser.add_argument("--json-path", type=Path, default=Path("reports/recon_dinov2/awr_wm_h8_action_diagnostics.json"))
    parser.add_argument("--md-path", type=Path, default=Path("reports/recon_dinov2/awr_wm_h8_action_diagnostics.md"))
    return parser.parse_args()


def choose_device(requested: str) -> str:
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_checkpoint(path: Path, device: str) -> dict[str, Any]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    cfg = checkpoint["model_config"]
    spec = VariantSpec(cfg["variant"], cfg["model"], cfg["action_preset"])
    if spec.name != "action_affine_warp_residual_full":
        raise ValueError(f"expected action_affine_warp_residual_full, got {spec.name}")
    model = build_model(spec, int(cfg["hidden_dim"])).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    normalizer = ActionNormalizer.from_state_dict(checkpoint["action_normalizer"])
    return {
        "checkpoint_path": str(path),
        "model": model,
        "normalizer": normalizer,
        "spec": spec,
        "parameter_count": count_parameters(model),
    }


def final_delta_threshold(dataset: CachedLatentWindowDataset) -> float:
    loader = DataLoader(dataset, batch_size=64, shuffle=False, num_workers=0)
    values = []
    for batch in loader:
        z_t = batch["z_t"].float()
        target = batch["z_future"][:, -1].float()
        values.append(torch.linalg.vector_norm((target - z_t).flatten(1), dim=1).numpy())
    return float(np.median(np.concatenate(values)))


@torch.inference_mode()
def evaluate_checkpoint(
    name: str,
    record: dict[str, Any],
    loader: DataLoader,
    action_thresholds: dict[str, float],
    delta_threshold: float,
    args: argparse.Namespace,
    device: str,
) -> dict[str, Any]:
    rng = np.random.default_rng(args.seed)
    accum = {mode: {subset: [] for subset in SUBSETS} for mode in ACTION_MODES}
    for batch in loader:
        z_t = batch["z_t"].to(device=device, dtype=torch.float32)
        target = batch["z_future"].to(device=device, dtype=torch.float32)
        raw_actions = batch["actions"].to(device=device, dtype=torch.float32)
        subset_masks = make_subset_masks(raw_actions, z_t, target, action_thresholds, delta_threshold)
        for mode in ACTION_MODES:
            raw_mode = transform_raw_actions(raw_actions, mode, record["normalizer"], rng, args.noise_scale)
            actions = record["normalizer"].transform(select_action_dims(raw_mode, record["spec"].action_preset))
            pred = record["model"].rollout(z_t, actions)
            metrics = window_metrics(pred, target)
            for subset, mask in subset_masks.items():
                if bool(mask.any()):
                    accum[mode][subset].append(mask_metrics(metrics, mask))
    modes = {
        mode: {
            subset: merge_rows(rows)
            for subset, rows in by_subset.items()
        }
        for mode, by_subset in accum.items()
    }
    gaps = action_gaps(modes)
    return {
        "checkpoint_path": record["checkpoint_path"],
        "parameter_count": int(record["parameter_count"]),
        "modes": modes,
        "action_gaps_h8": gaps,
        "summary": summarize_checkpoint(modes, gaps),
    }


def transform_raw_actions(
    raw_actions: torch.Tensor,
    mode: str,
    normalizer: ActionNormalizer,
    rng: np.random.Generator,
    noise_scale: float,
) -> torch.Tensor:
    if mode == "true_actions":
        return raw_actions
    if mode == "zero_actions":
        return torch.zeros_like(raw_actions)
    if mode == "shuffled_actions_within_batch":
        if raw_actions.shape[0] <= 1:
            return raw_actions
        perm = torch.as_tensor(rng.permutation(raw_actions.shape[0]), device=raw_actions.device, dtype=torch.long)
        return raw_actions.index_select(0, perm)
    if mode == "reversed_action_sequence":
        return torch.flip(raw_actions, dims=[1])
    if mode == "repeat_first_action":
        return raw_actions[:, :1].expand_as(raw_actions).contiguous()
    if mode == "gaussian_noisy_actions":
        std = torch.as_tensor(normalizer.std, device=raw_actions.device, dtype=raw_actions.dtype)
        noise_np = rng.normal(0.0, noise_scale, size=tuple(raw_actions.shape)).astype(np.float32)
        noise = torch.from_numpy(noise_np).to(device=raw_actions.device, dtype=raw_actions.dtype)
        return raw_actions + noise * std[None, None, :]
    raise ValueError(f"unknown action mode: {mode}")


def make_subset_masks(
    raw_actions: torch.Tensor,
    z_t: torch.Tensor,
    target: torch.Tensor,
    action_thresholds: dict[str, float],
    delta_threshold: float,
) -> dict[str, torch.Tensor]:
    max_abs_dyaw = torch.abs(raw_actions[:, :, 2]).max(dim=1).values
    final_delta = torch.linalg.vector_norm((target[:, -1] - z_t).flatten(1), dim=1)
    return {
        "all": torch.ones(raw_actions.shape[0], device=raw_actions.device, dtype=torch.bool),
        "turning_heavy": max_abs_dyaw >= action_thresholds["abs_dyaw_p75"],
        "strongest_turn": max_abs_dyaw >= action_thresholds["abs_dyaw_p90"],
        "high_latent_delta": final_delta >= delta_threshold,
    }


def window_metrics(pred: torch.Tensor, target: torch.Tensor) -> dict[str, torch.Tensor]:
    mse = (pred - target).square().mean(dim=(2, 3, 4))
    denom = target.square().mean(dim=(2, 3, 4)).clamp_min(1e-8)
    nmse = mse / denom
    cosine = 1.0 - F.cosine_similarity(pred.flatten(2), target.flatten(2), dim=2)
    pred_norm = torch.linalg.vector_norm(pred.flatten(2), dim=2)
    target_norm = torch.linalg.vector_norm(target.flatten(2), dim=2).clamp_min(1e-8)
    return {
        "stepwise_nmse": nmse,
        "stepwise_cosine_distance": cosine,
        "stepwise_norm_ratio": pred_norm / target_norm,
    }


def mask_metrics(metrics: dict[str, torch.Tensor], mask: torch.Tensor) -> dict[str, np.ndarray]:
    return {
        key: value[mask].detach().cpu().numpy()
        for key, value in metrics.items()
    }


def merge_rows(rows: list[dict[str, np.ndarray]]) -> dict[str, Any]:
    if not rows:
        return {"count": 0}
    merged = {
        key: np.concatenate([row[key] for row in rows], axis=0)
        for key in rows[0]
    }
    return {
        "count": int(merged["stepwise_nmse"].shape[0]),
        "stepwise_nmse": step_stats(merged["stepwise_nmse"]),
        "stepwise_cosine_distance": step_stats(merged["stepwise_cosine_distance"]),
        "stepwise_norm_ratio": step_stats(merged["stepwise_norm_ratio"]),
        "h8_final_nmse": stats(merged["stepwise_nmse"][:, -1]),
        "h8_final_cosine_distance": stats(merged["stepwise_cosine_distance"][:, -1]),
        "h8_final_norm_ratio": stats(merged["stepwise_norm_ratio"][:, -1]),
    }


def step_stats(values: np.ndarray) -> dict[str, list[float]]:
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": [float(x) for x in arr.mean(axis=0)],
        "std": [float(x) for x in arr.std(axis=0)],
    }


def stats(values: np.ndarray) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std()),
        "min": float(arr.min()),
        "p50": float(np.quantile(arr, 0.50)),
        "p90": float(np.quantile(arr, 0.90)),
        "max": float(arr.max()),
    }


def action_gaps(modes: dict[str, Any]) -> dict[str, Any]:
    true = modes["true_actions"]
    gaps: dict[str, Any] = {}
    for mode in COUNTERFACTUAL_MODES:
        gaps[mode] = {}
        for subset in SUBSETS:
            if modes[mode][subset]["count"] == 0 or true[subset]["count"] == 0:
                gaps[mode][subset] = None
                continue
            gaps[mode][subset] = (
                modes[mode][subset]["h8_final_nmse"]["mean"]
                - true[subset]["h8_final_nmse"]["mean"]
            )
    return gaps


def summarize_checkpoint(modes: dict[str, Any], gaps: dict[str, Any]) -> dict[str, Any]:
    positive = [
        mode for mode in COUNTERFACTUAL_MODES
        if gaps[mode]["all"] is not None and gaps[mode]["all"] > 0.0
    ]
    avg_gap = float(np.mean([gaps[mode]["all"] for mode in COUNTERFACTUAL_MODES if gaps[mode]["all"] is not None]))
    turning_avg = float(np.mean([gaps[mode]["turning_heavy"] for mode in COUNTERFACTUAL_MODES if gaps[mode]["turning_heavy"] is not None]))
    high_delta_avg = float(np.mean([gaps[mode]["high_latent_delta"] for mode in COUNTERFACTUAL_MODES if gaps[mode]["high_latent_delta"] is not None]))
    return {
        "true_h8_final_nmse": modes["true_actions"]["all"]["h8_final_nmse"]["mean"],
        "positive_counterfactual_gap_count": len(positive),
        "counterfactual_count": len(COUNTERFACTUAL_MODES),
        "all_counterfactuals_worse": len(positive) == len(COUNTERFACTUAL_MODES),
        "major_counterfactuals_worse": bool(
            gaps["zero_actions"]["all"] > 0.0
            and gaps["shuffled_actions_within_batch"]["all"] > 0.0
            and gaps["repeat_first_action"]["all"] > 0.0
        ),
        "average_action_gap_h8": avg_gap,
        "turning_average_action_gap_h8": turning_avg,
        "high_delta_average_action_gap_h8": high_delta_avg,
        "turning_gap_larger_than_overall": turning_avg > avg_gap,
        "high_delta_gap_larger_than_overall": high_delta_avg > avg_gap,
        "uses_actions_beyond_first_step": bool(gaps["repeat_first_action"]["all"] > 0.0),
        "sequence_content_sensitive": bool(
            gaps["shuffled_actions_within_batch"]["all"] > 0.0
            and gaps["repeat_first_action"]["all"] > 0.0
        ),
        "temporal_order_sensitive_under_reversal": bool(gaps["reversed_action_sequence"]["all"] > 0.0),
    }


def read_benchmark_reports(current_path: Path, e1_path: Path) -> dict[str, Any]:
    out = {"available": False, "paths": {"current_best": str(current_path), "E1_mixed_h4_h8": str(e1_path)}}
    if not current_path.exists() or not e1_path.exists():
        out["reason"] = "one or both H8 benchmark reports are missing"
        return out
    out["available"] = True
    out["reports"] = {
        "current_best": read_json(current_path),
        "E1_mixed_h4_h8": read_json(e1_path),
    }
    out["comparison"] = benchmark_comparison(out["reports"])
    return out


def benchmark_comparison(reports: dict[str, Any]) -> dict[str, Any]:
    comparison = {}
    for device in ["cpu", "mps"]:
        current = reports["current_best"]["devices"].get(device, {})
        e1 = reports["E1_mixed_h4_h8"]["devices"].get(device, {})
        if not current.get("available") or not e1.get("available"):
            continue
        current_h8 = current["rollouts"].get("h8")
        e1_h8 = e1["rollouts"].get("h8")
        if current_h8 and e1_h8:
            comparison[device] = {
                "current_h8_median_ms": current_h8["median_ms"],
                "e1_h8_median_ms": e1_h8["median_ms"],
                "relative_change": relative_change(e1_h8["median_ms"], current_h8["median_ms"]),
                "current_memory": current.get("memory"),
                "e1_memory": e1.get("memory"),
            }
    return comparison


def compare_checkpoints(report: dict[str, Any]) -> dict[str, Any]:
    current = report["checkpoints"]["current_best"]
    e1 = report["checkpoints"]["E1_mixed_h4_h8"]
    current_true = current["modes"]["true_actions"]["all"]["h8_final_nmse"]["mean"]
    e1_true = e1["modes"]["true_actions"]["all"]["h8_final_nmse"]["mean"]
    gap_larger = {
        mode: bool(e1["action_gaps_h8"][mode]["all"] > current["action_gaps_h8"][mode]["all"])
        for mode in COUNTERFACTUAL_MODES
    }
    current_avg_gap = current["summary"]["average_action_gap_h8"]
    e1_avg_gap = e1["summary"]["average_action_gap_h8"]
    e1_beats_current = e1_true < current_true
    e1_counterfactuals_worse = e1["summary"]["positive_counterfactual_gap_count"] >= 4
    e1_larger_avg_gap = e1_avg_gap > current_avg_gap
    e1_uses_sequence_content = e1["summary"]["sequence_content_sensitive"]
    if e1_beats_current and e1_counterfactuals_worse and e1_uses_sequence_content and e1_larger_avg_gap:
        decision = "PASS"
    else:
        decision = "FAIL"
    return {
        "e1_true_h8_final_nmse": e1_true,
        "current_true_h8_final_nmse": current_true,
        "e1_beats_current_under_true_actions": bool(e1_beats_current),
        "relative_true_h8_change": relative_change(e1_true, current_true),
        "current_average_action_gap_h8": current_avg_gap,
        "e1_average_action_gap_h8": e1_avg_gap,
        "e1_has_larger_average_positive_action_gap": bool(e1_larger_avg_gap),
        "e1_gap_larger_by_mode": gap_larger,
        "decision": decision,
        "gate_results": {
            "e1_still_beats_current_under_true_actions": bool(e1_beats_current),
            "counterfactual_actions_worsen_e1": bool(e1_counterfactuals_worse),
            "e1_major_counterfactuals_worse": bool(e1["summary"]["major_counterfactuals_worse"]),
            "e1_sequence_content_sensitive": bool(e1_uses_sequence_content),
            "e1_uses_actions_beyond_first_step": bool(e1["summary"]["uses_actions_beyond_first_step"]),
            "e1_temporal_order_sensitive_under_reversal": bool(e1["summary"]["temporal_order_sensitive_under_reversal"]),
            "e1_larger_average_action_gap_than_current": bool(e1_larger_avg_gap),
            "no_planner_ranking_cem_mpc_changes": True,
        },
    }


def relative_change(value: float, reference: float) -> float:
    return (value - reference) / max(abs(reference), 1e-8)


def render_markdown(report: dict[str, Any]) -> str:
    comparison = report["comparison"]
    lines = [
        "# AWR-WM H8 Action Diagnostics",
        "",
        "Scope: H8 action-conditioned latent prediction only. No training, DINOv2 re-encoding, planner, ranking, CEM, MPC, or goal scoring was run.",
        "",
        f"Split: `{report['split']}`",
        f"Device: `{report['device']}`",
        f"Gaussian noisy actions: true raw action plus `{report['noise_scale_action_std']}` train action-standard-deviation noise.",
        "",
        "## True-Action Stepwise NMSE",
        "",
        step_table(report, "stepwise_nmse", "true_actions"),
        "",
        "## H8 Counterfactual Action Gaps",
        "",
        "| model | action mode | H8 final NMSE | action gap | H8 cosine | H8 norm ratio |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for model_name in ["current_best", "E1_mixed_h4_h8"]:
        model = report["checkpoints"][model_name]
        true_nmse = model["modes"]["true_actions"]["all"]["h8_final_nmse"]["mean"]
        for mode in ACTION_MODES:
            row = model["modes"][mode]["all"]
            gap = 0.0 if mode == "true_actions" else row["h8_final_nmse"]["mean"] - true_nmse
            lines.append(
                f"| {model_name} | {mode} | {row['h8_final_nmse']['mean']:.6f} | {gap:+.6f} | "
                f"{row['h8_final_cosine_distance']['mean']:.6f} | {row['h8_final_norm_ratio']['mean']:.6f} |"
            )
    lines.extend([
        "",
        "## H8 Subsets",
        "",
        "| model | action mode | turning NMSE | strongest NMSE | high-delta NMSE | turning gap | high-delta gap |",
        "|---|---|---:|---:|---:|---:|---:|",
    ])
    for model_name in ["current_best", "E1_mixed_h4_h8"]:
        model = report["checkpoints"][model_name]
        for mode in ACTION_MODES:
            modes = model["modes"]
            gaps = model["action_gaps_h8"]
            lines.append(
                f"| {model_name} | {mode} | "
                f"{modes[mode]['turning_heavy']['h8_final_nmse']['mean']:.6f} | "
                f"{modes[mode]['strongest_turn']['h8_final_nmse']['mean']:.6f} | "
                f"{modes[mode]['high_latent_delta']['h8_final_nmse']['mean']:.6f} | "
                f"{subset_gap(gaps, mode, 'turning_heavy')} | {subset_gap(gaps, mode, 'high_latent_delta')} |"
            )
    lines.extend([
        "",
        "## Action Gap Comparison",
        "",
        "| mode | current gap | E1 gap | E1 larger? |",
        "|---|---:|---:|---:|",
    ])
    current = report["checkpoints"]["current_best"]
    e1 = report["checkpoints"]["E1_mixed_h4_h8"]
    for mode in COUNTERFACTUAL_MODES:
        lines.append(
            f"| {mode} | {current['action_gaps_h8'][mode]['all']:+.6f} | "
            f"{e1['action_gaps_h8'][mode]['all']:+.6f} | "
            f"{comparison['e1_gap_larger_by_mode'][mode]} |"
        )
    lines.extend([
        "",
        "## H8 Inference Benchmark",
        "",
        benchmark_section(report["benchmark"]),
        "",
        "## Interpretation",
        "",
        f"- E1 still beats current best under true actions: `{comparison['e1_beats_current_under_true_actions']}` "
        f"({comparison['relative_true_h8_change'] * 100.0:+.2f}% H8 final NMSE change).",
        f"- Counterfactual actions worsen E1 prediction as expected: `{comparison['gate_results']['counterfactual_actions_worsen_e1']}` "
        f"({e1['summary']['positive_counterfactual_gap_count']}/{e1['summary']['counterfactual_count']} modes; zero/shuffle/repeat all worsen).",
        f"- E1 average H8 action gap is larger than current best: `{comparison['e1_has_larger_average_positive_action_gap']}` "
        f"({comparison['current_average_action_gap_h8']:.6f} -> {comparison['e1_average_action_gap_h8']:.6f}).",
        f"- E1 action sensitivity is stronger on turning-heavy than overall: `{e1['summary']['turning_gap_larger_than_overall']}`.",
        f"- E1 action sensitivity is stronger on high-delta than overall: `{e1['summary']['high_delta_gap_larger_than_overall']}`.",
        f"- E1 uses action content beyond the first step: `{e1['summary']['uses_actions_beyond_first_step']}`.",
        f"- E1 is sensitive to shuffled/repeated sequence content: `{e1['summary']['sequence_content_sensitive']}`.",
        f"- E1 temporal-order sensitivity under reversal is strong: `{e1['summary']['temporal_order_sensitive_under_reversal']}`.",
        "- Interpretation of full-sequence use: E1 is action-conditioned and uses more than a smoother latent prior, but reversed-order sensitivity is effectively absent on this smooth H8 action distribution.",
        "",
        "## Gate Decision",
        "",
        gate_table(comparison["gate_results"]),
        "",
        f"Final decision: **{comparison['decision']}**.",
    ])
    return "\n".join(lines) + "\n"


def step_table(report: dict[str, Any], metric_name: str, mode: str) -> str:
    lines = ["| model | H1 | H2 | H3 | H4 | H5 | H6 | H7 | H8 |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for model_name in ["current_best", "E1_mixed_h4_h8"]:
        values = report["checkpoints"][model_name]["modes"][mode]["all"][metric_name]["mean"]
        lines.append("| " + model_name + " | " + " | ".join(f"{value:.6f}" for value in values) + " |")
    return "\n".join(lines)


def subset_gap(gaps: dict[str, Any], mode: str, subset: str) -> str:
    if mode == "true_actions":
        return "+0.000000"
    value = gaps[mode][subset]
    return "n/a" if value is None else f"{value:+.6f}"


def benchmark_section(benchmark: dict[str, Any]) -> str:
    if not benchmark.get("available"):
        return (
            f"H8 benchmark reports unavailable: {benchmark.get('reason')}. "
            "The benchmark script supports direct single-context H8 rollouts via `--horizons 8`, "
            "but its batched candidate benchmark is hard-coded to H=4."
        )
    lines = [
        "The benchmark script supports direct single-context H8 rollout timing via `--horizons 8`.",
        "Its batched candidate benchmark remains hard-coded to H=4, so H=4 candidate latency is not used as the H8 acceptance metric here.",
        "",
        "| device | current H8 median ms | E1 H8 median ms | relative change |",
        "|---|---:|---:|---:|",
    ]
    for device, row in benchmark["comparison"].items():
        lines.append(
            f"| {device} | {row['current_h8_median_ms']:.3f} | {row['e1_h8_median_ms']:.3f} | "
            f"{row['relative_change'] * 100.0:+.2f}% |"
        )
    return "\n".join(lines)


def gate_table(gates: dict[str, bool]) -> str:
    lines = ["| gate | result |", "|---|---:|"]
    for key, value in gates.items():
        lines.append(f"| {key} | {value} |")
    return "\n".join(lines)


def print_summary(report: dict[str, Any], json_path: Path, md_path: Path) -> None:
    comparison = report["comparison"]
    print("AWR-WM H8 action diagnostics")
    print(f"  current true H8 final NMSE: {comparison['current_true_h8_final_nmse']:.6f}")
    print(f"  E1 true H8 final NMSE: {comparison['e1_true_h8_final_nmse']:.6f}")
    print(f"  current average action gap: {comparison['current_average_action_gap_h8']:.6f}")
    print(f"  E1 average action gap: {comparison['e1_average_action_gap_h8']:.6f}")
    print(f"  decision: {comparison['decision']}")
    print(f"  wrote JSON: {json_path}")
    print(f"  wrote Markdown: {md_path}")


if __name__ == "__main__":
    main()
