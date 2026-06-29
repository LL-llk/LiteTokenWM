#!/usr/bin/env python3
"""Decompose AWR-WM ActionCond-v1 A0-split H8 inference latency."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import sys
import time
from typing import Any, Callable

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from recon_latents import build_actioncond_v1_features  # noqa: E402
from recon_latents.io import write_json  # noqa: E402
from run_latent_action_ablations import CachedLatentWindowDataset  # noqa: E402
from run_awr_wm_actioncond_v1_a0_split import (  # noqa: E402
    E1_CHECKPOINT,
    load_a0_record,
    load_e1_record,
    max_rss_mb,
    synchronize,
)


def main() -> None:
    args = parse_args()
    if args.horizon != 8:
        raise ValueError(f"ActionCond-v1 latency audit is H8-only; got --horizon {args.horizon}")
    device = choose_device(args.device)
    dataset = CachedLatentWindowDataset(args.latent_root, "test", args.history_len, args.horizon)
    z, raw_actions = load_inputs(dataset, args.batch_size, device)
    e1 = load_e1_record(args.e1_checkpoint, device)
    a0 = load_a0_record(args.a0_checkpoint, device)
    previous = read_previous_report(args.previous_report)

    correctness = correctness_checks(a0, z, raw_actions, device, args)
    e1_parts = benchmark_e1(e1, z, raw_actions, device, args)
    a0_parts = benchmark_a0(a0, z, raw_actions, device, args)
    decision = latency_decision(e1_parts, a0_parts, correctness)
    report = {
        "scope": "H8 action-conditioned latent world model latency only",
        "device": device,
        "batch_size": args.batch_size,
        "horizon": args.horizon,
        "warmup_iters": args.warmup_iters,
        "timed_iters": args.timed_iters,
        "repeats": args.repeats,
        "previous_a0_report": previous,
        "correctness": correctness,
        "timing": {
            "E1_mixed_h4_h8": e1_parts,
            "A0_split": a0_parts,
        },
        "analysis": analyze_overhead(e1_parts, a0_parts, previous),
        "decision": decision,
    }
    args.json_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.json_path, report)
    args.md_path.write_text(render_markdown(report), encoding="utf-8")
    print_summary(report, args.json_path, args.md_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--latent-root", type=Path, default=Path("data/processed/recon_dinov2_vits14_224"))
    parser.add_argument("--e1-checkpoint", type=Path, default=E1_CHECKPOINT)
    parser.add_argument("--a0-checkpoint", type=Path, default=Path("checkpoints/recon_awr_wm_actioncond_v1/a0_split/best.pt"))
    parser.add_argument("--previous-report", type=Path, default=Path("reports/recon_dinov2/awr_wm_actioncond_v1_a0_split_report.json"))
    parser.add_argument("--history-len", type=int, default=1)
    parser.add_argument("--horizon", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    parser.add_argument("--warmup-iters", type=int, default=10)
    parser.add_argument("--timed-iters", type=int, default=50)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--tolerance", type=float, default=1e-5)
    parser.add_argument("--json-path", type=Path, default=Path("reports/recon_dinov2/awr_wm_actioncond_v1_a0_latency_audit.json"))
    parser.add_argument("--md-path", type=Path, default=Path("reports/recon_dinov2/awr_wm_actioncond_v1_a0_latency_audit.md"))
    return parser.parse_args()


def choose_device(requested: str) -> str:
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_inputs(
    dataset: CachedLatentWindowDataset,
    batch_size: int,
    device: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    count = min(batch_size, len(dataset))
    samples = [dataset[index] for index in range(count)]
    z = torch.stack([sample["z_t"] for sample in samples], dim=0).to(device=device, dtype=torch.float32).contiguous()
    raw_actions = torch.stack([sample["actions"] for sample in samples], dim=0).to(device=device, dtype=torch.float32).contiguous()
    return z, raw_actions


def correctness_checks(
    a0: Any,
    z: torch.Tensor,
    raw_actions: torch.Tensor,
    device: str,
    args: argparse.Namespace,
) -> dict[str, Any]:
    with torch.inference_mode():
        features_vec = build_actioncond_v1_features(raw_actions, horizon=args.horizon)
        features_ref = build_actioncond_v1_features_reference(raw_actions)
        feature_diff = torch.max(torch.abs(features_vec - features_ref)).detach().cpu().item()
        actions_vec = a0.normalizer.transform(features_vec)
        actions_ref = a0.normalizer.transform(features_ref)
        pred_vec = a0.model.rollout(z, actions_vec)
        pred_ref = a0.model.rollout(z, actions_ref)
        synchronize(torch.device(device))
        pred_diff = torch.max(torch.abs(pred_vec - pred_ref)).detach().cpu().item()
    return {
        "feature_shape": list(features_vec.shape),
        "all_features_finite": bool(torch.isfinite(features_vec).all()),
        "feature_max_abs_diff_vs_loop_reference": float(feature_diff),
        "prediction_max_abs_diff_vs_loop_reference": float(pred_diff),
        "features_match_reference": bool(feature_diff <= args.tolerance),
        "predictions_match_reference": bool(pred_diff <= args.tolerance),
        "tolerance": args.tolerance,
    }


def build_actioncond_v1_features_reference(raw_actions: torch.Tensor) -> torch.Tensor:
    actions = raw_actions.to(dtype=torch.float32)
    batch, steps, _ = actions.shape
    poses = torch.empty((batch, steps, 3), dtype=actions.dtype, device=actions.device)
    x = torch.zeros(batch, dtype=actions.dtype, device=actions.device)
    y = torch.zeros(batch, dtype=actions.dtype, device=actions.device)
    yaw = torch.zeros(batch, dtype=actions.dtype, device=actions.device)
    for step in range(steps):
        dx_local = actions[:, step, 0]
        dy_local = actions[:, step, 1]
        dyaw = actions[:, step, 2]
        cos_yaw = torch.cos(yaw)
        sin_yaw = torch.sin(yaw)
        x = x + dx_local * cos_yaw - dy_local * sin_yaw
        y = y + dx_local * sin_yaw + dy_local * cos_yaw
        yaw = yaw + dyaw
        poses[:, step, 0] = x
        poses[:, step, 1] = y
        poses[:, step, 2] = yaw
    step01 = torch.arange(steps, device=actions.device, dtype=actions.dtype) / float(steps - 1)
    phase = (2.0 * np.pi) * step01
    step_features = torch.stack([step01, torch.sin(phase), torch.cos(phase)], dim=1)
    step_features = step_features[None, :, :].expand(batch, steps, 3).contiguous()
    return torch.cat([actions, poses, step_features], dim=2)


def benchmark_e1(record: Any, z: torch.Tensor, raw_actions: torch.Tensor, device: str, args: argparse.Namespace) -> dict[str, Any]:
    actions_norm = record.normalizer.transform(raw_actions)
    return {
        "feature_construction": {"applicable": False, "reason": "E1 uses raw [dx_local, dy_local, dyaw] directly."},
        "normalization": time_component(lambda: record.normalizer.transform(raw_actions), device, args),
        "model_rollout": time_component(lambda: record.model.rollout(z, actions_norm), device, args),
        "end_to_end": time_component(lambda: record.model.rollout(z, record.normalizer.transform(raw_actions)), device, args),
        "memory": memory_payload(device),
    }


def benchmark_a0(record: Any, z: torch.Tensor, raw_actions: torch.Tensor, device: str, args: argparse.Namespace) -> dict[str, Any]:
    features = build_actioncond_v1_features(raw_actions, horizon=args.horizon, validate=False)
    actions_norm = record.normalizer.transform(features)
    return {
        "feature_construction": time_component(lambda: build_actioncond_v1_features(raw_actions, horizon=args.horizon, validate=False), device, args),
        "normalization": time_component(lambda: record.normalizer.transform(features), device, args),
        "model_rollout": time_component(lambda: record.model.rollout(z, actions_norm), device, args),
        "end_to_end": time_component(
            lambda: record.model.rollout(
                z,
                record.normalizer.transform(build_actioncond_v1_features(raw_actions, horizon=args.horizon, validate=False)),
            ),
            device,
            args,
        ),
        "memory": memory_payload(device),
    }


def time_component(fn: Callable[[], Any], device_name: str, args: argparse.Namespace) -> dict[str, Any]:
    device = torch.device(device_name)
    repeat_summaries = []
    all_timings: list[float] = []
    with torch.inference_mode():
        for _ in range(args.warmup_iters):
            _ = fn()
        synchronize(device)
        for _ in range(args.repeats):
            timings = []
            for _ in range(args.timed_iters):
                start = time.perf_counter()
                _ = fn()
                synchronize(device)
                timings.append((time.perf_counter() - start) * 1000.0)
            all_timings.extend(timings)
            repeat_summaries.append(summarize_timings(timings))
    summary = summarize_timings(all_timings)
    summary["repeats"] = repeat_summaries
    summary["timed_calls"] = len(all_timings)
    return summary


def summarize_timings(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    return {
        "median_ms": float(np.median(arr)),
        "mean_ms": float(np.mean(arr)),
        "std_ms": float(np.std(arr)),
        "p90_ms": float(np.quantile(arr, 0.90)),
        "p95_ms": float(np.quantile(arr, 0.95)),
        "min_ms": float(np.min(arr)),
        "max_ms": float(np.max(arr)),
    }


def memory_payload(device: str) -> dict[str, Any]:
    payload: dict[str, Any] = {"max_rss_mb": max_rss_mb()}
    if device == "mps":
        try:
            payload["mps_current_allocated_mb"] = float(torch.mps.current_allocated_memory() / (1024.0 * 1024.0))
        except Exception:
            payload["mps_current_allocated_mb"] = None
    return payload


def analyze_overhead(e1: dict[str, Any], a0: dict[str, Any], previous: dict[str, Any] | None) -> dict[str, Any]:
    e1_total = e1["end_to_end"]["median_ms"]
    a0_total = a0["end_to_end"]["median_ms"]
    overhead = relative_delta(a0_total, e1_total)
    rollout_overhead = relative_delta(a0["model_rollout"]["median_ms"], e1["model_rollout"]["median_ms"])
    feature_ms = a0["feature_construction"]["median_ms"]
    norm_extra_ms = a0["normalization"]["median_ms"] - e1["normalization"]["median_ms"]
    model_extra_ms = a0["model_rollout"]["median_ms"] - e1["model_rollout"]["median_ms"]
    total_extra_ms = a0_total - e1_total
    if overhead <= 0.03:
        source = "within_gate_after_vectorized_feature_builder"
    elif feature_ms + max(norm_extra_ms, 0.0) >= max(total_extra_ms * 0.5, 0.0):
        source = "feature_or_normalization_overhead"
    elif rollout_overhead > 0.03:
        source = "model_rollout_overhead"
    else:
        source = "benchmark_noise_or_small_component_interaction"
    out = {
        "end_to_end_median_overhead_relative": overhead,
        "end_to_end_median_extra_ms": total_extra_ms,
        "model_rollout_median_overhead_relative": rollout_overhead,
        "feature_construction_median_ms": feature_ms,
        "normalization_extra_median_ms": norm_extra_ms,
        "model_rollout_extra_median_ms": model_extra_ms,
        "likely_overhead_source": source,
    }
    if previous is not None:
        out["previous_end_to_end"] = previous
        out["previous_to_current_a0_median_delta_relative"] = relative_delta(a0_total, previous["a0_median_ms"])
    return out


def latency_decision(e1: dict[str, Any], a0: dict[str, Any], correctness: dict[str, Any]) -> dict[str, Any]:
    overhead = relative_delta(a0["end_to_end"]["median_ms"], e1["end_to_end"]["median_ms"])
    unchanged = bool(correctness["features_match_reference"] and correctness["predictions_match_reference"])
    if overhead <= 0.03 and unchanged:
        decision = "PASS_LATENCY"
    elif unchanged:
        decision = "CONDITIONAL_LATENCY"
    else:
        decision = "FAIL_LATENCY"
    return {
        "decision": decision,
        "a0_latency_overhead_relative": overhead,
        "a0_latency_overhead_percent": overhead * 100.0,
        "a0_can_upgrade_to_pass": bool(decision == "PASS_LATENCY"),
        "predictions_unchanged": unchanged,
    }


def read_previous_report(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {
        "path": str(path),
        "decision": payload["decision"]["decision"],
        "e1_median_ms": payload["models"]["E1_mixed_h4_h8"]["latency_h8"]["median_ms"],
        "a0_median_ms": payload["models"]["A0_split"]["latency_h8"]["median_ms"],
        "overhead_relative": payload["decision"]["latency_overhead_relative"],
    }


def relative_delta(value: float, reference: float) -> float:
    return (value - reference) / max(abs(reference), 1e-8)


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# AWR-WM ActionCond-v1 A0 Latency Audit",
        "",
        "Scope: H8 action-conditioned latent world model inference only. No training, checkpoint edits, DINOv2 re-encoding, H12 gate, planner, ranking, CEM, MPC, or goal scoring was run.",
        "",
        f"Decision: **{report['decision']['decision']}**",
        f"Device: `{report['device']}`; batch size: `{report['batch_size']}`; repeats: `{report['repeats']}`; timed iters/repeat: `{report['timed_iters']}`",
        "",
        "## Correctness",
        "",
        correctness_table(report),
        "",
        "## End-to-End Latency",
        "",
        end_to_end_table(report),
        "",
        "## Latency Decomposition",
        "",
        decomposition_table(report),
        "",
        "## Previous Versus Current",
        "",
        previous_block(report),
        "",
        "## Interpretation",
        "",
        f"- A0 median end-to-end overhead: `{report['decision']['a0_latency_overhead_percent']:+.2f}%`.",
        f"- Likely overhead source: `{report['analysis']['likely_overhead_source']}`.",
        f"- Feature construction median: `{report['analysis']['feature_construction_median_ms']:.6f} ms`.",
        f"- Model rollout median overhead: `{report['analysis']['model_rollout_median_overhead_relative'] * 100.0:+.2f}%`.",
        f"- A0 can upgrade from CONDITIONAL_PASS to PASS on latency: `{report['decision']['a0_can_upgrade_to_pass']}`.",
    ]
    return "\n".join(lines) + "\n"


def correctness_table(report: dict[str, Any]) -> str:
    c = report["correctness"]
    return "\n".join(
        [
            "| check | value |",
            "|---|---:|",
            f"| feature shape | `{c['feature_shape']}` |",
            f"| all features finite | `{c['all_features_finite']}` |",
            f"| feature max abs diff vs loop reference | {c['feature_max_abs_diff_vs_loop_reference']:.8f} |",
            f"| prediction max abs diff vs loop reference | {c['prediction_max_abs_diff_vs_loop_reference']:.8f} |",
            f"| features match tolerance | `{c['features_match_reference']}` |",
            f"| predictions match tolerance | `{c['predictions_match_reference']}` |",
        ]
    )


def end_to_end_table(report: dict[str, Any]) -> str:
    lines = ["| model | median ms | mean ms | std ms | p90 ms | p95 ms |", "|---|---:|---:|---:|---:|---:|"]
    for model in ["E1_mixed_h4_h8", "A0_split"]:
        row = report["timing"][model]["end_to_end"]
        lines.append(
            f"| {model} | {row['median_ms']:.6f} | {row['mean_ms']:.6f} | {row['std_ms']:.6f} | "
            f"{row['p90_ms']:.6f} | {row['p95_ms']:.6f} |"
        )
    return "\n".join(lines)


def decomposition_table(report: dict[str, Any]) -> str:
    lines = ["| model | component | median ms | mean ms | std ms | p95 ms |", "|---|---|---:|---:|---:|---:|"]
    for model in ["E1_mixed_h4_h8", "A0_split"]:
        for component in ["feature_construction", "normalization", "model_rollout", "end_to_end"]:
            row = report["timing"][model][component]
            if not row.get("applicable", True):
                lines.append(f"| {model} | {component} | n/a | n/a | n/a | n/a |")
                continue
            lines.append(
                f"| {model} | {component} | {row['median_ms']:.6f} | {row['mean_ms']:.6f} | "
                f"{row['std_ms']:.6f} | {row['p95_ms']:.6f} |"
            )
    return "\n".join(lines)


def previous_block(report: dict[str, Any]) -> str:
    previous = report["previous_a0_report"]
    if previous is None:
        return "No previous A0 report was available."
    return "\n".join(
        [
            f"- Previous report: `{previous['path']}`",
            f"- Previous decision: `{previous['decision']}`",
            f"- Previous E1 median H8: `{previous['e1_median_ms']:.6f} ms`",
            f"- Previous A0 median H8: `{previous['a0_median_ms']:.6f} ms`",
            f"- Previous overhead: `{previous['overhead_relative'] * 100.0:+.2f}%`",
            f"- Current A0 median delta vs previous: `{report['analysis'].get('previous_to_current_a0_median_delta_relative', 0.0) * 100.0:+.2f}%`",
        ]
    )


def print_summary(report: dict[str, Any], json_path: Path, md_path: Path) -> None:
    print("AWR-WM ActionCond-v1 A0 latency audit")
    print("  decision:", report["decision"]["decision"])
    print(f"  A0 overhead: {report['decision']['a0_latency_overhead_percent']:+.2f}%")
    print("  source:", report["analysis"]["likely_overhead_source"])
    print(f"  wrote JSON: {json_path}")
    print(f"  wrote Markdown: {md_path}")


if __name__ == "__main__":
    main()
