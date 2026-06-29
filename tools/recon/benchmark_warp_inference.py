#!/usr/bin/env python3
"""Benchmark forward inference for the best RECON Action-Warp-Residual model."""

from __future__ import annotations

import argparse
from pathlib import Path
import resource
import statistics
import sys
import time
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from recon_latents import ActionNormalizer, action_dim_names, count_parameters  # noqa: E402
from recon_latents.io import write_json  # noqa: E402
from run_latent_action_ablations import CachedLatentWindowDataset  # noqa: E402
from run_latent_warp_diagnostic import VariantSpec, build_model  # noqa: E402


def main() -> None:
    args = parse_args()
    args.json_path.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "latent_root": str(args.latent_root),
        "checkpoint": str(args.checkpoint),
        "horizons": args.horizons,
        "candidate_counts": args.candidate_counts,
        "warmup_iters": args.warmup_iters,
        "timed_iters": args.timed_iters,
        "dtype_note": "float32 only; checkpoint weights and latent training/eval use float32 model execution.",
        "grid_note": "MPS grid_sample backward is unsupported in this PyTorch build, but this benchmark uses forward-only inference.",
        "devices": {},
    }

    for requested_device in args.devices:
        device_result = benchmark_device(args, requested_device)
        report["devices"][requested_device] = device_result

    report["decision"] = speed_decision(report)
    write_json(args.json_path, report)
    args.md_path.write_text(render_markdown(report), encoding="utf-8")
    print_summary(report, args.json_path, args.md_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--latent-root", type=Path, default=Path("data/processed/recon_dinov2_vits14_224"))
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/recon_latent_warp_rollout_loss/action_affine_warp_residual_full_lambda_0_5/best.pt"))
    parser.add_argument("--horizons", type=int, nargs="+", default=[4, 8])
    parser.add_argument("--candidate-counts", type=int, nargs="+", default=[1, 8, 16, 32, 64, 128, 256])
    parser.add_argument("--devices", nargs="+", default=["cpu", "mps"], choices=["cpu", "mps"])
    parser.add_argument("--warmup-iters", type=int, default=5)
    parser.add_argument("--timed-iters", type=int, default=30)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--json-path", type=Path, default=Path("reports/recon_dinov2/warp_inference_benchmark.json"))
    parser.add_argument("--md-path", type=Path, default=Path("reports/recon_dinov2/warp_inference_benchmark.md"))
    return parser.parse_args()


def benchmark_device(args: argparse.Namespace, requested_device: str) -> dict[str, Any]:
    if requested_device == "mps" and not torch.backends.mps.is_available():
        return {"available": False, "error": "torch.backends.mps.is_available() is False"}

    device = torch.device(requested_device)
    try:
        record = load_checkpoint(args.checkpoint, device)
        z_base, action_base = load_benchmark_inputs(args.latent_root, record, max(args.horizons), device)
        single_action = action_base[:, :1].contiguous()
        result = {
            "available": True,
            "device": requested_device,
            "dtype": "float32",
            "model_variant": record["spec"].name,
            "parameter_count": record["parameter_count"],
            "action_dim_names": action_dim_names(record["spec"].action_preset),
            "single_step": time_call(lambda: record["model"](z_base, single_action[:, 0]), device, args),
            "rollouts": {},
            "candidate_rollouts_h4": {},
            "memory": memory_snapshot(requested_device),
        }
        for horizon in args.horizons:
            actions = action_base[:, :horizon].contiguous()
            result["rollouts"][f"h{horizon}"] = time_call(lambda actions=actions: record["model"].rollout(z_base, actions), device, args)
        for count in args.candidate_counts:
            z_batch, actions = make_candidate_batch(z_base, action_base, count, horizon=4, device=device, seed=args.seed)
            stats = time_call(lambda z_batch=z_batch, actions=actions: record["model"].rollout(z_batch, actions), device, args)
            stats["candidate_count"] = int(count)
            stats["horizon"] = 4
            stats["candidates_per_sec_mean"] = 1000.0 * count / stats["mean_ms"]
            stats["per_candidate_rollout_ms_mean"] = stats["mean_ms"] / count
            result["candidate_rollouts_h4"][str(count)] = stats
        return result
    except Exception as exc:
        return {"available": False, "device": requested_device, "error": repr(exc)}


def load_checkpoint(path: Path, device: torch.device) -> dict[str, Any]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    cfg = checkpoint["model_config"]
    spec = VariantSpec(cfg["variant"], cfg["model"], cfg["action_preset"])
    model = build_model(spec, int(cfg["hidden_dim"])).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    normalizer = ActionNormalizer.from_state_dict(checkpoint["action_normalizer"])
    return {
        "model": model,
        "normalizer": normalizer,
        "spec": spec,
        "parameter_count": count_parameters(model),
    }


def load_benchmark_inputs(
    latent_root: Path,
    record: dict[str, Any],
    horizon: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    dataset = CachedLatentWindowDataset(latent_root, "test", history_len=1, horizon=horizon)
    sample = dataset[0]
    z = sample["z_t"].unsqueeze(0).to(device=device, dtype=torch.float32).contiguous()
    actions_raw = sample["actions"].unsqueeze(0).numpy()
    selected = select_action_numpy(actions_raw, record["spec"].action_preset)
    actions = torch.from_numpy(record["normalizer"].transform(selected).astype(np.float32)).to(device).contiguous()
    return z, actions


def select_action_numpy(actions: np.ndarray, preset: str) -> np.ndarray:
    indices = {"full": [0, 1, 2], "dx_dyaw": [0, 2], "dx_only": [0], "dy_only": [1], "dyaw_only": [2]}[preset]
    return np.take(actions, indices, axis=-1)


def make_candidate_batch(
    z_base: torch.Tensor,
    action_base: torch.Tensor,
    count: int,
    horizon: int,
    device: torch.device,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed + count)
    z = z_base.repeat(count, 1, 1, 1).contiguous()
    base = action_base[:, :horizon].repeat(count, 1, 1).contiguous()
    noise = torch.randn(base.shape, generator=generator, dtype=torch.float32) * 0.05
    actions = (base.cpu() + noise).to(device=device).contiguous()
    return z, actions


def time_call(fn: Any, device: torch.device, args: argparse.Namespace) -> dict[str, float]:
    with torch.inference_mode():
        for _ in range(args.warmup_iters):
            _ = fn()
        synchronize(device)
        timings = []
        for _ in range(args.timed_iters):
            start = time.perf_counter()
            _ = fn()
            synchronize(device)
            timings.append((time.perf_counter() - start) * 1000.0)
    return {
        "mean_ms": float(statistics.mean(timings)),
        "median_ms": float(statistics.median(timings)),
        "p90_ms": float(np.quantile(np.asarray(timings), 0.90)),
        "min_ms": float(min(timings)),
        "max_ms": float(max(timings)),
    }


def synchronize(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def memory_snapshot(device_name: str) -> dict[str, Any]:
    rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    payload: dict[str, Any] = {"max_rss_mb": float(rss_kb / 1024.0)}
    if device_name == "mps" and hasattr(torch, "mps"):
        try:
            payload["mps_current_allocated_mb"] = float(torch.mps.current_allocated_memory() / (1024.0 * 1024.0))
        except Exception:
            payload["mps_current_allocated_mb"] = None
    return payload


def speed_decision(report: dict[str, Any]) -> dict[str, Any]:
    decision = {
        "offline_k64_h4_under_500ms": None,
        "interactive_k128_h4_under_500ms": None,
        "best_device_for_k128_h4": None,
        "shiftblend_needed": None,
    }
    best = None
    for device, payload in report["devices"].items():
        if not payload.get("available"):
            continue
        k64 = payload["candidate_rollouts_h4"].get("64")
        k128 = payload["candidate_rollouts_h4"].get("128")
        if k64 is not None:
            decision["offline_k64_h4_under_500ms"] = bool(k64["median_ms"] < 500.0) if decision["offline_k64_h4_under_500ms"] is None else decision["offline_k64_h4_under_500ms"] or bool(k64["median_ms"] < 500.0)
        if k128 is not None:
            ok = bool(k128["median_ms"] < 500.0)
            decision["interactive_k128_h4_under_500ms"] = ok if decision["interactive_k128_h4_under_500ms"] is None else decision["interactive_k128_h4_under_500ms"] or ok
            if best is None or k128["median_ms"] < best[1]:
                best = (device, k128["median_ms"])
    if best is not None:
        decision["best_device_for_k128_h4"] = {"device": best[0], "median_ms": best[1]}
    decision["shiftblend_needed"] = not bool(decision["interactive_k128_h4_under_500ms"])
    return decision


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Warp Inference Benchmark",
        "",
        f"Checkpoint: `{report['checkpoint']}`",
        "",
        "MPS backward for `grid_sample` is unsupported here, but this benchmark is forward-only.",
        "",
        "## Candidate H=4 Rollout",
        "",
        "| device | K | median ms | p90 ms | mean ms | candidates/sec | per-candidate ms |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for device, payload in report["devices"].items():
        if not payload.get("available"):
            lines.append(f"| {device} | n/a | n/a | n/a | n/a | n/a | n/a |")
            continue
        for key, stats in payload["candidate_rollouts_h4"].items():
            lines.append(
                f"| {device} | {key} | {stats['median_ms']:.3f} | {stats['p90_ms']:.3f} | "
                f"{stats['mean_ms']:.3f} | {stats['candidates_per_sec_mean']:.1f} | {stats['per_candidate_rollout_ms_mean']:.4f} |"
            )
    lines.extend([
        "",
        "## Single Context Rollouts",
        "",
        "| device | mode | median ms | p90 ms | mean ms |",
        "|---|---|---:|---:|---:|",
    ])
    for device, payload in report["devices"].items():
        if not payload.get("available"):
            lines.append(f"| {device} | unavailable | n/a | n/a | n/a |")
            continue
        single = payload["single_step"]
        lines.append(f"| {device} | single-step | {single['median_ms']:.3f} | {single['p90_ms']:.3f} | {single['mean_ms']:.3f} |")
        for mode, stats in payload["rollouts"].items():
            lines.append(f"| {device} | {mode} | {stats['median_ms']:.3f} | {stats['p90_ms']:.3f} | {stats['mean_ms']:.3f} |")
    lines.extend([
        "",
        "## Decision",
        "",
        f"- K=64 H=4 under 500 ms: {report['decision']['offline_k64_h4_under_500ms']}",
        f"- K=128 H=4 under 500 ms: {report['decision']['interactive_k128_h4_under_500ms']}",
        f"- ShiftBlend needed for speed: {report['decision']['shiftblend_needed']}",
    ])
    return "\n".join(lines) + "\n"


def print_summary(report: dict[str, Any], json_path: Path, md_path: Path) -> None:
    print("warp inference benchmark")
    for device, payload in report["devices"].items():
        if not payload.get("available"):
            print(f"  {device}: unavailable ({payload.get('error')})")
            continue
        k128 = payload["candidate_rollouts_h4"].get("128")
        k64 = payload["candidate_rollouts_h4"].get("64")
        print(
            f"  {device}: single={payload['single_step']['median_ms']:.3f} ms "
            f"H4={payload['rollouts']['h4']['median_ms']:.3f} ms "
            f"K64={k64['median_ms']:.3f} ms "
            f"K128={k128['median_ms']:.3f} ms"
        )
    print("  decision:", report["decision"])
    print(f"  wrote JSON: {json_path}")
    print(f"  wrote Markdown: {md_path}")


if __name__ == "__main__":
    main()
