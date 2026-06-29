#!/usr/bin/env python3
"""Verify server-side A0_split reproduction before remote A2 training."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
import sys
from typing import Any

import torch
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from recon_latents.io import read_json, write_json  # noqa: E402
from run_awr_wm_actioncond_v1_a0_split import (  # noqa: E402
    build_eval_context,
    choose_device,
    evaluate_record,
    load_a0_record,
    load_e1_record,
)
from run_latent_action_ablations import CachedLatentWindowDataset  # noqa: E402


DEFAULT_A0_CHECKPOINT = Path("checkpoints/recon_awr_wm_actioncond_v1/a0_split/best.pt")
DEFAULT_E1_CHECKPOINT = Path("checkpoints/recon_awr_wm_stable/E1_mixed_h4_h8/best.pt")
DEFAULT_LOCAL_A0_REPORT = Path("reports/recon_dinov2/awr_wm_actioncond_v1_a0_split_report.json")


def main() -> None:
    args = parse_args()
    device = choose_device(args.eval_device)
    dataset = CachedLatentWindowDataset(args.latent_root, "test", args.history_len, args.horizon)
    loader = DataLoader(dataset, batch_size=args.eval_batch_size, shuffle=False, num_workers=args.num_workers)
    e1 = load_e1_record(args.e1_checkpoint, device)
    a0 = load_a0_record(args.a0_checkpoint, device)
    context = build_eval_context(dataset, args)
    server_eval = evaluate_record(a0, loader, context, e1.normalizer.std, args, device)
    local_report = read_json(args.local_a0_report)
    local_eval = local_report["models"]["A0_split"]
    comparisons = compare_metrics(server_eval, local_eval, args)
    passed = all(item["passed"] for item in comparisons.values())
    report = {
        "scope": "S0 server A0_split reproduction check; no training",
        "device": device,
        "server": server_summary(device),
        "latent_root": str(args.latent_root),
        "a0_checkpoint": str(args.a0_checkpoint),
        "local_reference_report": str(args.local_a0_report),
        "tolerances": {
            "metric_abs_tol": args.metric_abs_tol,
            "correlation_abs_tol": args.correlation_abs_tol,
        },
        "server_metrics": extract_repro_metrics(server_eval),
        "local_reference_metrics": extract_repro_metrics(local_eval),
        "comparisons": comparisons,
        "decision": {
            "passed": bool(passed),
            "decision": "PASS_REPRO" if passed else "FAIL_REPRO",
        },
    }
    args.json_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.json_path, report)
    args.md_path.write_text(render_markdown(report), encoding="utf-8")
    print("server A0 reproduction:", report["decision"]["decision"])
    print(f"  wrote JSON: {args.json_path}")
    print(f"  wrote Markdown: {args.md_path}")
    if not passed:
        raise SystemExit("A0 server reproduction failed; stop before A2 training")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--latent-root", type=Path, default=Path("data/processed/recon_dinov2_vits14_224"))
    parser.add_argument("--a0-checkpoint", type=Path, default=DEFAULT_A0_CHECKPOINT)
    parser.add_argument("--e1-checkpoint", type=Path, default=DEFAULT_E1_CHECKPOINT)
    parser.add_argument("--local-a0-report", type=Path, default=DEFAULT_LOCAL_A0_REPORT)
    parser.add_argument("--history-len", type=int, default=1)
    parser.add_argument("--horizon", type=int, default=8)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--eval-device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--metric-abs-tol", type=float, default=5e-4)
    parser.add_argument("--correlation-abs-tol", type=float, default=1e-3)
    parser.add_argument("--json-path", type=Path, default=Path("reports/recon_dinov2/server_a0_repro_check.json"))
    parser.add_argument("--md-path", type=Path, default=Path("reports/recon_dinov2/server_a0_repro_check.md"))
    return parser.parse_args()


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


def extract_repro_metrics(model_eval: dict[str, Any]) -> dict[str, float]:
    true_all = model_eval["modes"]["true_actions"]["all"]
    reverse = model_eval["action_gaps"]["reversed_action_sequence"]
    geometry_subsets = [
        "top_20_reverse_endpoint_se2_gap",
        "top_20_reverse_path_se2_gap",
        "top_20_reverse_endpoint_translation_gap",
        "top_20_reverse_path_translation_gap",
    ]
    return {
        "h1_nmse": true_all["stepwise_nmse"]["mean"][0],
        "h8_nmse": true_all["h8_final_nmse"]["mean"],
        "path_nmse": true_all["path_nmse"]["mean"],
        "h8_norm_ratio": true_all["stepwise_norm_ratio"]["mean"][-1],
        "path_delta_cosine": true_all["path_delta_cosine"]["mean"],
        "high_geometry_endpoint_reverse_gap_min": min(reverse[subset]["h8_final_nmse"]["mean"] for subset in geometry_subsets),
        "path_reverse_gap": reverse["all"]["path_nmse"]["mean"],
        "delta_cosine_reverse_gap": reverse["all"]["path_delta_cosine"]["mean"],
        "endpoint_se2_to_h8_reverse_corr": model_eval["geometry_correlations"]["endpoint_se2_gap"][
            "h8_latent_reverse_gap"
        ],
        "zero_action_h8_gap": model_eval["action_gaps"]["zero_actions"]["all"]["h8_final_nmse"]["mean"],
        "shuffle_action_h8_gap": model_eval["action_gaps"]["shuffled_actions_within_batch"]["all"]["h8_final_nmse"][
            "mean"
        ],
    }


def compare_metrics(server_eval: dict[str, Any], local_eval: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    server = extract_repro_metrics(server_eval)
    local = extract_repro_metrics(local_eval)
    out = {}
    for key, server_value in server.items():
        local_value = local[key]
        tol = args.correlation_abs_tol if "corr" in key else args.metric_abs_tol
        abs_diff = abs(server_value - local_value)
        out[key] = {
            "server": server_value,
            "local": local_value,
            "abs_diff": abs_diff,
            "tolerance": tol,
            "passed": bool(abs_diff <= tol),
        }
    return out


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Server A0 Reproduction Check",
        "",
        "Scope: A0_split evaluation only. No training, DINOv2 re-encoding, planner, ranking, CEM, MPC, goal scoring, H12 gate, or checkpoint changes were performed.",
        "",
        f"Decision: **{report['decision']['decision']}**",
        "",
        "## Server",
        "",
        f"- Device: `{report['device']}`",
        f"- GPU: `{report['server'].get('gpu_name', 'n/a')}`",
        f"- GPU memory: `{report['server'].get('gpu_memory_gb', 'n/a')}` GB",
        f"- Torch: `{report['server']['torch']}`",
        f"- CUDA: `{report['server']['cuda_version']}`",
        "",
        "## Metric Comparison",
        "",
        "| metric | local | server | abs diff | tolerance | passed |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for key, row in report["comparisons"].items():
        lines.append(
            f"| {key} | {row['local']:.6f} | {row['server']:.6f} | "
            f"{row['abs_diff']:.6f} | {row['tolerance']:.6f} | `{row['passed']}` |"
        )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
