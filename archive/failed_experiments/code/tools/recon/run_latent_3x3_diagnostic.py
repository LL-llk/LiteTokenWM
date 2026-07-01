#!/usr/bin/env python3
"""Train/evaluate lightweight 3x3 spatial latent dynamics diagnostics."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any

from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from recon_latents.io import read_json, write_json  # noqa: E402
from run_latent_action_ablations import (  # noqa: E402
    CachedLatentWindowDataset,
    IdentityBaseline,
    VariantSpec,
    choose_device,
    evaluate_all,
    load_trained_model,
    make_subset_thresholds,
    print_summary,
    set_seed,
    summarize_training,
    train_variant,
)


VARIANTS = [
    VariantSpec("no_action_3x3", "no_action_3x3", None),
    VariantSpec("action_film_3x3_dx_dyaw", "action_film_3x3_lite", "dx_dyaw"),
    VariantSpec("action_film_3x3_full", "action_film_3x3_lite", "full"),
]

CONV1X1_BASELINES = {
    "full_h4_test_nmse": 0.449780,
    "no_action_h4_test_nmse": 0.456097,
    "full_turning_heavy_h4_test_nmse": 0.521237,
    "no_action_turning_heavy_h4_test_nmse": 0.521729,
}


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = choose_device(args.device)
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    args.report_path.parent.mkdir(parents=True, exist_ok=True)

    train_one = CachedLatentWindowDataset(args.latent_root, "train", args.history_len, 1)
    val_one = CachedLatentWindowDataset(args.latent_root, "val", args.history_len, 1)
    test_one = CachedLatentWindowDataset(args.latent_root, "test", args.history_len, 1)
    val_roll = CachedLatentWindowDataset(args.latent_root, "val", args.history_len, args.rollout_horizon)
    test_roll = CachedLatentWindowDataset(args.latent_root, "test", args.history_len, args.rollout_horizon)

    train_loader = DataLoader(train_one, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    val_loader = DataLoader(val_one, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    eval_loaders = {
        "one_step": {
            "val": DataLoader(val_one, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers),
            "test": DataLoader(test_one, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers),
        },
        "rollout_h4": {
            "val": DataLoader(val_roll, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers),
            "test": DataLoader(test_roll, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers),
        },
    }
    subset_thresholds = {
        "val": make_subset_thresholds(val_one.all_actions()),
        "test": make_subset_thresholds(test_one.all_actions()),
    }

    trained = {}
    for spec in VARIANTS:
        trained[spec.name] = train_variant(spec, train_loader, val_loader, args, device)

    models: dict[str, dict[str, Any]] = {
        "identity": {"model": IdentityBaseline().to(device), "normalizer": None, "spec": None, "parameter_count": 0}
    }
    models.update({name: load_trained_model(record, device) for name, record in trained.items()})
    evaluation = evaluate_all(models, eval_loaders, subset_thresholds, args, device)
    summary = {
        "latent_root": str(args.latent_root),
        "device": device,
        "history_len": args.history_len,
        "train_horizon": 1,
        "rollout_horizon": args.rollout_horizon,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "hidden_dim": args.hidden_dim,
        "variants": {name: summarize_training(record) for name, record in trained.items()},
        "evaluation": evaluation,
        "conv1x1_baselines": read_conv1x1_baselines(),
    }
    summary["critical_gates"] = critical_gates(summary)
    write_json(args.report_path, summary)
    args.markdown_path.write_text(render_markdown(summary), encoding="utf-8")
    print_summary(summary, args.report_path, args.markdown_path)
    print("critical gates:")
    for model_name, gates in summary["critical_gates"].items():
        print(f"  {model_name}: {gates}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--latent-root", type=Path, default=Path("data/processed/recon_dinov2_vits14_224"))
    parser.add_argument("--history-len", type=int, default=1)
    parser.add_argument("--rollout-horizon", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--hidden-dim", type=int, default=96)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--subset-min-count", type=int, default=16)
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints/recon_latent_3x3"))
    parser.add_argument("--report-path", type=Path, default=Path("reports/recon_dinov2/action_film_3x3_metrics.json"))
    parser.add_argument("--markdown-path", type=Path, default=Path("reports/recon_dinov2/action_film_3x3_summary.md"))
    return parser.parse_args()


def read_conv1x1_baselines() -> dict[str, Any]:
    path = Path("reports/recon_dinov2/action_ablation_metrics.json")
    if not path.exists():
        return {"available": False, "known_values": CONV1X1_BASELINES, "path": str(path)}
    data = read_json(path)
    return {
        "available": True,
        "path": str(path),
        "known_values": CONV1X1_BASELINES,
        "one_step": {
            name: data["evaluation"]["one_step"][name]
            for name in ["identity", "no_action", "dx_dyaw", "full"]
            if name in data["evaluation"]["one_step"]
        },
        "rollout_h4": {
            name: data["evaluation"]["rollout_h4"][name]
            for name in ["identity", "no_action", "dx_dyaw", "full"]
            if name in data["evaluation"]["rollout_h4"]
        },
        "turning_heavy_h4": {
            name: data["evaluation"]["subsets"][name]["rollout_h4"]["test"]["turning_heavy"]
            for name in ["identity", "no_action", "dx_dyaw", "full"]
            if name in data["evaluation"]["subsets"]
        },
    }


def critical_gates(summary: dict[str, Any]) -> dict[str, Any]:
    gates = {}
    evaluation = summary["evaluation"]
    params = evaluation["parameter_counts"]
    latency = evaluation["latency_ms_per_forward"]
    no_action_turn = evaluation["subsets"]["no_action_3x3"]["rollout_h4"]["test"]["turning_heavy"]["metrics"][
        "normalized_mse"
    ]
    for model_name in ["action_film_3x3_dx_dyaw", "action_film_3x3_full"]:
        h4_test = evaluation["rollout_h4"][model_name]["test"]["normalized_mse"]
        turn_h4 = evaluation["subsets"][model_name]["rollout_h4"]["test"]["turning_heavy"]["metrics"][
            "normalized_mse"
        ]
        gates[model_name] = {
            "overall_h4_le_full_conv1x1_0_449780": bool(h4_test <= CONV1X1_BASELINES["full_h4_test_nmse"]),
            "turning_h4_lt_full_conv1x1_0_521237": bool(
                turn_h4 < CONV1X1_BASELINES["full_turning_heavy_h4_test_nmse"]
            ),
            "turning_h4_beats_no_action_3x3": bool(turn_h4 < no_action_turn),
            "strong_turning_pass_le_0_510": bool(turn_h4 <= 0.510),
            "params_le_300k": bool(params[model_name] <= 300_000),
            "latency_ms_per_forward": latency[model_name],
            "overall_h4_test_nmse": h4_test,
            "turning_h4_test_nmse": turn_h4,
            "no_action_3x3_turning_h4_test_nmse": no_action_turn,
        }
    return gates


def render_markdown(summary: dict[str, Any]) -> str:
    evaluation = summary["evaluation"]
    models = ["identity", "no_action_3x3", "action_film_3x3_dx_dyaw", "action_film_3x3_full"]
    lines = [
        "# ActionFiLM3x3Lite Diagnostic",
        "",
        f"Latent root: `{summary['latent_root']}`",
        f"Device: `{summary['device']}`",
        f"Epochs: `{summary['epochs']}`",
        f"Hidden dim: `{summary['hidden_dim']}`",
        "",
        "## One-Step",
        "",
        metric_table(evaluation["one_step"], models, "normalized_mse"),
        "",
        "## H=4 Rollout",
        "",
        metric_table(evaluation["rollout_h4"], models, "normalized_mse"),
        "",
        "## Turning-Heavy H=4",
        "",
        subset_table(evaluation["subsets"], models, "turning_heavy"),
        "",
        "## Strongest-Turn H=4",
        "",
        subset_table(evaluation["subsets"], models, "strongest_turn"),
        "",
        "## Forward Subsets H=4",
        "",
        subset_table(evaluation["subsets"], models, "forward_slow"),
        "",
        subset_table(evaluation["subsets"], models, "forward_fast"),
        "",
        "## Efficiency",
        "",
        efficiency_table(evaluation, models),
        "",
        "## Critical Gates",
        "",
        gates_table(summary["critical_gates"]),
        "",
        "Conv1x1 reference values:",
        "",
        "- full Conv1x1 H=4 test NMSE: 0.449780",
        "- no_action Conv1x1 H=4 test NMSE: 0.456097",
        "- full Conv1x1 turning-heavy H=4 test NMSE: 0.521237",
        "- no_action Conv1x1 turning-heavy H=4 test NMSE: 0.521729",
        "",
    ]
    return "\n".join(lines)


def metric_table(metrics: dict[str, Any], models: list[str], metric: str) -> str:
    lines = ["| model | val | test |", "|---|---:|---:|"]
    for model in models:
        lines.append(f"| {model} | {metrics[model]['val'][metric]:.6f} | {metrics[model]['test'][metric]:.6f} |")
    return "\n".join(lines)


def subset_table(subsets: dict[str, Any], models: list[str], subset: str) -> str:
    lines = [f"### {subset}", "", "| model | count | test H=4 NMSE |", "|---|---:|---:|"]
    for model in models:
        payload = subsets[model]["rollout_h4"]["test"][subset]
        metrics = payload.get("metrics")
        value = "skipped" if not metrics else f"{metrics['normalized_mse']:.6f}"
        lines.append(f"| {model} | {payload['count']} | {value} |")
    return "\n".join(lines)


def efficiency_table(evaluation: dict[str, Any], models: list[str]) -> str:
    lines = ["| model | params | ms / forward |", "|---|---:|---:|"]
    for model in models:
        lines.append(
            f"| {model} | {evaluation['parameter_counts'][model]} | "
            f"{evaluation['latency_ms_per_forward'][model]:.4f} |"
        )
    return "\n".join(lines)


def gates_table(gates: dict[str, Any]) -> str:
    lines = [
        "| model | overall H=4 <= 0.449780 | turning H=4 < 0.521237 | beats no_action_3x3 turning | strong <= 0.510 | params <= 300k |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for model, values in gates.items():
        lines.append(
            f"| {model} | {values['overall_h4_le_full_conv1x1_0_449780']} | "
            f"{values['turning_h4_lt_full_conv1x1_0_521237']} | "
            f"{values['turning_h4_beats_no_action_3x3']} | "
            f"{values['strong_turning_pass_le_0_510']} | {values['params_le_300k']} |"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    main()
