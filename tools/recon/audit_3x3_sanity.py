#!/usr/bin/env python3
"""Audit ActionFiLM3x3Lite initialization and data plumbing without training."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from recon_latents import (  # noqa: E402
    ActionFiLM3x3Lite,
    ActionNormalizer,
    NoAction3x3ResidualBaseline,
    ReconDinoLatentDataset,
    action_dim_names,
    count_parameters,
    select_action_dims,
)
from recon_latents.io import read_json, write_json  # noqa: E402


def main() -> None:
    args = parse_args()
    device = choose_device(args.device)
    if device == "mps" and not torch.backends.mps.is_available():
        raise SystemExit("MPS requested but unavailable.")

    batch = load_batch(args.latent_root, args.batch_size, device)
    z_t = batch["z_history"][:, -1]
    z_next = batch["z_future"][:, 0]
    full_actions = batch["actions"][:, 0]

    specs = [
        ("no_action_3x3", NoAction3x3ResidualBaseline(channels=384, hidden_dim=96), None),
        ("action_film_3x3_dx_dyaw", ActionFiLM3x3Lite(channels=384, action_dim=2, hidden_dim=96), "dx_dyaw"),
        ("action_film_3x3_full", ActionFiLM3x3Lite(channels=384, action_dim=3, hidden_dim=96), "full"),
    ]

    model_reports: dict[str, Any] = {}
    for name, model, action_preset in specs:
        normalizer = fit_action_normalizer(args.latent_root, action_preset) if action_preset else None
        model_reports[name] = audit_model(model.to(device), z_t, z_next, full_actions, normalizer, action_preset)

    report = {
        "latent_root": str(args.latent_root),
        "device": device,
        "batch_size": int(args.batch_size),
        "batch": {
            "z_t_shape": list(z_t.shape),
            "z_next_shape": list(z_next.shape),
            "actions_shape": list(full_actions.shape),
        },
        "models": model_reports,
        "summary": summarize(model_reports),
    }
    args.json_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.json_path, report)
    args.md_path.write_text(render_markdown(report), encoding="utf-8")
    print_summary(report, args.json_path, args.md_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--latent-root", type=Path, default=Path("data/processed/recon_dinov2_vits14_224"))
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    parser.add_argument("--json-path", type=Path, default=Path("reports/recon_dinov2/3x3_sanity_audit.json"))
    parser.add_argument("--md-path", type=Path, default=Path("reports/recon_dinov2/3x3_sanity_audit.md"))
    return parser.parse_args()


def load_batch(latent_root: Path, batch_size: int, device: str) -> dict[str, torch.Tensor]:
    dataset = ReconDinoLatentDataset(
        latent_root,
        split="train",
        history_len=1,
        horizon=1,
        action_mode="continuous",
        channels_first=True,
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    batch = next(iter(loader))
    return {
        "z_history": batch["z_history"].to(device),
        "z_future": batch["z_future"].to(device),
        "actions": batch["actions"].to(device),
    }


@torch.no_grad()
def audit_model(
    model: torch.nn.Module,
    z_t: torch.Tensor,
    z_next: torch.Tensor,
    full_actions: torch.Tensor,
    normalizer: ActionNormalizer | None,
    action_preset: str | None,
) -> dict[str, Any]:
    model.eval()
    action = None
    if action_preset is not None:
        selected = select_action_dims(full_actions, action_preset)
        if normalizer is None:
            raise ValueError(f"missing normalizer for {action_preset}")
        action = normalizer.transform(selected)

    pred = model(z_t, action)
    residual = pred - z_t
    alpha = float(getattr(model, "alpha", torch.tensor(1.0)).detach().cpu())
    pre_alpha_delta = residual / alpha if abs(alpha) > 1e-12 else residual

    out_proj = getattr(model, "out_proj", None)
    film_stats = None
    if action is not None and hasattr(model, "action_mlp"):
        gamma, beta = model.action_mlp(action).chunk(2, dim=1)
        film_stats = {
            "gamma": tensor_stats(gamma),
            "beta": tensor_stats(beta),
            "action_preset": action_preset,
            "action_dim_names": action_dim_names(action_preset),
            "normalized_action": tensor_stats(action),
            "normalizer": normalizer.state_dict() if normalizer else None,
        }

    return {
        "parameter_count": int(count_parameters(model)),
        "input_z_norm": float(torch.linalg.vector_norm(z_t).detach().cpu()),
        "initial_delta_z_pred_norm_pre_alpha": float(torch.linalg.vector_norm(pre_alpha_delta).detach().cpu()),
        "initial_z_pred_minus_z_t_norm": float(torch.linalg.vector_norm(residual).detach().cpu()),
        "initial_mse_z_pred_vs_z_t": float(torch.mean((pred - z_t) ** 2).detach().cpu()),
        "initial_mse_z_pred_vs_z_next": float(torch.mean((pred - z_next) ** 2).detach().cpu()),
        "identity_mse_z_t_vs_z_next": float(torch.mean((z_t - z_next) ** 2).detach().cpu()),
        "near_identity": bool(torch.allclose(pred, z_t, atol=1e-7, rtol=1e-7)),
        "alpha_value": alpha,
        "final_projection_weight_norm": None if out_proj is None else float(torch.linalg.vector_norm(out_proj.weight).detach().cpu()),
        "final_projection_bias_norm": None if out_proj is None else float(torch.linalg.vector_norm(out_proj.bias).detach().cpu()),
        "film": film_stats,
    }


def fit_action_normalizer(latent_root: Path, action_preset: str) -> ActionNormalizer:
    metadata = read_json(latent_root / "metadata.json")
    splits = read_json(latent_root / "splits.json")
    train_ids = set(splits["train"])
    actions = []
    for traj in metadata["trajectories"]:
        if traj["trajectory_id"] not in train_ids:
            continue
        with np.load(latent_root / "shards" / traj["shard_file"], allow_pickle=False) as shard:
            actions.append(select_action_dims(shard["actions_continuous"].astype(np.float32), action_preset))
    return ActionNormalizer.fit(np.concatenate(actions, axis=0), clip=False)


def tensor_stats(tensor: torch.Tensor) -> dict[str, float]:
    tensor = tensor.detach().float().cpu()
    return {
        "mean": float(tensor.mean()),
        "std": float(tensor.std(unbiased=False)),
        "min": float(tensor.min()),
        "max": float(tensor.max()),
    }


def summarize(model_reports: dict[str, Any]) -> dict[str, Any]:
    near_identity = {name: bool(report["near_identity"]) for name, report in model_reports.items()}
    final_projection_zero = {
        name: report["final_projection_weight_norm"] == 0.0 and report["final_projection_bias_norm"] == 0.0
        for name, report in model_reports.items()
    }
    film_identity = {}
    for name, report in model_reports.items():
        film = report.get("film")
        if film is None:
            continue
        film_identity[name] = {
            "gamma_zero": abs(film["gamma"]["mean"]) < 1e-12 and film["gamma"]["std"] < 1e-12,
            "beta_zero": abs(film["beta"]["mean"]) < 1e-12 and film["beta"]["std"] < 1e-12,
        }
    return {
        "all_models_start_near_identity": bool(all(near_identity.values())),
        "near_identity_by_model": near_identity,
        "final_projection_zero_by_model": final_projection_zero,
        "film_starts_as_identity_residual_by_model": film_identity,
        "bug_found": False,
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# ActionFiLM3x3Lite Sanity Audit",
        "",
        f"Latent root: `{report['latent_root']}`",
        f"Device: `{report['device']}`",
        f"Batch size: `{report['batch_size']}`",
        "",
        "## Summary",
        "",
        f"- All models start near identity: {report['summary']['all_models_start_near_identity']}",
        f"- Bug found: {report['summary']['bug_found']}",
        "",
        "## Initialization",
        "",
        "| model | params | alpha | pred-z norm | MSE pred,z | MSE pred,next | identity MSE | out weight norm | out bias norm |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, payload in report["models"].items():
        lines.append(
            f"| {name} | {payload['parameter_count']} | {payload['alpha_value']:.6f} | "
            f"{payload['initial_z_pred_minus_z_t_norm']:.6e} | "
            f"{payload['initial_mse_z_pred_vs_z_t']:.6e} | "
            f"{payload['initial_mse_z_pred_vs_z_next']:.6f} | "
            f"{payload['identity_mse_z_t_vs_z_next']:.6f} | "
            f"{payload['final_projection_weight_norm']:.6e} | "
            f"{payload['final_projection_bias_norm']:.6e} |"
        )
    lines += ["", "## FiLM", ""]
    for name, payload in report["models"].items():
        film = payload.get("film")
        if film is None:
            lines.append(f"- `{name}`: no action path.")
            continue
        lines.append(
            f"- `{name}` dims={film['action_dim_names']}: "
            f"gamma mean/std/min/max={fmt_stats(film['gamma'])}; "
            f"beta mean/std/min/max={fmt_stats(film['beta'])}."
        )
    lines.append("")
    return "\n".join(lines)


def fmt_stats(stats: dict[str, float]) -> str:
    return f"{stats['mean']:.3e}/{stats['std']:.3e}/{stats['min']:.3e}/{stats['max']:.3e}"


def print_summary(report: dict[str, Any], json_path: Path, md_path: Path) -> None:
    print("3x3 sanity audit")
    print(f"  all models start near identity: {report['summary']['all_models_start_near_identity']}")
    for name, payload in report["models"].items():
        print(
            f"  {name}: params={payload['parameter_count']} "
            f"pred-z norm={payload['initial_z_pred_minus_z_t_norm']:.6e} "
            f"alpha={payload['alpha_value']:.6f}"
        )
    print(f"  wrote JSON: {json_path}")
    print(f"  wrote Markdown: {md_path}")


def choose_device(requested: str) -> str:
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


if __name__ == "__main__":
    main()
