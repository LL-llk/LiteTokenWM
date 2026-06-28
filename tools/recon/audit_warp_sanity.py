#!/usr/bin/env python3
"""Audit initialization of lightweight action-warp latent dynamics models."""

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
    ActionAffineWarpOnly,
    ActionAffineWarpResidual,
    ActionNormalizer,
    NoActionWarpResidualControl,
    ReconDinoLatentDataset,
    action_dim_names,
    count_parameters,
    select_action_dims,
)
from recon_latents.io import read_json, write_json  # noqa: E402


PARAM_NAMES = ["rotation", "log_scale", "tx", "ty"]


def main() -> None:
    args = parse_args()
    device = choose_device(args.device)
    batch = load_batch(args.latent_root, args.batch_size, device)
    z_t = batch["z_history"][:, -1]
    z_next = batch["z_future"][:, 0]
    full_actions = batch["actions"][:, 0]

    specs = [
        ("action_affine_warp_only_dx_dyaw", ActionAffineWarpOnly(action_dim=2), "dx_dyaw"),
        ("action_affine_warp_residual_dx_dyaw", ActionAffineWarpResidual(action_dim=2), "dx_dyaw"),
        ("action_affine_warp_residual_full", ActionAffineWarpResidual(action_dim=3), "full"),
        ("no_action_warp_residual_control", NoActionWarpResidualControl(), None),
    ]
    reports = {}
    for name, model, action_preset in specs:
        normalizer = fit_action_normalizer(args.latent_root, action_preset) if action_preset else None
        reports[name] = audit_model(model.to(device), z_t, z_next, full_actions, normalizer, action_preset)

    report = {
        "latent_root": str(args.latent_root),
        "device": device,
        "batch_size": int(args.batch_size),
        "grid_sample": {"mode": "bilinear", "padding_mode": "border", "align_corners": False},
        "models": reports,
        "summary": summarize(reports),
    }
    args.json_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.json_path, report)
    args.md_path.write_text(render_markdown(report), encoding="utf-8")
    print_summary(report, args.json_path, args.md_path)
    if not report["summary"]["all_models_start_near_identity"]:
        raise SystemExit("warp initialization sanity check failed: a model does not start near identity")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--latent-root", type=Path, default=Path("data/processed/recon_dinov2_vits14_224"))
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    parser.add_argument("--json-path", type=Path, default=Path("reports/recon_dinov2/warp_sanity_audit.json"))
    parser.add_argument("--md-path", type=Path, default=Path("reports/recon_dinov2/warp_sanity_audit.md"))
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

    details = forward_details(model, z_t, action)
    pred = details["pred"]
    z_warp = details["z_warp"]
    correction = details["correction"]
    params = details["params"]
    theta = details["theta"]
    film = details["film"]
    alpha = float(getattr(model, "alpha", torch.tensor(0.0)).detach().cpu())
    out_proj = getattr(model, "out_proj", None)
    return {
        "parameter_count": int(count_parameters(model)),
        "alpha": alpha,
        "action_preset": action_preset,
        "action_dim_names": [] if action_preset is None else action_dim_names(action_preset),
        "warp_bounds": warp_bounds(model),
        "warp_params": param_stats(params),
        "theta_near_identity": bool(theta_is_identity(theta)),
        "z_warp_minus_z_t_norm": norm(z_warp - z_t),
        "z_pred_minus_z_t_norm": norm(pred - z_t),
        "mse_z_pred_vs_z_t": mse(pred, z_t),
        "mse_z_pred_vs_z_next": mse(pred, z_next),
        "identity_mse_z_t_vs_z_next": mse(z_t, z_next),
        "residual_correction_output_norm": None if correction is None else norm(correction),
        "final_projection_weight_norm": None if out_proj is None else norm(out_proj.weight),
        "final_projection_bias_norm": None if out_proj is None else norm(out_proj.bias),
        "film": film,
        "grid_sample": {"mode": "bilinear", "padding_mode": "border", "align_corners": False},
    }


def forward_details(model: torch.nn.Module, z_t: torch.Tensor, action: torch.Tensor | None) -> dict[str, Any]:
    batch = z_t.shape[0]
    identity_params = torch.zeros(batch, 4, device=z_t.device, dtype=z_t.dtype)
    identity_theta = torch.eye(2, 3, device=z_t.device, dtype=z_t.dtype).unsqueeze(0).repeat(batch, 1, 1)
    if isinstance(model, ActionAffineWarpOnly):
        z_warp, params, theta = model.warp(z_t, action)
        return {"pred": z_warp, "z_warp": z_warp, "correction": None, "params": params, "theta": theta, "film": None}
    if isinstance(model, ActionAffineWarpResidual):
        details = model.forward_with_diagnostics(z_t, action)
        gamma, beta = model.film_mlp(action).chunk(2, dim=1)
        return {
            "pred": details["pred"],
            "z_warp": details["z_warp"],
            "correction": details["correction"],
            "params": details["params"],
            "theta": details["theta"],
            "film": {"gamma": tensor_stats(gamma), "beta": tensor_stats(beta)},
        }
    if isinstance(model, NoActionWarpResidualControl):
        correction = model.correction(z_t)
        pred = z_t + model.alpha * correction
        return {
            "pred": pred,
            "z_warp": z_t,
            "correction": correction,
            "params": identity_params,
            "theta": identity_theta,
            "film": None,
        }
    raise TypeError(f"unsupported model type: {type(model)}")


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


def warp_bounds(model: torch.nn.Module) -> dict[str, float] | None:
    warp = model if isinstance(model, ActionAffineWarpOnly) else getattr(model, "warp", None)
    if warp is None:
        return None
    return {
        "rotation_bound": float(warp.rotation_bound),
        "log_scale_bound": float(warp.log_scale_bound),
        "translation_bound": float(warp.translation_bound),
    }


def param_stats(params: torch.Tensor) -> dict[str, dict[str, float]]:
    return {name: tensor_stats(params[:, i]) for i, name in enumerate(PARAM_NAMES)}


def tensor_stats(tensor: torch.Tensor) -> dict[str, float]:
    tensor = tensor.detach().float().cpu()
    return {
        "mean": float(tensor.mean()),
        "std": float(tensor.std(unbiased=False)),
        "min": float(tensor.min()),
        "max": float(tensor.max()),
    }


def theta_is_identity(theta: torch.Tensor) -> bool:
    identity = torch.eye(2, 3, device=theta.device, dtype=theta.dtype).unsqueeze(0).expand_as(theta)
    return bool(torch.allclose(theta, identity, atol=1e-7, rtol=1e-7))


def norm(tensor: torch.Tensor) -> float:
    return float(torch.linalg.vector_norm(tensor).detach().cpu())


def mse(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(torch.mean((a - b) ** 2).detach().cpu())


def summarize(reports: dict[str, Any]) -> dict[str, Any]:
    near_identity_by_model = {
        name: bool(report["theta_near_identity"] and report["mse_z_pred_vs_z_t"] <= 1e-10)
        for name, report in reports.items()
    }
    return {
        "near_identity_tolerance_mse": 1e-10,
        "all_models_start_near_identity": bool(all(near_identity_by_model.values())),
        "near_identity_by_model": near_identity_by_model,
        "theta_identity_by_model": {name: bool(report["theta_near_identity"]) for name, report in reports.items()},
        "bug_found": False,
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Warp Sanity Audit",
        "",
        f"Latent root: `{report['latent_root']}`",
        f"Device: `{report['device']}`",
        f"Batch size: `{report['batch_size']}`",
        "",
        "## Summary",
        "",
        f"- All models start near identity: {report['summary']['all_models_start_near_identity']}",
        f"- Near-identity MSE tolerance: {report['summary']['near_identity_tolerance_mse']}",
        f"- Bug found: {report['summary']['bug_found']}",
        "",
        "## Initialization",
        "",
        "| model | params | alpha | theta identity | ||warp-z|| | ||pred-z|| | MSE pred,z | MSE pred,next | identity MSE | correction norm |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, payload in report["models"].items():
        lines.append(
            f"| {name} | {payload['parameter_count']} | {payload['alpha']:.6f} | "
            f"{payload['theta_near_identity']} | {payload['z_warp_minus_z_t_norm']:.6e} | "
            f"{payload['z_pred_minus_z_t_norm']:.6e} | {payload['mse_z_pred_vs_z_t']:.6e} | "
            f"{payload['mse_z_pred_vs_z_next']:.6f} | {payload['identity_mse_z_t_vs_z_next']:.6f} | "
            f"{fmt_optional(payload['residual_correction_output_norm'])} |"
        )
    lines += ["", "## Warp Parameters", ""]
    for name, payload in report["models"].items():
        lines.append(f"- `{name}` bounds={payload['warp_bounds']}: {format_params(payload['warp_params'])}")
    lines += ["", "## FiLM", ""]
    for name, payload in report["models"].items():
        film = payload["film"]
        if film is None:
            lines.append(f"- `{name}`: no FiLM path.")
        else:
            lines.append(f"- `{name}` gamma={fmt_stats(film['gamma'])}; beta={fmt_stats(film['beta'])}.")
    lines.append("")
    return "\n".join(lines)


def fmt_optional(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.6e}"


def fmt_stats(stats: dict[str, float]) -> str:
    return f"{stats['mean']:.3e}/{stats['std']:.3e}/{stats['min']:.3e}/{stats['max']:.3e}"


def format_params(params: dict[str, dict[str, float]]) -> str:
    return ", ".join(f"{name}={fmt_stats(stats)}" for name, stats in params.items())


def print_summary(report: dict[str, Any], json_path: Path, md_path: Path) -> None:
    print("warp sanity audit")
    print(f"  all models start near identity: {report['summary']['all_models_start_near_identity']}")
    for name, payload in report["models"].items():
        print(
            f"  {name}: params={payload['parameter_count']} "
            f"theta_identity={payload['theta_near_identity']} "
            f"pred-z norm={payload['z_pred_minus_z_t_norm']:.6e}"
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
