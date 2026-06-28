#!/usr/bin/env python3
"""Audit learned action-affine warp parameters on RECON DINOv2 latents."""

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
sys.path.insert(0, str(Path(__file__).resolve().parent))

from recon_latents import ActionAffineWarpOnly, ActionAffineWarpResidual, ActionNormalizer, count_parameters  # noqa: E402
from recon_latents.io import write_json  # noqa: E402
from run_latent_action_ablations import CachedLatentWindowDataset, make_subset_thresholds  # noqa: E402
from run_latent_warp_diagnostic import (  # noqa: E402
    PARAM_NAMES,
    VariantSpec,
    build_model,
    choose_device,
    prepare_actions,
    stats,
    saturation_percent,
)


VARIANTS = [
    "action_affine_warp_only_dx_dyaw",
    "action_affine_warp_residual_dx_dyaw",
    "action_affine_warp_residual_full",
]


def main() -> None:
    args = parse_args()
    device = choose_device(args.device)
    loaders = {
        split: DataLoader(
            CachedLatentWindowDataset(args.latent_root, split, history_len=1, horizon=1),
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
        )
        for split in args.splits
    }
    thresholds = {
        split: make_subset_thresholds(loaders[split].dataset.all_actions())
        for split in args.splits
    }

    models = {
        name: load_checkpoint(args.checkpoint_root / name / "best.pt", device)
        for name in VARIANTS
    }
    report = {
        "latent_root": str(args.latent_root),
        "checkpoint_root": str(args.checkpoint_root),
        "device": device,
        "note": (
            "PyTorch affine_grid theta maps output coordinates to input coordinates; "
            "parameter signs are interpreted empirically, not physically."
        ),
        "models": {
            name: {
                "checkpoint_path": record["checkpoint_path"],
                "parameter_count": record["parameter_count"],
                "action_preset": record["spec"].action_preset,
                "splits": {
                    split: audit_split(record, loaders[split], thresholds[split], device)
                    for split in args.splits
                },
            }
            for name, record in models.items()
        },
    }
    report["interpretation"] = interpret(report)

    args.json_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.json_path, report)
    args.md_path.write_text(render_markdown(report), encoding="utf-8")
    print_summary(report, args.json_path, args.md_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--latent-root", type=Path, default=Path("data/processed/recon_dinov2_vits14_224"))
    parser.add_argument("--checkpoint-root", type=Path, default=Path("checkpoints/recon_latent_warp"))
    parser.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--splits", nargs="+", default=["val", "test"], choices=["train", "val", "test"])
    parser.add_argument("--json-path", type=Path, default=Path("reports/recon_dinov2/warp_parameter_audit.json"))
    parser.add_argument("--md-path", type=Path, default=Path("reports/recon_dinov2/warp_parameter_audit.md"))
    return parser.parse_args()


def load_checkpoint(path: Path, device: str) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"missing checkpoint: {path}")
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
        "checkpoint_path": str(path),
        "parameter_count": count_parameters(model),
    }


@torch.no_grad()
def audit_split(
    record: dict[str, Any],
    loader: DataLoader,
    thresholds: dict[str, float],
    device: str,
) -> dict[str, Any]:
    model = record["model"]
    params = []
    actions = []
    warp_displacements = []
    correction_norms = []

    for batch in loader:
        z_t = batch["z_t"].to(device=device, dtype=torch.float32)
        full_action = batch["actions"][:, 0].to(device)
        action = prepare_actions(full_action, record["normalizer"], record["spec"])
        actions.append(full_action.detach().cpu().numpy())
        if isinstance(model, ActionAffineWarpOnly):
            z_warp, p, _ = model.warp(z_t, action)
            correction = None
        elif isinstance(model, ActionAffineWarpResidual):
            details = model.forward_with_diagnostics(z_t, action)
            z_warp = details["z_warp"]
            p = details["params"]
            correction = model.alpha * details["correction"]
        else:
            raise TypeError(f"unsupported model type: {type(model)}")
        params.append(p.detach().cpu().numpy())
        warp_displacements.append(norm_per_sample(z_warp - z_t))
        if correction is not None:
            correction_norms.append(norm_per_sample(correction))

    params_arr = np.concatenate(params, axis=0)
    actions_arr = np.concatenate(actions, axis=0)
    warp_norm = np.concatenate(warp_displacements, axis=0)
    correction_norm = (
        np.concatenate(correction_norms, axis=0)
        if correction_norms
        else np.asarray([], dtype=np.float64)
    )
    warp_mag = np.sqrt(params_arr[:, 2] ** 2 + params_arr[:, 3] ** 2)
    groups = make_groups(actions_arr, thresholds)
    return {
        "num_samples": int(len(params_arr)),
        "warp_params": {
            name: stats(params_arr[:, index])
            for index, name in enumerate(PARAM_NAMES)
        },
        "warp_magnitude": stats(warp_mag),
        "saturation_percent": saturation_percent(record["model"], params_arr),
        "correlations": {
            "rotation_dyaw": corr(params_arr[:, 0], actions_arr[:, 2]),
            "abs_rotation_abs_dyaw": corr(np.abs(params_arr[:, 0]), np.abs(actions_arr[:, 2])),
            "tx_dx_local": corr(params_arr[:, 2], actions_arr[:, 0]),
            "ty_dy_local": corr(params_arr[:, 3], actions_arr[:, 1]),
            "warp_magnitude_abs_dyaw": corr(warp_mag, np.abs(actions_arr[:, 2])),
            "warp_magnitude_dx_local": corr(warp_mag, actions_arr[:, 0]),
            "warp_magnitude_abs_dy_local": corr(warp_mag, np.abs(actions_arr[:, 1])),
        },
        "group_warp_magnitude": {
            name: stats(warp_mag[mask])
            for name, mask in groups.items()
        },
        "group_comparisons": {
            "turning_heavy_vs_straight_low_turn": compare_groups(
                warp_mag, groups["turning_heavy"], groups["straight_low_turn"]
            ),
            "forward_fast_vs_forward_slow": compare_groups(
                warp_mag, groups["forward_fast"], groups["forward_slow"]
            ),
        },
        "warp_displacement_norm": stats(warp_norm),
        "residual_correction_scaled_norm": stats(correction_norm),
        "residual_to_warp_norm_ratio_mean": safe_ratio_mean(correction_norm, warp_norm),
    }


def norm_per_sample(tensor: torch.Tensor) -> np.ndarray:
    return torch.linalg.vector_norm(tensor.flatten(1), dim=1).detach().cpu().numpy()


def make_groups(actions: np.ndarray, thresholds: dict[str, float]) -> dict[str, np.ndarray]:
    abs_dyaw = np.abs(actions[:, 2])
    dx = actions[:, 0]
    return {
        "straight_low_turn": abs_dyaw <= thresholds["abs_dyaw_median"],
        "turning_heavy": abs_dyaw >= thresholds["abs_dyaw_p75"],
        "strongest_turn": abs_dyaw >= thresholds["abs_dyaw_p90"],
        "forward_slow": dx <= thresholds["dx_p25"],
        "forward_fast": dx >= thresholds["dx_p75"],
    }


def compare_groups(values: np.ndarray, a_mask: np.ndarray, b_mask: np.ndarray) -> dict[str, float | int | None]:
    if not a_mask.any() or not b_mask.any():
        return {"a_count": int(a_mask.sum()), "b_count": int(b_mask.sum()), "a_mean": None, "b_mean": None, "difference": None}
    a_mean = float(np.mean(values[a_mask]))
    b_mean = float(np.mean(values[b_mask]))
    return {
        "a_count": int(a_mask.sum()),
        "b_count": int(b_mask.sum()),
        "a_mean": a_mean,
        "b_mean": b_mean,
        "difference": float(a_mean - b_mean),
    }


def corr(a: np.ndarray, b: np.ndarray) -> float | None:
    if len(a) < 2 or float(np.std(a)) <= 1e-8 or float(np.std(b)) <= 1e-8:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def safe_ratio_mean(numerator: np.ndarray, denominator: np.ndarray) -> float | None:
    if len(numerator) == 0 or len(denominator) == 0:
        return None
    mask = denominator > 1e-8
    if not mask.any():
        return None
    return float(np.mean(numerator[mask] / denominator[mask]))


def interpret(report: dict[str, Any]) -> dict[str, Any]:
    test = {name: payload["splits"].get("test") for name, payload in report["models"].items()}
    full = test.get("action_affine_warp_residual_full")
    dx_dyaw = test.get("action_affine_warp_residual_dx_dyaw")
    out: dict[str, Any] = {
        "sign_caution": "Do not assign physical signs to affine parameters without empirical calibration.",
        "messages": [],
    }
    if dx_dyaw:
        turn_gap = dx_dyaw["group_comparisons"]["turning_heavy_vs_straight_low_turn"]["difference"]
        out["messages"].append(
            "dx_dyaw residual learns larger warp magnitudes on turning-heavy samples than straight-low-turn samples"
            if turn_gap is not None and turn_gap > 0
            else "dx_dyaw residual does not show larger warp magnitude on turning-heavy samples"
        )
    if full:
        ty_dy = full["correlations"]["ty_dy_local"]
        mag_dy = full["correlations"]["warp_magnitude_abs_dy_local"]
        uses_dy = (ty_dy is not None and abs(ty_dy) >= 0.10) or (mag_dy is not None and abs(mag_dy) >= 0.10)
        out["full_dy_local_assessment"] = {
            "ty_dy_local_corr": ty_dy,
            "warp_magnitude_abs_dy_local_corr": mag_dy,
            "uses_dy_local_meaningfully": bool(uses_dy),
            "summary": (
                "full model shows empirical dy_local coupling through ty or warp magnitude"
                if uses_dy
                else "full model does not show strong dy_local coupling in affine parameters"
            ),
        }
    return out


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Warp Parameter Audit",
        "",
        f"Latent root: `{report['latent_root']}`",
        f"Checkpoint root: `{report['checkpoint_root']}`",
        f"Device: `{report['device']}`",
        "",
        "PyTorch `affine_grid` maps output coordinates to input coordinates; signs below are empirical.",
        "",
    ]
    for split in ["val", "test"]:
        if not any(split in payload["splits"] for payload in report["models"].values()):
            continue
        lines.extend([
            f"## {split} Summary",
            "",
            "| model | warp mag mean | saturation any % | corr(rot, dyaw) | corr(abs rot, abs dyaw) | corr(tx, dx) | corr(ty, dy) | corr(warp mag, abs dyaw) | turn-heavy - straight | residual/warp |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for name, payload in report["models"].items():
            data = payload["splits"].get(split)
            if data is None:
                continue
            comp = data["group_comparisons"]["turning_heavy_vs_straight_low_turn"]
            corr_data = data["correlations"]
            lines.append(
                f"| {name} | {fmt(data['warp_magnitude']['mean'])} | {data['saturation_percent']['any']:.3f} | "
                f"{fmt(corr_data['rotation_dyaw'])} | {fmt(corr_data['abs_rotation_abs_dyaw'])} | "
                f"{fmt(corr_data['tx_dx_local'])} | {fmt(corr_data['ty_dy_local'])} | "
                f"{fmt(corr_data['warp_magnitude_abs_dyaw'])} | {fmt(comp['difference'])} | "
                f"{fmt(data['residual_to_warp_norm_ratio_mean'])} |"
            )
        lines.append("")
    lines.extend([
        "## Interpretation",
        "",
        f"- {report['interpretation']['sign_caution']}",
    ])
    for message in report["interpretation"].get("messages", []):
        lines.append(f"- {message}.")
    full = report["interpretation"].get("full_dy_local_assessment")
    if full:
        lines.append(f"- {full['summary']}.")
    return "\n".join(lines) + "\n"


def fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.6f}"


def print_summary(report: dict[str, Any], json_path: Path, md_path: Path) -> None:
    print("warp parameter audit")
    for name, payload in report["models"].items():
        test = payload["splits"].get("test")
        if not test:
            continue
        print(
            f"  {name}: warp_mag_mean={test['warp_magnitude']['mean']:.6f} "
            f"sat_any={test['saturation_percent']['any']:.3f}% "
            f"corr_mag_abs_dyaw={fmt(test['correlations']['warp_magnitude_abs_dyaw'])}"
        )
    print(f"  wrote JSON: {json_path}")
    print(f"  wrote Markdown: {md_path}")


if __name__ == "__main__":
    main()
