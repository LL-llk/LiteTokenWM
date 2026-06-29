#!/usr/bin/env python3
"""Analyze AWR-WM latent norm under-prediction and post-hoc norm corrections."""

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

from recon_latents import ActionNormalizer, count_parameters  # noqa: E402
from recon_latents.io import read_json, write_json  # noqa: E402
from run_latent_action_ablations import CachedLatentWindowDataset, make_subset_thresholds  # noqa: E402
from run_latent_warp_diagnostic import VariantSpec, build_model, prepare_actions  # noqa: E402


CORRECTIONS = ["none", "preserve_initial_norm", "train_mean_norm", "oracle_true_norm"]
SUBSETS = ["all", "turning_heavy", "strongest_turn", "forward_slow", "forward_fast", "high_latent_delta", "low_latent_delta"]


def main() -> None:
    args = parse_args()
    device = choose_device(args.device)
    record = load_checkpoint(args.checkpoint, device)
    train_mean_norm = compute_train_mean_norm(args.latent_root)
    report = {
        "latent_root": str(args.latent_root),
        "checkpoint": str(args.checkpoint),
        "device": device,
        "train_mean_frame_norm": train_mean_norm,
        "model": {
            "variant": record["spec"].name,
            "parameter_count": record["parameter_count"],
        },
        "splits": {},
    }
    for split in args.splits:
        report["splits"][split] = {}
        for horizon in args.horizons:
            dataset = CachedLatentWindowDataset(args.latent_root, split, history_len=1, horizon=horizon)
            if len(dataset) == 0:
                report["splits"][split][f"h{horizon}"] = {"skipped": True, "reason": "no valid windows"}
                continue
            report["splits"][split][f"h{horizon}"] = evaluate_dataset(
                dataset, record, horizon, train_mean_norm, args.batch_size, args.num_workers, device
            )
    report["interpretation"] = interpret(report)
    args.json_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.json_path, report)
    args.md_path.write_text(render_markdown(report), encoding="utf-8")
    print_summary(report, args.json_path, args.md_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--latent-root", type=Path, default=Path("data/processed/recon_dinov2_vits14_224"))
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/recon_latent_warp_rollout_loss/action_affine_warp_residual_full_lambda_0_5/best.pt"))
    parser.add_argument("--horizons", type=int, nargs="+", default=[1, 2, 4, 8, 12])
    parser.add_argument("--splits", nargs="+", choices=["train", "val", "test"], default=["val", "test"])
    parser.add_argument("--device", choices=["auto", "cpu", "mps"], default="auto")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--json-path", type=Path, default=Path("reports/recon_dinov2/awr_wm_norm_drift.json"))
    parser.add_argument("--md-path", type=Path, default=Path("reports/recon_dinov2/awr_wm_norm_drift.md"))
    return parser.parse_args()


def choose_device(requested: str) -> str:
    if requested != "auto":
        return requested
    return "mps" if torch.backends.mps.is_available() else "cpu"


def load_checkpoint(path: Path, device: str) -> dict[str, Any]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    cfg = checkpoint["model_config"]
    spec = VariantSpec(cfg["variant"], cfg["model"], cfg["action_preset"])
    model = build_model(spec, int(cfg["hidden_dim"])).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    normalizer = ActionNormalizer.from_state_dict(checkpoint["action_normalizer"])
    return {"model": model, "normalizer": normalizer, "spec": spec, "parameter_count": count_parameters(model)}


def compute_train_mean_norm(latent_root: Path) -> float:
    metadata = read_json(latent_root / "metadata.json")
    splits = read_json(latent_root / "splits.json")
    train_ids = set(splits["train"])
    norms = []
    for traj in metadata["trajectories"]:
        if traj["trajectory_id"] not in train_ids:
            continue
        with np.load(latent_root / "shards" / traj["shard_file"], allow_pickle=False) as shard:
            z = shard["patch_latents"].astype(np.float32)
            norms.append(np.linalg.norm(z.reshape(len(z), -1), axis=1))
    return float(np.concatenate(norms).mean())


@torch.inference_mode()
def evaluate_dataset(
    dataset: CachedLatentWindowDataset,
    record: dict[str, Any],
    horizon: int,
    train_mean_norm: float,
    batch_size: int,
    num_workers: int,
    device: str,
) -> dict[str, Any]:
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    thresholds = make_subset_thresholds(dataset.all_actions())
    delta_threshold = estimate_final_delta_threshold(dataset, batch_size, num_workers)
    accum = {correction: {subset: [] for subset in SUBSETS} for correction in CORRECTIONS}
    norm_rows = {subset: [] for subset in SUBSETS}

    for batch in loader:
        z_t = batch["z_t"].to(device=device, dtype=torch.float32)
        target = batch["z_future"].to(device=device, dtype=torch.float32)
        actions = prepare_actions(batch["actions"].to(device), record["normalizer"], record["spec"])
        pred = record["model"].rollout(z_t, actions)
        groups = make_groups(batch["actions"].numpy(), z_t, target, thresholds, delta_threshold)
        corrected = {
            "none": pred,
            "preserve_initial_norm": rescale_to_norm(pred, frame_norm(z_t)[:, None]),
            "train_mean_norm": rescale_to_norm(pred, torch.full_like(frame_norm(pred), float(train_mean_norm))),
            "oracle_true_norm": rescale_to_norm(pred, frame_norm(target)),
        }
        norm_payload = norm_metrics(pred, target)
        for subset, mask in groups.items():
            if not mask.any():
                continue
            norm_rows[subset].append(masked_dict(norm_payload, mask))
            for name, tensor in corrected.items():
                accum[name][subset].append(metric_rows(tensor, target, mask))

    return {
        "horizon": horizon,
        "num_windows": len(dataset),
        "final_delta_norm_median": delta_threshold,
        "norm_statistics": {subset: merge_norm_rows(rows) for subset, rows in norm_rows.items()},
        "corrections": {
            correction: {subset: merge_metric_rows(rows) for subset, rows in subsets.items()}
            for correction, subsets in accum.items()
        },
    }


def estimate_final_delta_threshold(dataset: CachedLatentWindowDataset, batch_size: int, num_workers: int) -> float:
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    values = []
    for batch in loader:
        z_t = batch["z_t"].float()
        target = batch["z_future"][:, -1].float()
        values.append(torch.linalg.vector_norm((target - z_t).flatten(1), dim=1).numpy())
    return float(np.median(np.concatenate(values)))


def make_groups(actions: np.ndarray, z_t: torch.Tensor, target: torch.Tensor, thresholds: dict[str, float], delta_threshold: float) -> dict[str, np.ndarray]:
    abs_dyaw = np.max(np.abs(actions[:, :, 2]), axis=1)
    mean_dx = np.mean(actions[:, :, 0], axis=1)
    final_delta = torch.linalg.vector_norm((target[:, -1] - z_t).flatten(1), dim=1).detach().cpu().numpy()
    return {
        "all": np.ones(len(actions), dtype=bool),
        "turning_heavy": abs_dyaw >= thresholds["abs_dyaw_p75"],
        "strongest_turn": abs_dyaw >= thresholds["abs_dyaw_p90"],
        "forward_slow": mean_dx <= thresholds["dx_p25"],
        "forward_fast": mean_dx >= thresholds["dx_p75"],
        "high_latent_delta": final_delta >= delta_threshold,
        "low_latent_delta": final_delta < delta_threshold,
    }


def frame_norm(tensor: torch.Tensor) -> torch.Tensor:
    return torch.linalg.vector_norm(tensor.flatten(-3), dim=-1)


def rescale_to_norm(pred: torch.Tensor, desired_norm: torch.Tensor) -> torch.Tensor:
    current = frame_norm(pred).clamp_min(1e-8)
    scale = desired_norm / current
    return pred * scale[:, :, None, None, None]


def metric_rows(pred: torch.Tensor, target: torch.Tensor, mask: np.ndarray) -> dict[str, np.ndarray]:
    pred_m = pred[mask]
    target_m = target[mask]
    mse = (pred_m - target_m).square().mean(dim=(2, 3, 4))
    nmse = mse / target_m.square().mean(dim=(2, 3, 4)).clamp_min(1e-8)
    cosine = 1.0 - F.cosine_similarity(pred_m, target_m, dim=2).mean(dim=(2, 3))
    return {
        "cumulative_nmse": nmse.mean(dim=1).detach().cpu().numpy(),
        "final_nmse": nmse[:, -1].detach().cpu().numpy(),
        "cumulative_mse": mse.mean(dim=1).detach().cpu().numpy(),
        "cosine": cosine.mean(dim=1).detach().cpu().numpy(),
    }


def norm_metrics(pred: torch.Tensor, target: torch.Tensor) -> dict[str, np.ndarray]:
    pred_norm = frame_norm(pred).detach().cpu().numpy()
    true_norm = frame_norm(target).detach().cpu().numpy()
    ratio = pred_norm / np.maximum(true_norm, 1e-8)
    norm_error = pred_norm - true_norm
    mse = (pred - target).square().mean(dim=(2, 3, 4))
    nmse = (mse / target.square().mean(dim=(2, 3, 4)).clamp_min(1e-8)).detach().cpu().numpy()
    return {
        "pred_norm": pred_norm,
        "true_norm": true_norm,
        "norm_ratio": ratio,
        "norm_error": norm_error,
        "final_nmse": nmse[:, -1],
    }


def masked_dict(payload: dict[str, np.ndarray], mask: np.ndarray) -> dict[str, np.ndarray]:
    return {key: value[mask] for key, value in payload.items()}


def merge_metric_rows(rows: list[dict[str, np.ndarray]]) -> dict[str, Any]:
    if not rows:
        return {"count": 0}
    merged = {key: np.concatenate([row[key] for row in rows], axis=0) for key in rows[0]}
    return {
        "count": int(len(merged["final_nmse"])),
        "cumulative_nmse": stats(merged["cumulative_nmse"]),
        "final_nmse": stats(merged["final_nmse"]),
        "cumulative_mse": stats(merged["cumulative_mse"]),
        "cosine_distance": stats(merged["cosine"]),
    }


def merge_norm_rows(rows: list[dict[str, np.ndarray]]) -> dict[str, Any]:
    if not rows:
        return {"count": 0}
    merged = {key: np.concatenate([row[key] for row in rows], axis=0) for key in rows[0]}
    ratio_final = merged["norm_ratio"][:, -1]
    error_final = merged["norm_error"][:, -1]
    final_nmse = merged["final_nmse"]
    return {
        "count": int(len(final_nmse)),
        "pred_norm_final": stats(merged["pred_norm"][:, -1]),
        "true_norm_final": stats(merged["true_norm"][:, -1]),
        "norm_ratio_final": stats(ratio_final),
        "norm_error_final": stats(error_final),
        "corr_norm_ratio_final_nmse": corr(ratio_final, final_nmse),
        "corr_abs_norm_error_final_nmse": corr(np.abs(error_final), final_nmse),
    }


def stats(values: np.ndarray) -> dict[str, float]:
    values = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(values.mean()),
        "std": float(values.std()),
        "min": float(values.min()),
        "p50": float(np.quantile(values, 0.5)),
        "p90": float(np.quantile(values, 0.9)),
        "max": float(values.max()),
    }


def corr(a: np.ndarray, b: np.ndarray) -> float | None:
    if len(a) < 2 or np.std(a) <= 1e-8 or np.std(b) <= 1e-8:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def interpret(report: dict[str, Any]) -> dict[str, Any]:
    test = report["splits"].get("test", {})
    messages = []
    priority = "low"
    for horizon_key in ["h4", "h8", "h12"]:
        if horizon_key not in test:
            continue
        data = test[horizon_key]
        none = data["corrections"]["none"]["all"]["final_nmse"]["mean"]
        preserve = data["corrections"]["preserve_initial_norm"]["all"]["final_nmse"]["mean"]
        train_mean = data["corrections"]["train_mean_norm"]["all"]["final_nmse"]["mean"]
        oracle = data["corrections"]["oracle_true_norm"]["all"]["final_nmse"]["mean"]
        messages.append(
            f"{horizon_key}: preserve_initial delta={preserve - none:+.6f}, train_mean delta={train_mean - none:+.6f}, oracle delta={oracle - none:+.6f}"
        )
        if oracle < none * 0.95 and min(preserve, train_mean) >= none:
            priority = "medium"
    return {
        "norm_correction_priority": priority,
        "summary": (
            "Oracle norm correction helps more than deployable simple corrections; norm-aware training loss may be worth testing, but post-hoc norm rescaling is not enough."
            if priority == "medium"
            else "Norm correction is not a high-priority standalone fix based on simple post-hoc corrections."
        ),
        "messages": messages,
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# AWR-WM Norm Drift Analysis",
        "",
        f"Checkpoint: `{report['checkpoint']}`",
        f"Device: `{report['device']}`",
        f"Train mean frame norm: `{report['train_mean_frame_norm']:.6f}`",
        "",
        "## Test Summary",
        "",
        "| horizon | correction | cumulative NMSE | final NMSE | cosine |",
        "|---:|---|---:|---:|---:|",
    ]
    for horizon_key, data in report["splits"].get("test", {}).items():
        for correction in CORRECTIONS:
            row = data["corrections"][correction]["all"]
            lines.append(
                f"| {data['horizon']} | {correction} | {row['cumulative_nmse']['mean']:.6f} | "
                f"{row['final_nmse']['mean']:.6f} | {row['cosine_distance']['mean']:.6f} |"
            )
    lines.extend([
        "",
        "## Norm Ratios By Subset",
        "",
        "| horizon | subset | count | final norm ratio | corr(ratio,NMSE) | corr(abs norm err,NMSE) |",
        "|---:|---|---:|---:|---:|---:|",
    ])
    for horizon_key, data in report["splits"].get("test", {}).items():
        for subset in ["all", "turning_heavy", "strongest_turn", "forward_slow", "forward_fast", "high_latent_delta", "low_latent_delta"]:
            row = data["norm_statistics"][subset]
            if row["count"] == 0:
                continue
            lines.append(
                f"| {data['horizon']} | {subset} | {row['count']} | "
                f"{row['norm_ratio_final']['mean']:.6f} | {fmt(row['corr_norm_ratio_final_nmse'])} | "
                f"{fmt(row['corr_abs_norm_error_final_nmse'])} |"
            )
    lines.extend(["", "## Interpretation", "", report["interpretation"]["summary"]])
    lines.extend(f"- {msg}" for msg in report["interpretation"]["messages"])
    return "\n".join(lines) + "\n"


def fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.6f}"


def print_summary(report: dict[str, Any], json_path: Path, md_path: Path) -> None:
    print("AWR-WM norm drift")
    for horizon_key, data in report["splits"].get("test", {}).items():
        none = data["corrections"]["none"]["all"]["final_nmse"]["mean"]
        oracle = data["corrections"]["oracle_true_norm"]["all"]["final_nmse"]["mean"]
        ratio = data["norm_statistics"]["all"]["norm_ratio_final"]["mean"]
        print(f"  test H={data['horizon']}: norm_ratio={ratio:.6f} final_nmse={none:.6f} oracle={oracle:.6f}")
    print("  interpretation:", report["interpretation"]["summary"])
    print(f"  wrote JSON: {json_path}")
    print(f"  wrote Markdown: {md_path}")


if __name__ == "__main__":
    main()
