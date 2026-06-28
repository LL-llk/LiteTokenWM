#!/usr/bin/env python3
"""Encode RECON trajectories into frozen DINOv2 patch-latent shards."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np
from PIL import Image

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable: Any, **_: Any) -> Any:
        return iterable

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from recon_latents.actions import DEFAULT_ATOMIC_LABELS, derive_continuous_actions, one_hot_atomic_labels  # noqa: E402
from recon_latents.io import load_recon_trajectories, make_splits, split_for_id, write_json  # noqa: E402


def main() -> None:
    args = parse_args()
    if args.image_size % 14 != 0:
        raise ValueError("--image-size must be a multiple of DINOv2 patch size 14")

    records, skipped = load_recon_trajectories(args.recon_root, args.max_trajectories)
    splits = make_splits([record.trajectory_id for record in records], seed=args.seed)
    split_lookup = split_for_id(splits)
    atomic_vocab = build_atomic_vocab(records)
    print_audit(records, skipped, splits)
    if args.audit_only:
        return

    torch = import_torch()
    device = choose_device(torch, args.device)
    model = load_dinov2(torch, args.dinov2_repo, args.model_name, device)
    if args.download_only:
        print(f"DINOv2 model available: repo={args.dinov2_repo} model={args.model_name}")
        return

    shard_dir = args.output_root / "shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.output_root / "splits.json", splits)

    trajectories: list[dict[str, Any]] = []
    encode_skipped: list[dict[str, Any]] = []
    patch_grid_shape: list[int] | None = None
    latent_dim: int | None = None
    total_frames = 0

    for record in tqdm(records, desc="encoding trajectories"):
        shard_path = shard_dir / f"{record.trajectory_id}.npz"
        if shard_path.exists() and not args.overwrite:
            with np.load(shard_path, allow_pickle=False) as shard:
                shape = shard["patch_latents"].shape
            patch_grid_shape = [int(shape[1]), int(shape[2])]
            latent_dim = int(shape[3])
            trajectories.append(make_traj_metadata(record, split_lookup[record.trajectory_id], shard_path.name, shape))
            total_frames += len(record.image_paths)
            continue

        try:
            patch_latents, cls_latents = encode_record(torch, model, device, record.image_paths, args)
        except Exception as exc:  # noqa: BLE001 - log exact trajectory failure and continue.
            encode_skipped.append({"trajectory_id": record.trajectory_id, "reason": str(exc)})
            continue

        actions_cont = derive_continuous_actions(record.positions, record.yaw)
        actions_atomic, _ = one_hot_atomic_labels(record.action_labels, atomic_vocab)
        save_payload: dict[str, Any] = {
            "patch_latents": patch_latents,
            "actions_continuous": actions_cont,
            "actions_atomic_onehot": actions_atomic,
            "action_labels": np.asarray(record.action_labels, dtype=str),
            "positions": record.positions.astype(np.float32),
            "yaw": record.yaw.astype(np.float32),
            "image_paths": np.asarray([str(path) for path in record.image_paths], dtype=str),
            "trajectory_id": np.asarray(record.trajectory_id),
        }
        if cls_latents is not None:
            save_payload["cls_latents"] = cls_latents
        np.savez(shard_path, **save_payload)

        shape = patch_latents.shape
        patch_grid_shape = [int(shape[1]), int(shape[2])]
        latent_dim = int(shape[3])
        total_frames += int(shape[0])
        trajectories.append(make_traj_metadata(record, split_lookup[record.trajectory_id], shard_path.name, shape))

    metadata = {
        "format": "recon_dinov2_npz_v2",
        "model_name": args.model_name,
        "dinov2_repo": args.dinov2_repo,
        "device": device,
        "image_size": args.image_size,
        "patch_size": 14,
        "patch_grid_shape": patch_grid_shape,
        "latent_dim": latent_dim,
        "dtype": {"patch_latents": "float16", "actions_continuous": "float32"},
        "num_trajectories": len(trajectories),
        "num_frames": total_frames,
        "action_vocabulary": atomic_vocab,
        "action_alignment": "actions_continuous[t] is paired with transition patch_latents[t] -> patch_latents[t+1]",
        "atomic_labels_role": "auxiliary metadata or optional conditioning, not the main action stream",
        "skipped_trajectories": skipped + encode_skipped,
        "preprocessing": {
            "resize": f"RGB images resized to {args.image_size}x{args.image_size} with bicubic interpolation",
            "normalization": "ImageNet/DINOv2 mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]",
            "layout": "patch_latents stored as NHWC",
        },
        "splits_file": "splits.json",
        "trajectories": trajectories,
    }
    write_json(args.output_root / "metadata.json", metadata)
    with (args.output_root / "trajectories.jsonl").open("w", encoding="utf-8") as file:
        for traj in trajectories:
            file.write(json.dumps(traj) + "\n")

    summary = {
        "output_root": str(args.output_root),
        "dinov2_repo": args.dinov2_repo,
        "device": device,
        "num_trajectories": len(trajectories),
        "num_frames": total_frames,
        "patch_grid_shape": patch_grid_shape,
        "latent_dim": latent_dim,
        "estimated_patch_latent_mib": estimate_mib(total_frames, patch_grid_shape, latent_dim),
        "skipped_trajectories": metadata["skipped_trajectories"],
    }
    write_json(Path("reports/recon_dinov2/encode_summary.json"), summary)
    print("DINOv2 encoding complete")
    print(json.dumps(summary, indent=2))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recon-root", type=Path, default=Path("data/raw/recon"))
    parser.add_argument("--output-root", type=Path, default=Path("data/processed/recon_dinov2_vits14_224"))
    parser.add_argument("--model-name", default="dinov2_vits14")
    parser.add_argument(
        "--dinov2-repo",
        default="facebookresearch/dinov2",
        help="Torch Hub repo, optionally pinned as owner/repo:ref_or_commit.",
    )
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    parser.add_argument("--max-trajectories", type=int, default=None)
    parser.add_argument("--include-cls", action="store_true")
    parser.add_argument("--download-only", action="store_true")
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--seed", type=int, default=17)
    return parser.parse_args()


def print_audit(records: list[Any], skipped: list[dict[str, Any]], splits: dict[str, list[str]]) -> None:
    split_counts = {split: len(ids) for split, ids in splits.items()}
    print("RECON input")
    print(f"  usable trajectories: {len(records)}")
    print(f"  usable frames: {sum(len(record.image_paths) for record in records)}")
    print(f"  skipped trajectories: {skipped}")
    print(f"  split counts: {split_counts}")


def build_atomic_vocab(records: list[Any]) -> list[str]:
    labels = sorted({label for record in records for label in record.action_labels})
    return list(DEFAULT_ATOMIC_LABELS) + [label for label in labels if label not in DEFAULT_ATOMIC_LABELS]


def import_torch() -> Any:
    try:
        import torch
    except ImportError as exc:
        raise SystemExit("Encoding requires torch. Install dependencies from requirements-dinov2.txt.") from exc
    return torch


def choose_device(torch: Any, requested: str) -> str:
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_dinov2(torch: Any, dinov2_repo: str, model_name: str, device: str) -> Any:
    model = torch.hub.load(dinov2_repo, model_name)
    model.eval().to(device)
    for param in model.parameters():
        param.requires_grad_(False)
    return model


def encode_record(torch: Any, model: Any, device: str, image_paths: list[Path], args: argparse.Namespace) -> tuple[np.ndarray, np.ndarray | None]:
    patch_batches: list[np.ndarray] = []
    cls_batches: list[np.ndarray] = []
    for start in range(0, len(image_paths), args.batch_size):
        batch_paths = image_paths[start : start + args.batch_size]
        images = [preprocess_image(path, args.image_size) for path in batch_paths]
        batch = torch.from_numpy(np.stack(images, axis=0)).to(device)
        with torch.inference_mode():
            features = model.forward_features(batch)
        patch_tokens, cls_tokens = extract_tokens(features, args.include_cls)
        patch_grid = tokens_to_grid(patch_tokens, args.image_size)
        patch_batches.append(patch_grid.detach().cpu().numpy().astype(np.float16))
        if args.include_cls and cls_tokens is not None:
            cls_batches.append(cls_tokens.detach().cpu().numpy().astype(np.float16))
    patch_latents = np.concatenate(patch_batches, axis=0)
    cls_latents = np.concatenate(cls_batches, axis=0) if cls_batches else None
    return patch_latents, cls_latents


def preprocess_image(path: Path, image_size: int) -> np.ndarray:
    with Image.open(path) as image:
        image = image.convert("RGB").resize((image_size, image_size), Image.BICUBIC)
    arr = np.asarray(image, dtype=np.float32) / 255.0
    mean = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)
    arr = (arr - mean) / std
    return np.transpose(arr, (2, 0, 1))


def extract_tokens(features: Any, include_cls: bool) -> tuple[Any, Any | None]:
    if not isinstance(features, dict):
        raise TypeError(f"expected DINOv2 forward_features dict, got {type(features)!r}")
    if "x_norm_patchtokens" not in features:
        raise KeyError(f"missing x_norm_patchtokens in DINOv2 features; keys={list(features)}")
    cls = features.get("x_norm_clstoken") if include_cls else None
    return features["x_norm_patchtokens"], cls


def tokens_to_grid(patch_tokens: Any, image_size: int) -> Any:
    h_patch = image_size // 14
    w_patch = image_size // 14
    expected = h_patch * w_patch
    if patch_tokens.shape[1] != expected:
        raise ValueError(f"cannot reshape {patch_tokens.shape[1]} tokens into {h_patch}x{w_patch}")
    return patch_tokens.reshape(patch_tokens.shape[0], h_patch, w_patch, patch_tokens.shape[-1])


def make_traj_metadata(record: Any, split: str, shard_file: str, latent_shape: tuple[int, ...]) -> dict[str, Any]:
    return {
        "trajectory_id": record.trajectory_id,
        "split": split,
        "shard_file": shard_file,
        "num_frames": len(record.image_paths),
        "num_transitions": len(record.image_paths) - 1,
        "patch_latents_shape": [int(dim) for dim in latent_shape],
        "source_dir": str(record.path),
    }


def estimate_mib(frames: int, patch_grid_shape: list[int] | None, latent_dim: int | None) -> float:
    if patch_grid_shape is None or latent_dim is None:
        return 0.0
    return float(frames * math.prod(patch_grid_shape) * latent_dim * 2 / (1024**2))


if __name__ == "__main__":
    main()
