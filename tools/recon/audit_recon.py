#!/usr/bin/env python3
"""Audit the local RECON trajectory layout."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import sys

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from recon_latents.actions import derive_continuous_actions  # noqa: E402
from recon_latents.io import load_recon_trajectories, make_splits, write_json  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recon-root", type=Path, default=Path("data/raw/recon"))
    parser.add_argument("--max-trajectories", type=int, default=None)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--report-path", type=Path, default=Path("reports/recon_dinov2/audit_summary.json"))
    args = parser.parse_args()

    records, skipped = load_recon_trajectories(args.recon_root, args.max_trajectories)
    splits = make_splits([record.trajectory_id for record in records], seed=args.seed)
    label_hist = Counter(label for record in records for label in record.action_labels)
    image_sizes = Counter()
    lengths = [len(record.image_paths) for record in records]
    action_lengths = []
    for record in records:
        action_lengths.append(len(derive_continuous_actions(record.positions, record.yaw)))
        with Image.open(record.image_paths[0]) as image:
            image_sizes[str(image.size)] += 1

    summary = {
        "recon_root": str(args.recon_root),
        "num_trajectories": len(records),
        "num_frames": int(sum(lengths)),
        "frames_per_trajectory": {
            "min": int(min(lengths)) if lengths else 0,
            "mean": float(sum(lengths) / len(lengths)) if lengths else 0.0,
            "max": int(max(lengths)) if lengths else 0,
        },
        "num_continuous_transitions": int(sum(action_lengths)),
        "image_sizes": dict(image_sizes),
        "atomic_label_histogram": dict(label_hist),
        "skipped_trajectories": skipped,
        "split_counts": {split: len(ids) for split, ids in splits.items()},
        "alignment": "position[t], yaw[t], atomic_labels[t] align with image t; actions_continuous[t] is t -> t+1",
        "timestamp_availability": "not present",
        "goal_availability": "not present; sample future frames when needed",
    }
    write_json(args.report_path, summary)
    print("RECON audit")
    print(f"  root: {args.recon_root}")
    print(f"  trajectories: {summary['num_trajectories']}")
    print(f"  frames: {summary['num_frames']}")
    print(f"  continuous transitions: {summary['num_continuous_transitions']}")
    print(f"  labels: {dict(label_hist)}")
    print(f"  skipped: {skipped}")
    print(f"  split counts: {summary['split_counts']}")
    print(f"  wrote: {args.report_path}")


if __name__ == "__main__":
    main()
