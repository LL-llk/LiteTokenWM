#!/usr/bin/env python3
"""Offline goal-ranking sanity check for RECON DINOv2 latent dynamics."""

from __future__ import annotations

import argparse
from pathlib import Path
import random
import sys
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from recon_latents import ActionNormalizer, action_dim_indices, count_parameters  # noqa: E402
from recon_latents.io import read_json, write_json  # noqa: E402
from run_latent_action_ablations import CachedLatentWindowDataset, make_subset_thresholds  # noqa: E402
from run_latent_warp_diagnostic import VariantSpec, build_model, choose_device, prepare_actions  # noqa: E402


CANDIDATE_NAMES = [
    "true_sequence",
    "zero_sequence",
    "shuffled_within_trajectory",
    "shuffled_from_other_trajectory",
    "perturbed_sequence_small",
    "perturbed_sequence_large",
    "reversed_sequence",
]
DISTANCE_METRICS = [
    "pooled_cosine",
    "patchwise_cosine",
    "mse",
    "nmse",
    "sequence_patchwise_cosine",
    "sequence_nmse",
]
PRIMARY_METRIC = "patchwise_cosine"


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = choose_device(args.device)
    checkpoint_path = select_checkpoint(args)
    model_record = load_checkpoint(checkpoint_path, device)
    report = {
        "latent_root": str(args.latent_root),
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_selection": model_record["selection"],
        "device": device,
        "horizon": args.horizon,
        "candidate_names": CANDIDATE_NAMES,
        "distance_metrics": DISTANCE_METRICS,
        "primary_metric": PRIMARY_METRIC,
        "model": {
            "variant": model_record["spec"].name,
            "model": model_record["spec"].model_name,
            "action_preset": model_record["spec"].action_preset,
            "parameter_count": model_record["parameter_count"],
        },
        "splits": {},
    }
    for split in args.split:
        report["splits"][split] = evaluate_split(args, split, model_record, device)
    report["gates"] = ranking_gates(report)
    report["interpretation"] = interpret(report)

    args.json_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.json_path, report)
    args.md_path.write_text(render_markdown(report), encoding="utf-8")
    print_summary(report, args.json_path, args.md_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--latent-root", type=Path, default=Path("data/processed/recon_dinov2_vits14_224"))
    parser.add_argument("--checkpoint-root", type=Path, default=Path("checkpoints/recon_latent_warp"))
    parser.add_argument("--rollout-checkpoint-root", type=Path, default=Path("checkpoints/recon_latent_warp_rollout_loss"))
    parser.add_argument("--rollout-report", type=Path, default=Path("reports/recon_dinov2/warp_rollout_loss_metrics.json"))
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--horizon", type=int, default=4)
    parser.add_argument("--split", nargs="+", default=["val", "test"], choices=["train", "val", "test"])
    parser.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--small-noise-std", type=float, default=0.25)
    parser.add_argument("--large-noise-std", type=float, default=1.0)
    parser.add_argument("--json-path", type=Path, default=Path("reports/recon_dinov2/goal_ranking_sanity.json"))
    parser.add_argument("--md-path", type=Path, default=Path("reports/recon_dinov2/goal_ranking_sanity.md"))
    return parser.parse_args()


def select_checkpoint(args: argparse.Namespace) -> Path:
    if args.checkpoint is not None:
        return args.checkpoint
    if args.rollout_report.exists():
        report = read_json(args.rollout_report)
        candidates = []
        for name, gate in report.get("success_gates", {}).items():
            if not gate.get("overall_pass"):
                continue
            trained = report["trained"][name]
            if trained["model_config"]["variant"] != "action_affine_warp_residual_full":
                continue
            h4 = report["evaluation"]["rollout_h4"][name]["test"]["normalized_mse"]
            candidates.append((float(h4), Path(trained["checkpoint_path"]), name))
        if candidates:
            candidates.sort(key=lambda item: item[0])
            return candidates[0][1]
    return args.checkpoint_root / "action_affine_warp_residual_full" / "best.pt"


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
        "checkpoint": checkpoint,
        "parameter_count": count_parameters(model),
        "selection": {
            "selected_from": str(path),
            "run_name": checkpoint.get("run_name", checkpoint.get("variant")),
            "lambda_rollout": checkpoint.get("lambda_rollout"),
        },
    }


@torch.no_grad()
def evaluate_split(
    args: argparse.Namespace,
    split: str,
    record: dict[str, Any],
    device: str,
) -> dict[str, Any]:
    dataset = CachedLatentWindowDataset(args.latent_root, split, history_len=1, horizon=args.horizon)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    thresholds = make_subset_thresholds(dataset.all_actions())
    action_pool = ActionPool(dataset, args.horizon)
    rng = np.random.default_rng(args.seed + split_offset(split))
    accumulators = {metric: RankingAccumulator(CANDIDATE_NAMES) for metric in DISTANCE_METRICS}

    for batch in loader:
        z_t = batch["z_t"].to(device=device, dtype=torch.float32)
        z_future = batch["z_future"].to(device=device, dtype=torch.float32)
        true_actions = batch["actions"].float()
        candidates = build_candidates(batch, true_actions, action_pool, record, rng, args)
        distances = rollout_distances(record, z_t, z_future, candidates, device)
        groups = make_window_groups(true_actions.numpy(), thresholds)
        for metric, matrix in distances.items():
            accumulators[metric].update(matrix, groups)

    return {
        "num_windows": int(len(dataset)),
        "thresholds": thresholds,
        "candidate_count": len(CANDIDATE_NAMES),
        "random_top1_chance": 1.0 / len(CANDIDATE_NAMES),
        "random_top2_chance": 2.0 / len(CANDIDATE_NAMES),
        "random_mean_rank": (len(CANDIDATE_NAMES) + 1.0) / 2.0,
        "metrics": {metric: acc.compute() for metric, acc in accumulators.items()},
    }


class ActionPool:
    def __init__(self, dataset: CachedLatentWindowDataset, horizon: int) -> None:
        self.horizon = horizon
        self.by_id = {
            record["trajectory_id"]: record["actions"].astype(np.float32, copy=True)
            for record in dataset.trajectories
        }
        self.ids = [key for key, actions in self.by_id.items() if len(actions) >= horizon]

    def sample_same(self, trajectory_id: str, timestep: int, rng: np.random.Generator) -> np.ndarray:
        actions = self.by_id[trajectory_id]
        max_start = len(actions) - self.horizon
        if max_start <= 0:
            return actions[timestep : timestep + self.horizon].copy()
        start = int(rng.integers(0, max_start + 1))
        if start == timestep:
            start = (start + 1) % (max_start + 1)
        return actions[start : start + self.horizon].copy()

    def sample_other(self, trajectory_id: str, rng: np.random.Generator) -> np.ndarray:
        choices = [item for item in self.ids if item != trajectory_id]
        other_id = str(rng.choice(choices if choices else self.ids))
        actions = self.by_id[other_id]
        start = int(rng.integers(0, len(actions) - self.horizon + 1))
        return actions[start : start + self.horizon].copy()


def build_candidates(
    batch: dict[str, Any],
    true_actions: torch.Tensor,
    action_pool: ActionPool,
    record: dict[str, Any],
    rng: np.random.Generator,
    args: argparse.Namespace,
) -> dict[str, torch.Tensor]:
    true_np = true_actions.numpy().astype(np.float32, copy=True)
    batch_size = len(true_np)
    zero = normalized_zero_raw(true_np, record)
    same = np.zeros_like(true_np)
    other = np.zeros_like(true_np)
    traj_ids = list(batch["trajectory_id"])
    timesteps = batch["timestep"].numpy().astype(int)
    for index in range(batch_size):
        same[index] = action_pool.sample_same(str(traj_ids[index]), int(timesteps[index]), rng)
        other[index] = action_pool.sample_other(str(traj_ids[index]), rng)
    return {
        "true_sequence": torch.from_numpy(true_np),
        "zero_sequence": torch.from_numpy(zero),
        "shuffled_within_trajectory": torch.from_numpy(same),
        "shuffled_from_other_trajectory": torch.from_numpy(other),
        "perturbed_sequence_small": torch.from_numpy(perturb_actions(true_np, record, args.small_noise_std, rng)),
        "perturbed_sequence_large": torch.from_numpy(perturb_actions(true_np, record, args.large_noise_std, rng)),
        "reversed_sequence": torch.from_numpy(true_np[:, ::-1].copy()),
    }


def normalized_zero_raw(true_actions: np.ndarray, record: dict[str, Any]) -> np.ndarray:
    out = np.zeros_like(true_actions, dtype=np.float32)
    preset = record["spec"].action_preset
    indices = action_dim_indices(preset)
    mean = np.asarray(record["normalizer"].mean, dtype=np.float32)
    for local_index, action_index in enumerate(indices):
        out[:, :, action_index] = mean[local_index]
    return out


def perturb_actions(
    true_actions: np.ndarray,
    record: dict[str, Any],
    noise_std: float,
    rng: np.random.Generator,
) -> np.ndarray:
    out = true_actions.copy()
    preset = record["spec"].action_preset
    indices = action_dim_indices(preset)
    selected = true_actions[:, :, indices]
    normed = record["normalizer"].transform(selected)
    normed = normed + rng.normal(0.0, noise_std, size=normed.shape).astype(np.float32)
    raw = record["normalizer"].inverse_transform(normed)
    out[:, :, indices] = raw
    return out.astype(np.float32)


@torch.no_grad()
def rollout_distances(
    record: dict[str, Any],
    z_t: torch.Tensor,
    z_future: torch.Tensor,
    candidates: dict[str, torch.Tensor],
    device: str,
) -> dict[str, np.ndarray]:
    matrices = {metric: [] for metric in DISTANCE_METRICS}
    goal = z_future[:, -1]
    for name in CANDIDATE_NAMES:
        raw_actions = candidates[name].to(device)
        actions = prepare_actions(raw_actions, record["normalizer"], record["spec"])
        pred_seq = record["model"].rollout(z_t, actions)
        pred_final = pred_seq[:, -1]
        distances = {
            "pooled_cosine": pooled_cosine_distance(pred_final, goal),
            "patchwise_cosine": patchwise_cosine_distance(pred_final, goal),
            "mse": mse_distance(pred_final, goal),
            "nmse": nmse_distance(pred_final, goal),
            "sequence_patchwise_cosine": sequence_patchwise_cosine_distance(pred_seq, z_future),
            "sequence_nmse": sequence_nmse_distance(pred_seq, z_future),
        }
        for metric, values in distances.items():
            matrices[metric].append(values.detach().cpu().numpy())
    return {
        metric: np.stack(values, axis=1)
        for metric, values in matrices.items()
    }


def pooled_cosine_distance(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    pred_pool = pred.mean(dim=(2, 3))
    target_pool = target.mean(dim=(2, 3))
    return 1.0 - F.cosine_similarity(pred_pool, target_pool, dim=1)


def patchwise_cosine_distance(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return 1.0 - F.cosine_similarity(pred, target, dim=1).mean(dim=(1, 2))


def sequence_patchwise_cosine_distance(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return 1.0 - F.cosine_similarity(pred, target, dim=2).mean(dim=(1, 2, 3))


def mse_distance(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return torch.mean((pred - target) ** 2, dim=(1, 2, 3))


def nmse_distance(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    mse = mse_distance(pred, target)
    denom = torch.mean(target**2, dim=(1, 2, 3)).clamp_min(1e-8)
    return mse / denom


def sequence_nmse_distance(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    mse = torch.mean((pred - target) ** 2, dim=(1, 2, 3, 4))
    denom = torch.mean(target**2, dim=(1, 2, 3, 4)).clamp_min(1e-8)
    return mse / denom


def make_window_groups(actions: np.ndarray, thresholds: dict[str, float]) -> dict[str, np.ndarray]:
    abs_dyaw = np.max(np.abs(actions[:, :, 2]), axis=1)
    mean_dx = np.mean(actions[:, :, 0], axis=1)
    return {
        "all": np.ones(len(actions), dtype=bool),
        "turning_heavy": abs_dyaw >= thresholds["abs_dyaw_p75"],
        "strongest_turn": abs_dyaw >= thresholds["abs_dyaw_p90"],
        "forward_slow": mean_dx <= thresholds["dx_p25"],
        "forward_fast": mean_dx >= thresholds["dx_p75"],
    }


class RankingAccumulator:
    def __init__(self, candidate_names: list[str]) -> None:
        self.candidate_names = candidate_names
        self.groups = {
            name: self._empty()
            for name in ["all", "turning_heavy", "strongest_turn", "forward_slow", "forward_fast"]
        }

    def _empty(self) -> dict[str, Any]:
        return {
            "count": 0,
            "top1": 0,
            "top2": 0,
            "rank_sum": 0.0,
            "reciprocal_rank_sum": 0.0,
            "pair_correct": 0,
            "pair_total": 0,
            "candidate_distance_sum": {name: 0.0 for name in self.candidate_names},
        }

    def update(self, distances: np.ndarray, groups: dict[str, np.ndarray]) -> None:
        true_dist = distances[:, 0]
        ranks = 1 + np.sum(distances[:, 1:] < true_dist[:, None], axis=1)
        pair_correct = np.sum(true_dist[:, None] < distances[:, 1:], axis=1)
        pair_total = len(self.candidate_names) - 1
        for group_name, mask in groups.items():
            if not mask.any():
                continue
            payload = self.groups[group_name]
            selected_ranks = ranks[mask]
            payload["count"] += int(mask.sum())
            payload["top1"] += int(np.sum(selected_ranks == 1))
            payload["top2"] += int(np.sum(selected_ranks <= 2))
            payload["rank_sum"] += float(np.sum(selected_ranks))
            payload["reciprocal_rank_sum"] += float(np.sum(1.0 / selected_ranks))
            payload["pair_correct"] += int(np.sum(pair_correct[mask]))
            payload["pair_total"] += int(mask.sum()) * pair_total
            for index, name in enumerate(self.candidate_names):
                payload["candidate_distance_sum"][name] += float(np.sum(distances[mask, index]))

    def compute(self) -> dict[str, Any]:
        out = {}
        for group_name, payload in self.groups.items():
            count = payload["count"]
            if count == 0:
                out[group_name] = {"count": 0}
                continue
            out[group_name] = {
                "count": count,
                "top1_accuracy": payload["top1"] / count,
                "top2_accuracy": payload["top2"] / count,
                "mean_rank": payload["rank_sum"] / count,
                "mrr": payload["reciprocal_rank_sum"] / count,
                "pairwise_accuracy": payload["pair_correct"] / payload["pair_total"],
                "candidate_mean_distances": {
                    name: total / count
                    for name, total in payload["candidate_distance_sum"].items()
                },
            }
        return out


def ranking_gates(report: dict[str, Any]) -> dict[str, Any]:
    gates = {}
    for split, payload in report["splits"].items():
        primary = payload["metrics"][PRIMARY_METRIC]
        all_group = primary["all"]
        turning = primary["turning_heavy"]
        random_top1 = payload["random_top1_chance"]
        random_rank = payload["random_mean_rank"]
        top1_clearly_above_random = (
            all_group["top1_accuracy"] > random_top1 * 1.25
            and all_group["top1_accuracy"] > random_top1 + 0.03
        )
        minimum = (
            top1_clearly_above_random
            and all_group["mean_rank"] < random_rank
            and all_group["pairwise_accuracy"] > 0.60
            and turning.get("pairwise_accuracy", 0.0) > 0.60
        )
        strong = (
            all_group["top1_accuracy"] > 0.50
            and all_group["pairwise_accuracy"] > 0.70
            and turning.get("pairwise_accuracy", 0.0) > 0.65
        )
        gates[split] = {
            "primary_metric": PRIMARY_METRIC,
            "minimum_pass": bool(minimum),
            "strong_pass": bool(strong),
            "top1_clearly_above_random": bool(top1_clearly_above_random),
            "mean_rank_better_than_random": bool(all_group["mean_rank"] < random_rank),
            "pairwise_gt_60": bool(all_group["pairwise_accuracy"] > 0.60),
            "turning_pairwise_gt_60": bool(turning.get("pairwise_accuracy", 0.0) > 0.60),
        }
    return gates


def interpret(report: dict[str, Any]) -> dict[str, Any]:
    test_gate = report["gates"].get("test") or report["gates"].get("val")
    can_consider_planning_next = bool(test_gate and test_gate["minimum_pass"])
    return {
        "planning_can_be_considered_next": can_consider_planning_next,
        "summary": (
            "Goal-ranking sanity passes the minimum gate; a CEM/MPC candidate-ranking prototype can be considered next, but is not implemented here."
            if can_consider_planning_next
            else "Goal-ranking sanity does not pass; do not proceed to CEM/MPC."
        ),
        "if_failed_next_steps": [
            "target_offset or frameskip",
            "better DINO-space goal distance",
            "multi-step rollout loss",
            "action/latent alignment audit",
        ],
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Goal-Ranking Sanity Check",
        "",
        f"Checkpoint: `{report['checkpoint_path']}`",
        f"Device: `{report['device']}`",
        f"Horizon: `{report['horizon']}`",
        f"Primary metric: `{report['primary_metric']}`",
        "",
    ]
    for split, payload in report["splits"].items():
        primary = payload["metrics"][PRIMARY_METRIC]
        lines.extend([
            f"## {split}",
            "",
            f"Windows: `{payload['num_windows']}`",
            f"Random top-1 chance: `{payload['random_top1_chance']:.6f}`",
            "",
            "| group | count | top1 | top2 | mean rank | MRR | pairwise |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
        for group in ["all", "turning_heavy", "strongest_turn", "forward_slow", "forward_fast"]:
            row = primary[group]
            if row["count"] == 0:
                continue
            lines.append(
                f"| {group} | {row['count']} | {row['top1_accuracy']:.6f} | {row['top2_accuracy']:.6f} | "
                f"{row['mean_rank']:.6f} | {row['mrr']:.6f} | {row['pairwise_accuracy']:.6f} |"
            )
        lines.extend([
            "",
            "### Candidate Mean Distances",
            "",
            "| candidate | patchwise cosine distance |",
            "|---|---:|",
        ])
        for name, value in primary["all"]["candidate_mean_distances"].items():
            lines.append(f"| {name} | {value:.6f} |")
        gate = report["gates"][split]
        lines.extend([
            "",
            f"Minimum pass: `{gate['minimum_pass']}`",
            f"Strong pass: `{gate['strong_pass']}`",
            "",
        ])
    lines.extend([
        "## Interpretation",
        "",
        report["interpretation"]["summary"],
        "",
        "This is still offline ranking, not CEM/MPC execution.",
    ])
    return "\n".join(lines) + "\n"


def print_summary(report: dict[str, Any], json_path: Path, md_path: Path) -> None:
    print("goal-ranking sanity")
    for split, gate in report["gates"].items():
        row = report["splits"][split]["metrics"][PRIMARY_METRIC]["all"]
        turn = report["splits"][split]["metrics"][PRIMARY_METRIC]["turning_heavy"]
        print(
            f"  {split}: top1={row['top1_accuracy']:.3f} mean_rank={row['mean_rank']:.3f} "
            f"pairwise={row['pairwise_accuracy']:.3f} turning_pairwise={turn['pairwise_accuracy']:.3f} "
            f"min_pass={gate['minimum_pass']} strong_pass={gate['strong_pass']}"
        )
    print(f"  planning_next={report['interpretation']['planning_can_be_considered_next']}")
    print(f"  wrote JSON: {json_path}")
    print(f"  wrote Markdown: {md_path}")


def split_offset(split: str) -> int:
    return {"train": 101, "val": 202, "test": 303}[split]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


if __name__ == "__main__":
    main()
