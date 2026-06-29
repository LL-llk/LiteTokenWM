#!/usr/bin/env python3
"""Hard-negative offline goal-ranking diagnostics for RECON DINOv2 latents."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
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
from recon_latents.io import write_json  # noqa: E402
from run_latent_action_ablations import CachedLatentWindowDataset, make_subset_thresholds  # noqa: E402
from run_latent_warp_diagnostic import VariantSpec, build_model, prepare_actions  # noqa: E402


@dataclass(frozen=True)
class CandidateSpec:
    name: str
    difficulty: str


CANDIDATES = [
    CandidateSpec("true_sequence", "true"),
    CandidateSpec("zero_sequence", "easy"),
    CandidateSpec("train_mean_sequence", "easy"),
    CandidateSpec("small_gaussian_perturbation", "hard"),
    CandidateSpec("medium_gaussian_perturbation", "medium"),
    CandidateSpec("large_gaussian_perturbation", "easy"),
    CandidateSpec("reversed_true_sequence", "hard"),
    CandidateSpec("same_trajectory_nearby_wrong_segment", "hard"),
    CandidateSpec("same_trajectory_far_wrong_segment", "medium"),
    CandidateSpec("other_trajectory_random_sequence", "easy"),
    CandidateSpec("action_matched_other_sequence", "hard"),
    CandidateSpec("turn_sign_flipped_sequence", "hard"),
    CandidateSpec("dx_scaled_sequence", "hard"),
]
CANDIDATE_NAMES = [candidate.name for candidate in CANDIDATES]
NEGATIVE_NAMES = CANDIDATE_NAMES[1:]
DIFFICULTY_BY_NAME = {candidate.name: candidate.difficulty for candidate in CANDIDATES}
DISTANCE_METRICS = [
    "final_patchwise_cosine",
    "final_global_pooled_cosine",
    "final_latent_mse",
    "final_latent_nmse",
    "sequence_average_patchwise_cosine",
    "combined_score",
]


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = choose_inference_device(args.device)
    record = load_checkpoint(args.checkpoint, device)
    report = {
        "latent_root": str(args.latent_root),
        "checkpoint": str(args.checkpoint),
        "device": device,
        "horizon": args.horizon,
        "candidate_names": CANDIDATE_NAMES,
        "candidate_difficulty": DIFFICULTY_BY_NAME,
        "distance_metrics": DISTANCE_METRICS,
        "model": {
            "variant": record["spec"].name,
            "model": record["spec"].model_name,
            "action_preset": record["spec"].action_preset,
            "parameter_count": record["parameter_count"],
        },
        "splits": {},
    }
    for split in args.splits:
        report["splits"][split] = evaluate_split(args, split, record, device)
    report["selected_metric"] = select_metric_from_val(report)
    report["gates"] = ranking_gates(report)
    report["interpretation"] = interpret(report)

    args.json_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.json_path, report)
    args.md_path.write_text(render_markdown(report), encoding="utf-8")
    print_summary(report, args.json_path, args.md_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--latent-root", type=Path, default=Path("data/processed/recon_dinov2_vits14_224"))
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/recon_latent_warp_rollout_loss/action_affine_warp_residual_full_lambda_0_5/best.pt"))
    parser.add_argument("--horizon", type=int, default=4)
    parser.add_argument("--splits", nargs="+", choices=["train", "val", "test"], default=["val", "test"])
    parser.add_argument("--device", choices=["auto", "cpu", "mps"], default="auto")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--small-noise-std", type=float, default=0.15)
    parser.add_argument("--medium-noise-std", type=float, default=0.50)
    parser.add_argument("--large-noise-std", type=float, default=1.25)
    parser.add_argument("--dx-scale", type=float, default=0.5)
    parser.add_argument("--json-path", type=Path, default=Path("reports/recon_dinov2/goal_ranking_v2.json"))
    parser.add_argument("--md-path", type=Path, default=Path("reports/recon_dinov2/goal_ranking_v2.md"))
    return parser.parse_args()


def choose_inference_device(requested: str) -> str:
    if requested != "auto":
        return requested
    return "mps" if torch.backends.mps.is_available() else "cpu"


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
        "parameter_count": count_parameters(model),
    }


@torch.inference_mode()
def evaluate_split(args: argparse.Namespace, split: str, record: dict[str, Any], device: str) -> dict[str, Any]:
    dataset = CachedLatentWindowDataset(args.latent_root, split, history_len=1, horizon=args.horizon)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    thresholds = make_subset_thresholds(dataset.all_actions())
    action_pool = ActionPool(dataset, args.horizon)
    rng = np.random.default_rng(args.seed + split_offset(split))
    accumulators = {metric: RankingAccumulator(CANDIDATE_NAMES) for metric in DISTANCE_METRICS}
    availability = {name: 0 for name in CANDIDATE_NAMES}

    for batch in loader:
        z_t = batch["z_t"].to(device=device, dtype=torch.float32)
        z_future = batch["z_future"].to(device=device, dtype=torch.float32)
        true_actions = batch["actions"].float().numpy()
        candidates = build_candidates(batch, true_actions, action_pool, record, rng, args)
        for name, values in candidates.items():
            availability[name] += int(len(values))
        distances = rollout_distances(record, z_t, z_future, candidates, device)
        groups = make_window_groups(true_actions, thresholds)
        for metric, matrix in distances.items():
            accumulators[metric].update(matrix, groups)

    candidate_count = len(CANDIDATE_NAMES)
    return {
        "num_windows": int(len(dataset)),
        "thresholds": thresholds,
        "candidate_count": candidate_count,
        "candidate_availability_counts": availability,
        "random_top1_chance": 1.0 / candidate_count,
        "random_top2_chance": 2.0 / candidate_count,
        "random_top3_chance": 3.0 / candidate_count,
        "random_mean_rank": (candidate_count + 1.0) / 2.0,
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
        windows = []
        for trajectory_id, actions in self.by_id.items():
            for start in range(len(actions) - horizon + 1):
                seq = actions[start : start + horizon]
                feature = sequence_feature(seq)
                windows.append((trajectory_id, start, seq.copy(), feature))
        self.window_ids = [item[0] for item in windows]
        self.window_starts = np.asarray([item[1] for item in windows], dtype=np.int64)
        self.window_actions = [item[2] for item in windows]
        self.window_features = np.stack([item[3] for item in windows], axis=0)
        self.feature_scale = np.maximum(self.window_features.std(axis=0), 1e-6)

    def sample_nearby(self, trajectory_id: str, timestep: int) -> np.ndarray:
        actions = self.by_id[trajectory_id]
        max_start = len(actions) - self.horizon
        if max_start <= 0:
            return actions[timestep : timestep + self.horizon].copy()
        candidates = [max(0, timestep - self.horizon), min(max_start, timestep + self.horizon)]
        candidates = [start for start in candidates if start != timestep]
        start = candidates[0] if candidates else (timestep + 1) % (max_start + 1)
        return actions[start : start + self.horizon].copy()

    def sample_far(self, trajectory_id: str, timestep: int) -> np.ndarray:
        actions = self.by_id[trajectory_id]
        max_start = len(actions) - self.horizon
        if max_start <= 0:
            return actions[timestep : timestep + self.horizon].copy()
        endpoints = [0, max_start]
        start = max(endpoints, key=lambda value: abs(value - timestep))
        if start == timestep:
            start = (start + 1) % (max_start + 1)
        return actions[start : start + self.horizon].copy()

    def sample_other_random(self, trajectory_id: str, rng: np.random.Generator) -> np.ndarray:
        choices = [item for item in self.ids if item != trajectory_id]
        other_id = str(rng.choice(choices if choices else self.ids))
        actions = self.by_id[other_id]
        start = int(rng.integers(0, len(actions) - self.horizon + 1))
        return actions[start : start + self.horizon].copy()

    def sample_action_matched_other(self, trajectory_id: str, true_sequence: np.ndarray) -> np.ndarray:
        query = sequence_feature(true_sequence)
        distances = np.linalg.norm((self.window_features - query[None]) / self.feature_scale[None], axis=1)
        same = np.asarray([item == trajectory_id for item in self.window_ids], dtype=bool)
        distances[same] = np.inf
        index = int(np.argmin(distances))
        if not np.isfinite(distances[index]):
            return self.sample_far(trajectory_id, 0)
        return self.window_actions[index].copy()


def sequence_feature(actions: np.ndarray) -> np.ndarray:
    return np.asarray(
        [
            actions[:, 0].mean(),
            actions[:, 0].std(),
            actions[:, 2].mean(),
            np.abs(actions[:, 2]).mean(),
            actions[:, 2].sum(),
        ],
        dtype=np.float32,
    )


def build_candidates(
    batch: dict[str, Any],
    true_actions: np.ndarray,
    action_pool: ActionPool,
    record: dict[str, Any],
    rng: np.random.Generator,
    args: argparse.Namespace,
) -> dict[str, torch.Tensor]:
    batch_size = len(true_actions)
    same_near = np.zeros_like(true_actions)
    same_far = np.zeros_like(true_actions)
    other_random = np.zeros_like(true_actions)
    action_matched = np.zeros_like(true_actions)
    traj_ids = list(batch["trajectory_id"])
    timesteps = batch["timestep"].numpy().astype(int)
    for index in range(batch_size):
        trajectory_id = str(traj_ids[index])
        timestep = int(timesteps[index])
        same_near[index] = action_pool.sample_nearby(trajectory_id, timestep)
        same_far[index] = action_pool.sample_far(trajectory_id, timestep)
        other_random[index] = action_pool.sample_other_random(trajectory_id, rng)
        action_matched[index] = action_pool.sample_action_matched_other(trajectory_id, true_actions[index])

    return {
        "true_sequence": to_tensor(true_actions),
        "zero_sequence": to_tensor(np.zeros_like(true_actions)),
        "train_mean_sequence": to_tensor(train_mean_raw(true_actions, record)),
        "small_gaussian_perturbation": to_tensor(perturb_actions(true_actions, record, args.small_noise_std, rng)),
        "medium_gaussian_perturbation": to_tensor(perturb_actions(true_actions, record, args.medium_noise_std, rng)),
        "large_gaussian_perturbation": to_tensor(perturb_actions(true_actions, record, args.large_noise_std, rng)),
        "reversed_true_sequence": to_tensor(true_actions[:, ::-1].copy()),
        "same_trajectory_nearby_wrong_segment": to_tensor(same_near),
        "same_trajectory_far_wrong_segment": to_tensor(same_far),
        "other_trajectory_random_sequence": to_tensor(other_random),
        "action_matched_other_sequence": to_tensor(action_matched),
        "turn_sign_flipped_sequence": to_tensor(flip_turn_sign(true_actions)),
        "dx_scaled_sequence": to_tensor(scale_dx(true_actions, args.dx_scale)),
    }


def to_tensor(array: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(array.astype(np.float32, copy=False))


def train_mean_raw(true_actions: np.ndarray, record: dict[str, Any]) -> np.ndarray:
    out = np.zeros_like(true_actions, dtype=np.float32)
    indices = action_dim_indices(record["spec"].action_preset)
    mean = np.asarray(record["normalizer"].mean, dtype=np.float32)
    for local_index, action_index in enumerate(indices):
        out[:, :, action_index] = mean[local_index]
    return out


def perturb_actions(true_actions: np.ndarray, record: dict[str, Any], noise_std: float, rng: np.random.Generator) -> np.ndarray:
    out = true_actions.copy()
    indices = action_dim_indices(record["spec"].action_preset)
    selected = true_actions[:, :, indices]
    normed = record["normalizer"].transform(selected)
    normed = normed + rng.normal(0.0, noise_std, size=normed.shape).astype(np.float32)
    out[:, :, indices] = record["normalizer"].inverse_transform(normed)
    return out.astype(np.float32)


def flip_turn_sign(true_actions: np.ndarray) -> np.ndarray:
    out = true_actions.copy()
    out[:, :, 2] *= -1.0
    return out


def scale_dx(true_actions: np.ndarray, scale: float) -> np.ndarray:
    out = true_actions.copy()
    out[:, :, 0] *= scale
    return out


@torch.inference_mode()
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
        final_patch = patchwise_cosine_distance(pred_final, goal)
        sequence_patch = sequence_patchwise_cosine_distance(pred_seq, z_future)
        distances = {
            "final_patchwise_cosine": final_patch,
            "final_global_pooled_cosine": pooled_cosine_distance(pred_final, goal),
            "final_latent_mse": mse_distance(pred_final, goal),
            "final_latent_nmse": nmse_distance(pred_final, goal),
            "sequence_average_patchwise_cosine": sequence_patch,
            "combined_score": 0.5 * final_patch + 0.5 * sequence_patch,
        }
        for metric, values in distances.items():
            matrices[metric].append(values.detach().cpu().numpy())
    return {metric: np.stack(values, axis=1) for metric, values in matrices.items()}


def pooled_cosine_distance(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return 1.0 - F.cosine_similarity(pred.mean(dim=(2, 3)), target.mean(dim=(2, 3)), dim=1)


def patchwise_cosine_distance(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return 1.0 - F.cosine_similarity(pred, target, dim=1).mean(dim=(1, 2))


def sequence_patchwise_cosine_distance(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return 1.0 - F.cosine_similarity(pred, target, dim=2).mean(dim=(1, 2, 3))


def mse_distance(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return torch.mean((pred - target) ** 2, dim=(1, 2, 3))


def nmse_distance(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return mse_distance(pred, target) / torch.mean(target**2, dim=(1, 2, 3)).clamp_min(1e-8)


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
        self.negative_indices = list(range(1, len(candidate_names)))
        self.groups = {name: self._empty() for name in ["all", "turning_heavy", "strongest_turn", "forward_slow", "forward_fast"]}

    def _empty(self) -> dict[str, Any]:
        return {
            "count": 0,
            "top1": 0,
            "top2": 0,
            "top3": 0,
            "rank_sum": 0.0,
            "rr_sum": 0.0,
            "pair_correct": 0,
            "pair_total": 0,
            "candidate_distance_sum": {name: 0.0 for name in self.candidate_names},
            "pair_by_negative": {name: {"correct": 0, "total": 0} for name in NEGATIVE_NAMES},
            "difficulty": {name: {"top1": 0, "pair_correct": 0, "pair_total": 0, "count": 0} for name in ["easy", "medium", "hard"]},
        }

    def update(self, distances: np.ndarray, groups: dict[str, np.ndarray]) -> None:
        true_dist = distances[:, 0]
        ranks = 1 + np.sum(distances[:, 1:] < true_dist[:, None], axis=1)
        pair_correct = true_dist[:, None] < distances[:, 1:]
        for group_name, mask in groups.items():
            if not mask.any():
                continue
            payload = self.groups[group_name]
            selected_ranks = ranks[mask]
            payload["count"] += int(mask.sum())
            payload["top1"] += int(np.sum(selected_ranks == 1))
            payload["top2"] += int(np.sum(selected_ranks <= 2))
            payload["top3"] += int(np.sum(selected_ranks <= 3))
            payload["rank_sum"] += float(np.sum(selected_ranks))
            payload["rr_sum"] += float(np.sum(1.0 / selected_ranks))
            payload["pair_correct"] += int(np.sum(pair_correct[mask]))
            payload["pair_total"] += int(mask.sum()) * len(NEGATIVE_NAMES)
            for index, name in enumerate(self.candidate_names):
                payload["candidate_distance_sum"][name] += float(np.sum(distances[mask, index]))
            for neg_local, neg_name in enumerate(NEGATIVE_NAMES):
                correct = pair_correct[mask, neg_local]
                payload["pair_by_negative"][neg_name]["correct"] += int(np.sum(correct))
                payload["pair_by_negative"][neg_name]["total"] += int(mask.sum())
            for difficulty in ["easy", "medium", "hard"]:
                neg_indices = [i for i, name in enumerate(self.candidate_names) if DIFFICULTY_BY_NAME[name] == difficulty]
                if not neg_indices:
                    continue
                diff_dist = distances[mask][:, neg_indices]
                true_selected = true_dist[mask]
                diff_rank = 1 + np.sum(diff_dist < true_selected[:, None], axis=1)
                diff_correct = true_selected[:, None] < diff_dist
                payload["difficulty"][difficulty]["count"] += int(mask.sum())
                payload["difficulty"][difficulty]["top1"] += int(np.sum(diff_rank == 1))
                payload["difficulty"][difficulty]["pair_correct"] += int(np.sum(diff_correct))
                payload["difficulty"][difficulty]["pair_total"] += int(mask.sum()) * len(neg_indices)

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
                "top3_accuracy": payload["top3"] / count,
                "mean_rank": payload["rank_sum"] / count,
                "mrr": payload["rr_sum"] / count,
                "pairwise_accuracy": payload["pair_correct"] / payload["pair_total"],
                "candidate_mean_distances": {name: total / count for name, total in payload["candidate_distance_sum"].items()},
                "pairwise_by_negative": {
                    name: safe_ratio(values["correct"], values["total"])
                    for name, values in payload["pair_by_negative"].items()
                },
                "difficulty": {
                    name: {
                        "count": values["count"],
                        "top1_accuracy": safe_ratio(values["top1"], values["count"]),
                        "pairwise_accuracy": safe_ratio(values["pair_correct"], values["pair_total"]),
                    }
                    for name, values in payload["difficulty"].items()
                },
            }
        return out


def safe_ratio(num: int, denom: int) -> float | None:
    return None if denom == 0 else num / denom


def select_metric_from_val(report: dict[str, Any]) -> dict[str, Any]:
    val = report["splits"].get("val")
    if val is None:
        return {"metric": DISTANCE_METRICS[0], "reason": "val split unavailable"}
    best_metric = None
    best_score = -float("inf")
    for metric in DISTANCE_METRICS:
        all_group = val["metrics"][metric]["all"]
        score = (
            all_group["pairwise_accuracy"]
            + all_group["top1_accuracy"]
            + all_group["top3_accuracy"]
            + (val["random_mean_rank"] - all_group["mean_rank"]) / val["random_mean_rank"]
        )
        if score > best_score:
            best_score = score
            best_metric = metric
    return {"metric": best_metric, "val_selection_score": float(best_score), "reason": "max composite of val pairwise, top1, top3, and rank improvement"}


def ranking_gates(report: dict[str, Any]) -> dict[str, Any]:
    metric = report["selected_metric"]["metric"]
    gates = {}
    for split, payload in report["splits"].items():
        all_group = payload["metrics"][metric]["all"]
        turning = payload["metrics"][metric]["turning_heavy"]
        hard = all_group["difficulty"]["hard"]
        random_top1 = payload["random_top1_chance"]
        random_top3 = payload["random_top3_chance"]
        top1_clear = all_group["top1_accuracy"] > random_top1 * 1.25 and all_group["top1_accuracy"] > random_top1 + 0.03
        top3_clear = all_group["top3_accuracy"] > random_top3 * 1.15 and all_group["top3_accuracy"] > random_top3 + 0.05
        minimum = (
            top1_clear
            and top3_clear
            and all_group["mean_rank"] < payload["random_mean_rank"]
            and all_group["pairwise_accuracy"] > 0.70
            and (hard["pairwise_accuracy"] or 0.0) > 0.60
            and turning["pairwise_accuracy"] > 0.65
        )
        strong = (
            (all_group["top1_accuracy"] > 0.35 or all_group["top1_accuracy"] > 2.0 * random_top1)
            and all_group["top3_accuracy"] > 0.65
            and all_group["pairwise_accuracy"] > 0.80
            and (hard["pairwise_accuracy"] or 0.0) > 0.70
            and turning["pairwise_accuracy"] > 0.70
        )
        gates[split] = {
            "metric": metric,
            "minimum_pass": bool(minimum),
            "strong_pass": bool(strong),
            "top1_clearly_above_random": bool(top1_clear),
            "top3_meaningfully_above_random": bool(top3_clear),
            "mean_rank_better_than_random": bool(all_group["mean_rank"] < payload["random_mean_rank"]),
            "overall_pairwise_gt_70": bool(all_group["pairwise_accuracy"] > 0.70),
            "hard_pairwise_gt_60": bool((hard["pairwise_accuracy"] or 0.0) > 0.60),
            "turning_pairwise_gt_65": bool(turning["pairwise_accuracy"] > 0.65),
        }
    return gates


def interpret(report: dict[str, Any]) -> dict[str, Any]:
    test_gate = report["gates"].get("test") or report["gates"].get("val")
    if not test_gate or not test_gate["minimum_pass"]:
        decision = "do_not_proceed_to_planner"
        summary = "Ranking v2 failed the minimum gate; do not proceed to CEM/MPC."
    elif test_gate["strong_pass"]:
        decision = "offline_cem_style_diagnostic_allowed"
        summary = "Ranking v2 strongly passed; an offline CEM-style diagnostic can be considered next, still not deployment."
    else:
        decision = "offline_candidate_ranking_prototype_only"
        summary = "Ranking v2 minimum-passed but did not strong-pass; allow only an offline candidate-ranking prototype next."
    return {
        "decision": decision,
        "summary": summary,
        "next_if_weak": ["better DINO-space goal distance", "target_offset/frameskip", "rollout-loss improvements", "action/latent alignment audit"],
    }


def render_markdown(report: dict[str, Any]) -> str:
    metric = report["selected_metric"]["metric"]
    lines = [
        "# Goal-Ranking V2",
        "",
        f"Checkpoint: `{report['checkpoint']}`",
        f"Device: `{report['device']}`",
        f"Horizon: `{report['horizon']}`",
        f"Selected metric from val: `{metric}`",
        f"Selection reason: {report['selected_metric']['reason']}",
        "",
    ]
    for split, payload in report["splits"].items():
        all_group = payload["metrics"][metric]["all"]
        lines.extend([
            f"## {split}",
            "",
            f"Windows: `{payload['num_windows']}`",
            f"Candidates/window: `{payload['candidate_count']}`",
            f"Random top1/top3: `{payload['random_top1_chance']:.6f}` / `{payload['random_top3_chance']:.6f}`",
            "",
            "| group | count | top1 | top2 | top3 | mean rank | MRR | pairwise | hard pairwise |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for group in ["all", "turning_heavy", "strongest_turn", "forward_slow", "forward_fast"]:
            row = payload["metrics"][metric][group]
            if row["count"] == 0:
                continue
            hard = row["difficulty"]["hard"]["pairwise_accuracy"]
            lines.append(
                f"| {group} | {row['count']} | {row['top1_accuracy']:.6f} | {row['top2_accuracy']:.6f} | "
                f"{row['top3_accuracy']:.6f} | {row['mean_rank']:.6f} | {row['mrr']:.6f} | "
                f"{row['pairwise_accuracy']:.6f} | {fmt(hard)} |"
            )
        lines.extend([
            "",
            "### Pairwise By Negative",
            "",
            "| negative | pairwise accuracy | mean distance |",
            "|---|---:|---:|",
        ])
        for name in NEGATIVE_NAMES:
            pair = all_group["pairwise_by_negative"][name]
            dist = all_group["candidate_mean_distances"][name]
            lines.append(f"| {name} | {fmt(pair)} | {dist:.6f} |")
        gate = report["gates"][split]
        lines.extend([
            "",
            f"Minimum pass: `{gate['minimum_pass']}`",
            f"Strong pass: `{gate['strong_pass']}`",
            "",
        ])
    lines.extend([
        "## Metric Comparison On Val",
        "",
        "| metric | top1 | top3 | mean rank | pairwise |",
        "|---|---:|---:|---:|---:|",
    ])
    val = report["splits"].get("val")
    if val:
        for candidate_metric in DISTANCE_METRICS:
            row = val["metrics"][candidate_metric]["all"]
            lines.append(
                f"| {candidate_metric} | {row['top1_accuracy']:.6f} | {row['top3_accuracy']:.6f} | "
                f"{row['mean_rank']:.6f} | {row['pairwise_accuracy']:.6f} |"
            )
    lines.extend([
        "",
        "## Interpretation",
        "",
        report["interpretation"]["summary"],
        "",
        "This remains offline ranking. It is not CEM/MPC and not deployment.",
    ])
    return "\n".join(lines) + "\n"


def fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.6f}"


def print_summary(report: dict[str, Any], json_path: Path, md_path: Path) -> None:
    metric = report["selected_metric"]["metric"]
    print("goal-ranking v2")
    print(f"  selected metric: {metric}")
    for split, gate in report["gates"].items():
        row = report["splits"][split]["metrics"][metric]["all"]
        turn = report["splits"][split]["metrics"][metric]["turning_heavy"]
        hard = row["difficulty"]["hard"]["pairwise_accuracy"]
        print(
            f"  {split}: top1={row['top1_accuracy']:.3f} top3={row['top3_accuracy']:.3f} "
            f"rank={row['mean_rank']:.3f} pair={row['pairwise_accuracy']:.3f} "
            f"hard={hard:.3f} turning={turn['pairwise_accuracy']:.3f} "
            f"min={gate['minimum_pass']} strong={gate['strong_pass']}"
        )
    print(f"  decision: {report['interpretation']['decision']}")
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
