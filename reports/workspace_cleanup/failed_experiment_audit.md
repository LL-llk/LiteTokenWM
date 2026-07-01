# Workspace Cleanup and Failed Experiment Audit

Date: 2026-07-01

Scope: workspace cleanup and failed-experiment audit only. No training, large-scale eval, model logic changes, planner/ranking/CEM/MPC changes, report deletion, or checkpoint deletion was performed.

## 1. Git State

- Branch: `main`
- Starting status: clean
- Starting latest commit: `3e514be Evaluate A3 CAGE constrained endpoint sweep`
- Recent commits audited:
  - `3e514be Evaluate A3 CAGE constrained endpoint sweep`
  - `dffafff Evaluate A3 EHMD high-accuracy sweep`
  - `ee84984 Evaluate ActionCond-v1 A3 small residual transition`
  - `b13d973 Run remote ActionCond-v1 A2 delta cosine sweep`
  - `53fe7bc Consolidate ActionCond-v1 H8 baseline decision`
  - `9c44bc6 Evaluate ActionCond-v1 A1b mixed path objective`
  - `9a8fff4 Evaluate ActionCond-v1 A1 path supervision`
  - `53a26a0 Optimize ActionCond-v1 A0 latency`
  - `4875aba Add ActionCond-v1 A0-split evaluation`
  - `05145ce Document AWR-WM action conditioning audit`

Dirty/untracked files at audit start: none.

Read-only audit commands run:

```bash
git status --short
git branch --show-current
git log --oneline -n 20
find reports -maxdepth 4 -type f
find checkpoints outputs runs wandb logs -maxdepth 4 -type f 2>/dev/null || true
find src tools scripts configs docs reports -maxdepth 5 -type f 2>/dev/null || true
grep -R "A3_CAGE|CAGE|ActionCond|A2|AWR|latent baseline|H=4|delta cosine|endpoint" -n reports src tools configs docs scripts 2>/dev/null || true
grep -R "recon_dinov2|awr_wm|cage|action_cond|residual|rollout" -n . --exclude-dir=.git --exclude-dir=.venv --exclude-dir=wandb --exclude-dir=data 2>/dev/null || true
```

## 2. Experiment Inventory

| Experiment | Status | Main Metric | Failure Reason | Report Path | Code Path | Output/Checkpoint Path | Action |
|---|---|---:|---|---|---|---|---|
| RECON DINOv2 latent dataset | keep | 80 trajectories / 5049 frames / 4969 transitions | Not failed; validated dataset and audit baseline. | `reports/recon_dinov2/audit_summary.json`, `reports/recon_dinov2/check_summary.json`, `reports/recon_dinov2/environment_audit.md` | `tools/recon/encode_dinov2.py`, `tools/recon/check_dino_latents.py`, `src/recon_latents/` | `data/processed/recon_dinov2_vits14_224` | Keep; generated data remains ignored. |
| Latent diagnostics | keep | diagnostic only | Not failed; establishes latent smoothness/action stats. | `reports/recon_dinov2/latent_analysis_summary.json` | `tools/recon/analyze_dino_latents.py` | `reports/recon_dinov2/figures/` | Keep reports/code. |
| Minimal latent baseline | superseded | baseline eval | Useful baseline but no longer a main checkpoint. | `reports/recon_dinov2/baseline_eval_summary.json`, `reports/recon_dinov2/baseline_metrics.json` | `tools/recon/train_latent_baseline.py`, `tools/recon/eval_latent_baseline.py`, `src/recon_latents/models.py` | `archive/failed_experiments/generated_outputs/checkpoints/recon_latent_baselines/best.pt` | Archive checkpoint, keep code/report. |
| Action ablations | failed/diagnostic | action sensitivity | Individual action-channel ablations do not define the main model. | `reports/recon_dinov2/action_ablation_summary.md`, `reports/recon_dinov2/action_ablation_metrics.json` | `tools/recon/train_latent_baseline.py`, `tools/recon/eval_latent_baseline.py`, `src/recon_latents/actions.py` | `archive/failed_experiments/generated_outputs/checkpoints/recon_latent_ablations/` | Archive checkpoints, keep code/report. |
| ActionFiLM 3x3 | failed | H4/H8 rollout behavior | Larger 3x3 transition did not become a promoted baseline. | `reports/recon_dinov2/action_film_3x3_summary.md`, `reports/recon_dinov2/3x3_sanity_audit.md` | `tools/recon/audit_3x3_sanity.py`, `src/recon_latents/models.py` | `archive/failed_experiments/generated_outputs/checkpoints/recon_latent_3x3/` | Archive checkpoints, keep code/report. |
| Early action warp variants | superseded/diagnostic | warp rollout metrics | no-action and dx/dyaw variants are diagnostics; full residual and rollout-loss lambda 0.5 superseded them. | `reports/recon_dinov2/action_warp_summary.md`, `reports/recon_dinov2/action_warp_reproduce_summary.md`, `reports/recon_dinov2/warp_rollout_loss_summary.md` | `tools/recon/run_latent_warp_diagnostic.py`, `tools/recon/run_latent_warp_rollout_loss.py`, `src/recon_latents/models.py` | Archived: `action_affine_warp_only_dx_dyaw`, `action_affine_warp_residual_dx_dyaw`, `no_action_warp_residual_control`, `lambda_0_25`; kept: `action_affine_warp_residual_full`, `lambda_0_5` | Archive non-main checkpoints only. |
| AWR-WM stable sweep | partial success | H8 stability | `E1_mixed_h4_h8` selected; `E3_mixed_h4_h8_turn_highdelta` not selected. | `reports/recon_dinov2/awr_wm_stable_sweep.md`, `reports/recon_dinov2/awr_wm_stable_acceptance_report.md` | `tools/recon/run_awr_wm_stable_sweep.py`, `tools/recon/benchmark_warp_inference.py` | Kept: `checkpoints/recon_awr_wm_stable/E1_mixed_h4_h8/best.pt`; archived: `E3_mixed_h4_h8_turn_highdelta/best.pt` | Keep E1, archive E3. |
| AWR-WM H4 sweep | superseded | H4 rollout loss | Older H4 sweep variants superseded by E1/A0 and rollout-loss lambda 0.5. | `reports/recon_dinov2/warp_rollout_loss_summary.md`, `reports/recon_dinov2/current_best_inference_benchmark.md` | `tools/recon/run_latent_warp_rollout_loss.py`, `tools/recon/benchmark_warp_inference.py` | `archive/failed_experiments/generated_outputs/checkpoints/recon_awr_wm_sweep/` | Archive checkpoints, keep code/report. |
| ActionCond-v1 A0_split | accepted main H8 baseline | H8 NMSE 0.524185; path NMSE 0.442822 | Not failed; fixes action-conditioning weakness with cumulative SE(2)+step features. | `reports/recon_dinov2/awr_wm_actioncond_v1_a0_split_report.md`, `reports/recon_dinov2/awr_wm_actioncond_v1_consolidated_decision.md` | `tools/recon/run_awr_wm_actioncond_v1_a0_split.py`, `tools/recon/benchmark_actioncond_v1_latency.py`, `src/recon_latents/models.py` | `checkpoints/recon_awr_wm_actioncond_v1/a0_split/best.pt` | Keep. |
| ActionCond-v1 A1_path | low-value positive ablation | path NMSE +0.204% vs A0 | Below 0.5% path gate; slight early/mid and strongest subset regressions. | `reports/recon_dinov2/awr_wm_actioncond_v1_a1_path_report.md` | `tools/recon/run_awr_wm_actioncond_v1_a1_path.py`, `src/recon_latents/models.py` | `archive/failed_experiments/generated_outputs/checkpoints/recon_awr_wm_actioncond_v1/a1_path/best.pt` | Archive checkpoint, keep code/report. |
| ActionCond-v1 A1b_mixed_path | low-value positive ablation | path NMSE +0.311% vs A0 | H8 improved but path gain below 0.5%; endpoint SE2 to H8 reverse-gap correlation did not improve. | `reports/recon_dinov2/awr_wm_actioncond_v1_a1b_mixed_path_report.md` | `tools/recon/run_awr_wm_actioncond_v1_a1b_mixed_path.py`, `src/recon_latents/models.py` | `archive/failed_experiments/generated_outputs/checkpoints/recon_awr_wm_actioncond_v1/a1b_mixed_path/best.pt` | Archive checkpoint, keep code/report. |
| ActionCond-v1 A2 delta cosine sweep | conditional, not promoted | best H8 NMSE 0.523580; path NMSE 0.443717 | Delta/geometry improved but primary H8/path accuracy did not clear promotion gate. | `reports/recon_dinov2/awr_wm_actioncond_v1_a2_delta_cos_sweep_report.md` | `tools/recon/run_awr_wm_actioncond_v1_a2_delta_cos_sweep.py`, `src/recon_latents/models.py` | Remote/ignored checkpoints not present locally at audit depth. | Keep code/report; no local checkpoint move. |
| ActionCond-v1 A3 small residual | conditional high-accuracy branch | H8 NMSE 0.503871; path NMSE 0.426668 | Accuracy positive, but latency overhead failed lightweight gate. Not a failed artifact; useful high-accuracy reference. | `reports/recon_dinov2/awr_wm_actioncond_v1_a3_small_residual_report.md` | `tools/recon/run_awr_wm_actioncond_v1_a3_small_residual.py`, `src/recon_latents/models.py` | Remote/ignored checkpoint not present locally at audit depth. | Keep code/report. |
| ActionCond-v1 A3_EHMD_v1 | failed | FAIL_HIGH_ACCURACY | Endpoint metrics improved but H8/path accuracy and hard subsets regressed; residual scale gate failed. | `reports/recon_dinov2/awr_wm_actioncond_v1_a3_ehmd_v1_report.md` | `tools/recon/run_awr_wm_actioncond_v1_a3_ehmd_sweep.py`, `src/recon_latents/models.py` | Report references `checkpoints/recon_awr_wm_actioncond_v1/a3_ehmd_v1/...`; not present locally. | Keep code/report; no local checkpoint move. |
| ActionCond-v1 A3_CAGE_v1 | failed | REJECT_ENDPOINT_REGRESSION | Endpoint improved only with unacceptable H8/path or hard-subset regression; no phase 2 variant passed latent filter. | `reports/recon_dinov2/awr_wm_actioncond_v1_a3_cage_v1_report.md` | `tools/recon/run_awr_wm_actioncond_v1_a3_cage_sweep.py`, `src/recon_latents/models.py` | Report references ignored checkpoint paths; not present locally. | Keep code/report; no local checkpoint move. |
| Goal ranking sanity/v2 | keep diagnostic | ranking sanity only | Current report explicitly says not to proceed to planner/ranking/CEM/MPC from ActionCond branch. | `reports/recon_dinov2/goal_ranking_sanity.md`, `reports/recon_dinov2/goal_ranking_v2.md` | `tools/recon/run_goal_ranking_sanity.py`, `tools/recon/run_goal_ranking_v2.py` | uses kept rollout-loss checkpoint where applicable | Keep; no cleanup. |

## 3. Failed Experiment Diagnosis

### A3_CAGE_v1

- Decision in report: `REJECT_ENDPOINT_REGRESSION`.
- Failure mode: endpoint proxy and capacity changes could improve endpoint measures, but not enough variants passed the latent filter; H8/path accuracy remained below the gate and endpoint gradient diagnostics showed conflict with latent gradients.
- Code: `tools/recon/run_awr_wm_actioncond_v1_a3_cage_sweep.py`, `src/recon_latents/models.py`.
- Report: `reports/recon_dinov2/awr_wm_actioncond_v1_a3_cage_v1_report.md`.
- Checkpoints: referenced under `checkpoints/recon_awr_wm_actioncond_v1/a3_cage_v1/...`; no local files found in the current workspace audit.
- Keep code: yes, because it documents the endpoint/proxy failure mode and can reproduce the negative result.
- Archive generated artifacts: no local artifacts were available.
- Delete generated artifacts: no.

### A3_EHMD_v1

- Decision in report: `FAIL_HIGH_ACCURACY`.
- Failure mode: EHMD variants improved endpoint translation/rotation and endpoint SE2 correlation, but regressed H8 NMSE, path NMSE, and hard-subset latent accuracy relative to A3_small_residual.
- Code: `tools/recon/run_awr_wm_actioncond_v1_a3_ehmd_sweep.py`, `src/recon_latents/models.py`.
- Report: `reports/recon_dinov2/awr_wm_actioncond_v1_a3_ehmd_v1_report.md`.
- Checkpoints: report references `checkpoints/recon_awr_wm_actioncond_v1/a3_ehmd_v1/...`; no local files found in the current workspace audit.
- Keep code: yes, because the endpoint/delta weighting failure is a useful negative result.
- Archive generated artifacts: no local artifacts were available.
- Delete generated artifacts: no.

### A2 Delta-Cosine Sweep

- Decision in report: `CONDITIONAL_PASS`, not promoted.
- Failure/low-value reason: best lambda improved delta/geometry sensitivity, but H8/path accuracy did not clear the primary promotion gate; several lambdas worsened H8/path.
- Code: `tools/recon/run_awr_wm_actioncond_v1_a2_delta_cos_sweep.py`, `src/recon_latents/models.py`.
- Report: `reports/recon_dinov2/awr_wm_actioncond_v1_a2_delta_cos_sweep_report.md`.
- Checkpoints: remote or ignored outputs were not present locally at audit depth.
- Keep code: yes, because future A2_from_A0 is explicitly a possible research branch.
- Archive generated artifacts: no local artifacts were available.
- Delete generated artifacts: no.

### A1 Path and A1b Mixed Path

- Decisions in reports: both `CONDITIONAL_PASS`, not promoted.
- Failure/low-value reason: A1 improved path only 0.204% vs A0; A1b improved path 0.311% vs A0. Both missed the 0.5% path gate. A1 slightly regressed early/mid steps and strongest subset; A1b was stronger but still did not improve endpoint SE2 to H8 reverse-gap correlation over A0.
- Code: `tools/recon/run_awr_wm_actioncond_v1_a1_path.py`, `tools/recon/run_awr_wm_actioncond_v1_a1b_mixed_path.py`, `src/recon_latents/models.py`.
- Reports: `reports/recon_dinov2/awr_wm_actioncond_v1_a1_path_report.md`, `reports/recon_dinov2/awr_wm_actioncond_v1_a1b_mixed_path_report.md`.
- Checkpoints archived:
  - `checkpoints/recon_awr_wm_actioncond_v1/a1_path/best.pt` -> `archive/failed_experiments/generated_outputs/checkpoints/recon_awr_wm_actioncond_v1/a1_path/best.pt`
  - `checkpoints/recon_awr_wm_actioncond_v1/a1b_mixed_path/best.pt` -> `archive/failed_experiments/generated_outputs/checkpoints/recon_awr_wm_actioncond_v1/a1b_mixed_path/best.pt`
- Keep code: yes, because these are reproducibility scripts for documented ablations.
- Delete generated artifacts: no.

### AWR-WM E3 / H4 Sweeps

- Failure/low-value reason: E1/A0 became the accepted path; E3 and older H4 sweep checkpoints are superseded and not used as current baselines.
- Code: `tools/recon/run_awr_wm_stable_sweep.py`, `tools/recon/run_latent_warp_rollout_loss.py`, `tools/recon/benchmark_warp_inference.py`.
- Reports: `reports/recon_dinov2/awr_wm_stable_sweep.md`, `reports/recon_dinov2/warp_rollout_loss_summary.md`, `reports/recon_dinov2/current_best_inference_benchmark.md`.
- Checkpoints archived:
  - `checkpoints/recon_awr_wm_stable/E3_mixed_h4_h8_turn_highdelta/best.pt`
  - `checkpoints/recon_awr_wm_sweep/`
  - `checkpoints/recon_latent_warp_rollout_loss/action_affine_warp_residual_full_lambda_0_25/best.pt`
- Checkpoints kept:
  - `checkpoints/recon_awr_wm_stable/E1_mixed_h4_h8/best.pt`
  - `checkpoints/recon_latent_warp_rollout_loss/action_affine_warp_residual_full_lambda_0_5/best.pt`
- Delete generated artifacts: no.

### Early Latent Baseline, 3x3, Ablation, and Warp Diagnostics

- Failure/low-value reason: these were useful stepping stones but are not current mainline H8 ActionCond-v1 methods. Baseline and small ablations help interpret action sensitivity, but their checkpoints do not need to remain in the live checkpoint tree.
- Code: `tools/recon/train_latent_baseline.py`, `tools/recon/eval_latent_baseline.py`, `tools/recon/audit_3x3_sanity.py`, `tools/recon/run_latent_warp_diagnostic.py`, `tools/recon/run_latent_warp_rollout_loss.py`, `src/recon_latents/models.py`, `src/recon_latents/actions.py`.
- Reports: `reports/recon_dinov2/baseline_eval_summary.json`, `reports/recon_dinov2/action_ablation_summary.md`, `reports/recon_dinov2/action_film_3x3_summary.md`, `reports/recon_dinov2/3x3_sanity_audit.md`, `reports/recon_dinov2/action_warp_summary.md`, `reports/recon_dinov2/warp_rollout_loss_summary.md`.
- Checkpoints archived:
  - `checkpoints/recon_latent_baselines/`
  - `checkpoints/recon_latent_ablations/`
  - `checkpoints/recon_latent_3x3/`
  - selected non-main early warp variants.
- Checkpoints kept:
  - `checkpoints/recon_latent_warp/action_affine_warp_residual_full/best.pt`
  - `checkpoints/recon_latent_warp_rollout_loss/action_affine_warp_residual_full_lambda_0_5/best.pt`
- Delete generated artifacts: no.

## 4. Report-to-Code Mapping

| Report | Mentioned Experiment | Train Script | Eval Script | Model Code | Config | Checkpoint/Output |
|---|---|---|---|---|---|---|
| `reports/recon_dinov2/awr_wm_actioncond_v1_a3_cage_v1_report.md` | A3_CAGE_v1 | `tools/recon/run_awr_wm_actioncond_v1_a3_cage_sweep.py` | same script + report metrics | `src/recon_latents/models.py` | none dedicated | referenced ignored `checkpoints/recon_awr_wm_actioncond_v1/a3_cage_v1/...` |
| `reports/recon_dinov2/awr_wm_actioncond_v1_a3_ehmd_v1_report.md` | A3_EHMD_v1 | `tools/recon/run_awr_wm_actioncond_v1_a3_ehmd_sweep.py` | same script + report metrics | `src/recon_latents/models.py` | none dedicated | referenced ignored `checkpoints/recon_awr_wm_actioncond_v1/a3_ehmd_v1/...` |
| `reports/recon_dinov2/awr_wm_actioncond_v1_a3_small_residual_report.md` | A3_small_residual | `tools/recon/run_awr_wm_actioncond_v1_a3_small_residual.py` | same script + latency benchmark | `src/recon_latents/models.py` | none dedicated | remote/ignored checkpoint not present locally |
| `reports/recon_dinov2/awr_wm_actioncond_v1_a2_delta_cos_sweep_report.md` | A2 delta cosine sweep | `tools/recon/run_awr_wm_actioncond_v1_a2_delta_cos_sweep.py` | same script + latency benchmark | `src/recon_latents/models.py` | none dedicated | remote/ignored checkpoint not present locally |
| `reports/recon_dinov2/awr_wm_actioncond_v1_a1_path_report.md` | A1_path | `tools/recon/run_awr_wm_actioncond_v1_a1_path.py` | same script | `src/recon_latents/models.py` | none dedicated | archived `archive/failed_experiments/generated_outputs/checkpoints/recon_awr_wm_actioncond_v1/a1_path/best.pt` |
| `reports/recon_dinov2/awr_wm_actioncond_v1_a1b_mixed_path_report.md` | A1b_mixed_path | `tools/recon/run_awr_wm_actioncond_v1_a1b_mixed_path.py` | same script | `src/recon_latents/models.py` | none dedicated | archived `archive/failed_experiments/generated_outputs/checkpoints/recon_awr_wm_actioncond_v1/a1b_mixed_path/best.pt` |
| `reports/recon_dinov2/awr_wm_actioncond_v1_a0_split_report.md` | A0_split | `tools/recon/run_awr_wm_actioncond_v1_a0_split.py` | `tools/recon/benchmark_actioncond_v1_latency.py` | `src/recon_latents/models.py` | none dedicated | kept `checkpoints/recon_awr_wm_actioncond_v1/a0_split/best.pt` |
| `reports/recon_dinov2/awr_wm_stable_sweep.md` | E1/E3 stable sweep | `tools/recon/run_awr_wm_stable_sweep.py` | `tools/recon/benchmark_warp_inference.py` | `src/recon_latents/models.py` | none dedicated | kept E1, archived E3 |
| `reports/recon_dinov2/warp_rollout_loss_summary.md` | H4 rollout-loss warp variants | `tools/recon/run_latent_warp_rollout_loss.py` | `tools/recon/benchmark_warp_inference.py` | `src/recon_latents/models.py` | none dedicated | kept lambda 0.5, archived lambda 0.25 |
| `reports/recon_dinov2/action_warp_summary.md` | early warp diagnostics | `tools/recon/run_latent_warp_diagnostic.py` | `tools/recon/audit_warp_parameters.py`, `tools/recon/audit_warp_sanity.py` | `src/recon_latents/models.py` | none dedicated | selected non-main variants archived |
| `reports/recon_dinov2/action_film_3x3_summary.md` | ActionFiLM 3x3 | `tools/recon/train_latent_baseline.py` | `tools/recon/eval_latent_baseline.py`, `tools/recon/audit_3x3_sanity.py` | `src/recon_latents/models.py` | none dedicated | archived `recon_latent_3x3/` |
| `reports/recon_dinov2/action_ablation_summary.md` | action-channel ablations | `tools/recon/train_latent_baseline.py` | `tools/recon/eval_latent_baseline.py` | `src/recon_latents/models.py`, `src/recon_latents/actions.py` | none dedicated | archived `recon_latent_ablations/` |
| `reports/recon_dinov2/baseline_eval_summary.json` | minimal latent baseline | `tools/recon/train_latent_baseline.py` | `tools/recon/eval_latent_baseline.py` | `src/recon_latents/models.py` | none dedicated | archived `recon_latent_baselines/best.pt` |

## 5. Files to Keep

Must keep:

- All files under `reports/`, including markdown, JSON, CSV, PNG, and PDF artifacts.
- All reproducibility scripts under `tools/recon/`.
- All model/data code under `src/recon_latents/`.
- All configs under `configs/`.
- All docs under `docs/`.
- Current validated latent data under `data/processed/recon_dinov2_vits14_224` remains ignored and was not touched.
- Current or important predecessor checkpoints:
  - `checkpoints/recon_awr_wm_actioncond_v1/a0_split/best.pt`
  - `checkpoints/recon_awr_wm_stable/E1_mixed_h4_h8/best.pt`
  - `checkpoints/recon_latent_warp/action_affine_warp_residual_full/best.pt`
  - `checkpoints/recon_latent_warp_rollout_loss/action_affine_warp_residual_full_lambda_0_5/best.pt`

Needs manual review before any future deletion:

- Remote/ignored A2/A3/CAGE/EHMD checkpoint trees if they are later copied into this workspace.
- `checkpoints/recon_latent_warp/action_affine_warp_residual_full/best.pt`, retained as an early full-warp reference.
- `reports/recon_dinov2/goal_ranking_*`, retained because they are diagnostics even though planner/ranking changes are paused.

## 6. Files Archived

Archive root: `archive/failed_experiments/generated_outputs/`.

Moved checkpoint/generated-output paths:

- `checkpoints/recon_awr_wm_actioncond_v1/a1_path/best.pt`
- `checkpoints/recon_awr_wm_actioncond_v1/a1b_mixed_path/best.pt`
- `checkpoints/recon_awr_wm_stable/E3_mixed_h4_h8_turn_highdelta/best.pt`
- `checkpoints/recon_awr_wm_sweep/h4_lam0_5_mse/best.pt`
- `checkpoints/recon_awr_wm_sweep/h4_lam0_5_mse_cos0_1/best.pt`
- `checkpoints/recon_awr_wm_sweep/h4_lam0_5_mse_delta0_25/best.pt`
- `checkpoints/recon_awr_wm_sweep/h4_lam1_0_mse/best.pt`
- `checkpoints/recon_latent_3x3/action_film_3x3_dx_dyaw/best.pt`
- `checkpoints/recon_latent_3x3/action_film_3x3_full/best.pt`
- `checkpoints/recon_latent_3x3/no_action_3x3/best.pt`
- `checkpoints/recon_latent_ablations/dx_dyaw/best.pt`
- `checkpoints/recon_latent_ablations/dx_only/best.pt`
- `checkpoints/recon_latent_ablations/dy_only/best.pt`
- `checkpoints/recon_latent_ablations/dyaw_only/best.pt`
- `checkpoints/recon_latent_ablations/full/best.pt`
- `checkpoints/recon_latent_ablations/no_action/best.pt`
- `checkpoints/recon_latent_baselines/best.pt`
- `checkpoints/recon_latent_warp/action_affine_warp_only_dx_dyaw/best.pt`
- `checkpoints/recon_latent_warp/action_affine_warp_residual_dx_dyaw/best.pt`
- `checkpoints/recon_latent_warp/no_action_warp_residual_control/best.pt`
- `checkpoints/recon_latent_warp_rollout_loss/action_affine_warp_residual_full_lambda_0_25/best.pt`

No reports, configs, scripts, source files, datasets, or validated latents were archived.

## 7. Files Deleted

Only cache/OS metadata was deleted:

- `src/recon_latents/__pycache__/`
- `tools/recon/__pycache__/`
- `./.DS_Store`
- `./recon_data/.DS_Store`
- `./recon_data/recon/.DS_Store`

No reports, source files, configs, datasets, checkpoints, latent shards, or experiment logs were deleted.

## 8. Recommended Next Cleanup

Recommended manual-review items:

- Confirm whether archived early checkpoints should remain in `archive/failed_experiments/generated_outputs/` for a grace period or be removed after external backup.
- If remote A2/A3/CAGE/EHMD checkpoints are copied back, archive them under the same tree rather than keeping them in live `checkpoints/`.
- Keep A0_split as the lightweight H8 ActionCond-v1 baseline; keep A3_small_residual as a high-accuracy reference with known latency tradeoff.
- Do not proceed to planner/ranking/CEM/MPC from the failed CAGE/EHMD branch.
- If continuing ActionCond-v1 research, use a new scoped branch and decide in advance whether the objective is H8 accuracy, endpoint geometry, or planner ranking, rather than optimizing all metrics at once.
