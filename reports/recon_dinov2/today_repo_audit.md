# Today Repo Audit

## Git

- Branch: `main`
- Commit: `98b850927fbd1c0340de7d517bccaf44fc03e78f`
- Dirty status before final commit:

```text
M src/recon_latents/__init__.py
 M src/recon_latents/models.py
?? configs/recon_dinov2/
?? tools/recon/eval_dino_latent_backbone_health.py
?? tools/recon/run_awr_wm_actioncond_v1_a3_tokenlite.py
```

Recent commits:

```text
98b8509 Audit DINO latent backbone compatibility
cf2cfe6 Archive failed experiment code paths
143dcc0 Audit failed experiments and clean workspace
3e514be Evaluate A3 CAGE constrained endpoint sweep
dffafff Evaluate A3 EHMD high-accuracy sweep
ee84984 Evaluate ActionCond-v1 A3 small residual transition
b13d973 Run remote ActionCond-v1 A2 delta cosine sweep
53fe7bc Consolidate ActionCond-v1 H8 baseline decision
9c44bc6 Evaluate ActionCond-v1 A1b mixed path objective
9a8fff4 Evaluate ActionCond-v1 A1 path supervision
53a26a0 Optimize ActionCond-v1 A0 latency
4875aba Add ActionCond-v1 A0-split evaluation
05145ce Document AWR-WM action conditioning audit
7fc33e6 Add H8 action geometry audit
9a1c3de Audit AWR-WM H8 path temporal order sensitivity
b3db715 Extend AWR-WM H8 temporal action diagnostics
718ce06 Add AWR-WM H8 action diagnostics
a3d6719 Run AWR-WM stable rollout diagnostics
3b696ce Benchmark warp inference and strengthen goal ranking diagnostics
50c7c66 Audit warp dynamics and add rollout/ranking diagnostics
```

## Python / PyTorch / GPU

- Local audit Python: `/root/DWM/.venv/bin/python`
- Python: `3.12.3 | packaged by Anaconda, Inc. | (main, May  6 2024, 19:46:43) [GCC 11.2.0]`
- Platform: `Linux-5.15.0-78-generic-x86_64-with-glibc2.35`
- Torch: `2.8.0+cu128`
- CUDA available on training server: `True`
- CUDA version: `12.8`
- GPU: `NVIDIA GeForce RTX 5090`
- nvidia-smi: `NVIDIA GeForce RTX 5090, 32607 MiB, 580.105.08`

## Data / Dataset / Splits

- Latent root: `data/processed/recon_dinov2_vits14_224`
- Dataset class: `src/recon_latents/dataset.py:ReconDinoLatentDataset`
- Cached training dataset: `tools/recon/latent_window_utils.py:CachedLatentWindowDataset`
- Split source: `data/processed/recon_dinov2_vits14_224/splits.json`
- Split counts: `{'train': 64, 'val': 8, 'test': 8}`
- First shard patch_latents: `[121, 16, 16, 384]` `float16`
- First shard actions_continuous: `[120, 3]` `float32`

Batch assertions:

```json
{
  "latent_model_input_equiv_B_384_16_16": true,
  "target_future_B_H_384_16_16": true,
  "actions_B_H_3": true,
  "actioncond_B_H_9": true
}
```

## Model / Train / Eval Entrypoints

- Model code: `src/recon_latents/models.py`
- A0/A3 classes: `ActionAffineWarpResidualActionCondV1A0Split`, `ActionAffineWarpResidualActionCondV1A3Small`, `ActionAffineWarpResidualActionCondV1A3TokenLite`
- A0 train/eval script: `tools/recon/run_awr_wm_actioncond_v1_a0_split.py`
- A3_small script: `tools/recon/run_awr_wm_actioncond_v1_a3_small_residual.py`
- A3_tokenlite script: `tools/recon/run_awr_wm_actioncond_v1_a3_tokenlite.py`
- Health evaluator: `tools/recon/eval_dino_latent_backbone_health.py`
- Config: `configs/recon_dinov2/a3_tokenlite_dwconv_mlp_dim128_b2.yaml`

## Metric Formula

NMSE is computed per step as `mean((pred-target)^2) / clamp(mean(target^2), 1e-8)` over `[C,H,W]`. Path NMSE is the mean over H1..H8. Cosine distance is `1 - cosine_similarity(flatten(pred), flatten(target))`. Latents are not dataset-standardized. ActionCond-v1 features are built from raw actions and then normalized with train-split feature statistics.

## Checkpoint Index

- A3_small_residual: remote checkpoint existed at `checkpoints/recon_awr_wm_actioncond_v1/a3_small_residual/best.pt`; local live checkpoint was missing before remote sync.
- A0_split: `checkpoints/recon_awr_wm_actioncond_v1/a0_split/best.pt`
- E1_mixed_h4_h8: `checkpoints/recon_awr_wm_stable/E1_mixed_h4_h8/best.pt`
- A3_mid_hmix: remote checkpoint present under archived EHMD tree, but not evaluated by mainline loader today.

## Existing recon_dinov2 Report Index Snapshot

```text
reports/recon_dinov2/3x3_sanity_audit.json
reports/recon_dinov2/3x3_sanity_audit.md
reports/recon_dinov2/action_ablation_metrics.json
reports/recon_dinov2/action_ablation_summary.md
reports/recon_dinov2/action_film_3x3_metrics.json
reports/recon_dinov2/action_film_3x3_summary.md
reports/recon_dinov2/action_warp_metrics.json
reports/recon_dinov2/action_warp_reproduce_metrics.json
reports/recon_dinov2/action_warp_reproduce_summary.md
reports/recon_dinov2/action_warp_summary.md
reports/recon_dinov2/audit_summary.json
reports/recon_dinov2/awr_wm_action_conditioning_code_audit.md
reports/recon_dinov2/awr_wm_actioncond_v1_a0_latency_audit.json
reports/recon_dinov2/awr_wm_actioncond_v1_a0_latency_audit.md
reports/recon_dinov2/awr_wm_actioncond_v1_a0_split_report.json
reports/recon_dinov2/awr_wm_actioncond_v1_a0_split_report.md
reports/recon_dinov2/awr_wm_actioncond_v1_a1_path_report.json
reports/recon_dinov2/awr_wm_actioncond_v1_a1_path_report.md
reports/recon_dinov2/awr_wm_actioncond_v1_a1b_mixed_path_report.json
reports/recon_dinov2/awr_wm_actioncond_v1_a1b_mixed_path_report.md
reports/recon_dinov2/awr_wm_actioncond_v1_a2_delta_cos_sweep_report.json
reports/recon_dinov2/awr_wm_actioncond_v1_a2_delta_cos_sweep_report.md
reports/recon_dinov2/awr_wm_actioncond_v1_a3_cage_v1_report.json
reports/recon_dinov2/awr_wm_actioncond_v1_a3_cage_v1_report.md
reports/recon_dinov2/awr_wm_actioncond_v1_a3_ehmd_v1_report.json
reports/recon_dinov2/awr_wm_actioncond_v1_a3_ehmd_v1_report.md
reports/recon_dinov2/awr_wm_actioncond_v1_a3_small_residual_report.json
reports/recon_dinov2/awr_wm_actioncond_v1_a3_small_residual_report.md
reports/recon_dinov2/awr_wm_actioncond_v1_consolidated_decision.md
reports/recon_dinov2/awr_wm_dino_latent_backbone_audit.json
reports/recon_dinov2/awr_wm_dino_latent_backbone_audit.md
reports/recon_dinov2/awr_wm_failure_cases.json
reports/recon_dinov2/awr_wm_failure_cases.md
reports/recon_dinov2/awr_wm_h8_action_diagnostics.json
reports/recon_dinov2/awr_wm_h8_action_diagnostics.md
reports/recon_dinov2/awr_wm_h8_action_geometry_audit.json
reports/recon_dinov2/awr_wm_h8_action_geometry_audit.md
reports/recon_dinov2/awr_wm_h8_action_temporal_order_diagnostics.json
reports/recon_dinov2/awr_wm_h8_action_temporal_order_diagnostics.md
reports/recon_dinov2/awr_wm_h8_path_temporal_order_audit.json
reports/recon_dinov2/awr_wm_h8_path_temporal_order_audit.md
reports/recon_dinov2/awr_wm_norm_drift.json
reports/recon_dinov2/awr_wm_norm_drift.md
reports/recon_dinov2/awr_wm_prediction_audit.json
reports/recon_dinov2/awr_wm_prediction_audit.md
reports/recon_dinov2/awr_wm_stable_acceptance_report.md
reports/recon_dinov2/awr_wm_stable_sweep.json
reports/recon_dinov2/awr_wm_stable_sweep.md
reports/recon_dinov2/baseline_eval_summary.json
reports/recon_dinov2/baseline_metrics.json
reports/recon_dinov2/check_summary.json
reports/recon_dinov2/comprehensive_audit
reports/recon_dinov2/current_best_h8_inference_benchmark.json
reports/recon_dinov2/current_best_h8_inference_benchmark.md
reports/recon_dinov2/current_best_inference_benchmark.json
reports/recon_dinov2/current_best_inference_benchmark.md
reports/recon_dinov2/dino_latent_reading.json
reports/recon_dinov2/dino_latent_reading.md
reports/recon_dinov2/e1_mixed_h4_h8_h8_inference_benchmark.json
reports/recon_dinov2/e1_mixed_h4_h8_h8_inference_benchmark.md
reports/recon_dinov2/e1_mixed_h4_h8_inference_benchmark.json
reports/recon_dinov2/e1_mixed_h4_h8_inference_benchmark.md
reports/recon_dinov2/encode_summary.json
reports/recon_dinov2/environment_audit.md
reports/recon_dinov2/figures
reports/recon_dinov2/goal_ranking_sanity.json
reports/recon_dinov2/goal_ranking_sanity.md
reports/recon_dinov2/goal_ranking_v2.json
reports/recon_dinov2/goal_ranking_v2.md
reports/recon_dinov2/latent_analysis_summary.json
reports/recon_dinov2/latent_warp_fit.json
reports/recon_dinov2/latent_warp_fit.md
reports/recon_dinov2/server_a0_repro_check.json
reports/recon_dinov2/server_a0_repro_check.md
reports/recon_dinov2/today_backbone_tokenlite
reports/recon_dinov2/warp_inference_benchmark.json
reports/recon_dinov2/warp_inference_benchmark.md
reports/recon_dinov2/warp_parameter_audit.json
reports/recon_dinov2/warp_parameter_audit.md
reports/recon_dinov2/warp_rollout_loss_metrics.json
reports/recon_dinov2/warp_rollout_loss_summary.md
reports/recon_dinov2/warp_sanity_audit.json
reports/recon_dinov2/warp_sanity_audit.md
```
