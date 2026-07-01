# Mainline Cleanup Summary

Date: 2026-07-01

This cleanup applies **Mainline First** and **Archive Instead of Delete**. It does not train, evaluate at scale, touch checkpoints, or delete reports.

## Current Mainline

Frozen DINOv2 patch latents -> A3TokenLite -> BaseNormBlend gamma=0.50 -> health evaluator -> acceptance evaluator.

- `A3_small_residual`: stable historical high-accuracy baseline.
- `A3TokenLite`: positive branch and main architecture family.
- `TokenLite_cal_g050`: current promoted backbone and default research-freeze target.
- `native_radial_lam001`: positive ablation retained for future, not default.

## Mainline Files

- `src/recon_latents/actions.py`
- `src/recon_latents/dataset.py`
- `src/recon_latents/io.py`
- `src/recon_latents/models.py`
- `tools/recon/eval_dino_latent_backbone_health.py`
- `tools/recon/benchmark_actioncond_v1_latency.py`
- `tools/recon/run_awr_wm_actioncond_v1_a0_split.py`
- `tools/recon/run_awr_wm_actioncond_v1_a3_small_residual.py`
- `tools/recon/run_awr_wm_actioncond_v1_a3_tokenlite.py`
- `tools/recon/latent_window_utils.py`
- `configs/recon_dinov2/current/a3_tokenlite_dwconv_mlp_dim128_b2.yaml`
- `configs/recon_dinov2/current/a3_tokenlite_calibrated_basenorm_g050.yaml`
- `configs/recon_dinov2/current/a3_tokenlite_native_radial_lam001_norm003.yaml`


## Legacy Files

Legacy code remains available for reproduction and checkpoint/report compatibility.

### Legacy Model Compatibility

- `src/recon_latents/legacy_models.py`

### Legacy Tools

- `tools/recon/legacy/analyze_awr_wm_norm_drift.py`
- `tools/recon/legacy/analyze_latent_warp_fit.py`
- `tools/recon/legacy/audit_warp_parameters.py`
- `tools/recon/legacy/audit_warp_sanity.py`
- `tools/recon/legacy/benchmark_warp_inference.py`
- `tools/recon/legacy/eval_awr_wm_h8_action_diagnostics.py`
- `tools/recon/legacy/eval_h8_action_geometry_audit.py`
- `tools/recon/legacy/eval_latent_baseline.py`
- `tools/recon/legacy/read_dino_latents.py`
- `tools/recon/legacy/run_awr_wm_stable_sweep.py`
- `tools/recon/legacy/run_goal_ranking_sanity.py`
- `tools/recon/legacy/run_goal_ranking_v2.py`
- `tools/recon/legacy/run_latent_warp_diagnostic.py`
- `tools/recon/legacy/run_latent_warp_rollout_loss.py`
- `tools/recon/legacy/run_server_a0_repro_check.py`
- `tools/recon/legacy/train_latent_baseline.py`


### Legacy Configs

- `configs/recon_dinov2/legacy/a3_tokenlite_basenorm_gamma050_lam003.yaml`
- `configs/recon_dinov2/legacy/a3_tokenlite_native_radial_lam003_norm003.yaml`
- `configs/recon_dinov2/legacy/a3_tokenlite_normloss_lam003.yaml`
- `configs/recon_dinov2/legacy/a3_tokenlite_normloss_lam005.yaml`
- `configs/recon_dinov2/legacy/a3_tokenlite_smallblend_g025_radial_lam001_norm003.yaml`


## Moved Files

Moved to `tools/recon/legacy/`:

- `tools/recon/legacy/analyze_awr_wm_norm_drift.py`
- `tools/recon/legacy/analyze_latent_warp_fit.py`
- `tools/recon/legacy/audit_warp_parameters.py`
- `tools/recon/legacy/audit_warp_sanity.py`
- `tools/recon/legacy/benchmark_warp_inference.py`
- `tools/recon/legacy/eval_awr_wm_h8_action_diagnostics.py`
- `tools/recon/legacy/eval_h8_action_geometry_audit.py`
- `tools/recon/legacy/eval_latent_baseline.py`
- `tools/recon/legacy/read_dino_latents.py`
- `tools/recon/legacy/run_awr_wm_stable_sweep.py`
- `tools/recon/legacy/run_goal_ranking_sanity.py`
- `tools/recon/legacy/run_goal_ranking_v2.py`
- `tools/recon/legacy/run_latent_warp_diagnostic.py`
- `tools/recon/legacy/run_latent_warp_rollout_loss.py`
- `tools/recon/legacy/run_server_a0_repro_check.py`
- `tools/recon/legacy/train_latent_baseline.py`

Moved to `configs/recon_dinov2/legacy/`:

- `configs/recon_dinov2/legacy/a3_tokenlite_basenorm_gamma050_lam003.yaml`
- `configs/recon_dinov2/legacy/a3_tokenlite_native_radial_lam003_norm003.yaml`
- `configs/recon_dinov2/legacy/a3_tokenlite_normloss_lam003.yaml`
- `configs/recon_dinov2/legacy/a3_tokenlite_normloss_lam005.yaml`
- `configs/recon_dinov2/legacy/a3_tokenlite_smallblend_g025_radial_lam001_norm003.yaml`

Moved to `configs/recon_dinov2/current/`:

- `configs/recon_dinov2/current/a3_tokenlite_dwconv_mlp_dim128_b2.yaml`
- `configs/recon_dinov2/current/a3_tokenlite_calibrated_basenorm_g050.yaml`
- `configs/recon_dinov2/current/a3_tokenlite_native_radial_lam001_norm003.yaml`

## Models.py Cleanup

`src/recon_latents/models.py` now contains the mainline modeling stack only: affine warp, ActionCond-v1 A0/A3, TokenLite, BaseNormBlend, native-radial support through the TokenLite training/eval path, and parameter counting.

Legacy classes were moved to `src/recon_latents/legacy_models.py` while remaining exported by `recon_latents.__init__` for old scripts and checkpoint utilities:

- `IdentityBaseline`
- `NoActionResidualBaseline`
- `Conv1x1FiLMResidualBaseline`
- `NoActionWarpResidualControl`
- `ActionAffineWarpResidual`

## Files Kept

Reports and checkpoints were not moved or deleted. All backbone audit, TokenLite, normfix, acceptance, native validation, and historical negative-result reports remain in `reports/`.

## Files Archived Instead Of Deleted

Code/configs were moved into legacy locations only. No source, report, checkpoint, dataset, or generated metric file was deleted.

## No Longer Mainline

The following are historical legacy or negative/diagnostic branches and should not be used as the next development base:

- EHMD
- CAGE
- endpoint/ranking/planner/CEM/MPC prototypes
- A1/A1b/A2 path/delta experiments
- old AWR-WM stable sweep/E1-only branch
- old capacity/normloss/smallblend configs
- old warp and one-step latent baseline scripts

## Compatibility Notes

- Mainline scripts remain in `tools/recon/`.
- Historical scripts are in `tools/recon/legacy/`.
- `eval_dino_latent_backbone_health.py` and `run_awr_wm_actioncond_v1_a0_split.py` add `tools/recon/legacy/` to `sys.path` only for old E1/warp checkpoint builder compatibility.
- Checkpoints remain untouched.

## Compatibility Check

- `PYTHONPATH=src .venv/bin/python -m py_compile src/recon_latents/*.py tools/recon/*.py tools/recon/legacy/*.py`: PASS.
- `PYTHONPATH=src .venv/bin/python` import check confirms mainline classes still come from `recon_latents.models`.
- Legacy exports `ActionAffineWarpResidual` and `IdentityBaseline` still resolve through `recon_latents.legacy_models`.
- Mainline tool import check passed for health eval, latency benchmark, A0, A3_small, and A3_tokenlite.
