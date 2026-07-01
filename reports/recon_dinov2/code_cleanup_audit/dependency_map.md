# Dependency Map

## Current Mainline

- `tools/recon/run_awr_wm_actioncond_v1_a3_tokenlite.py` -> `ActionAffineWarpResidualActionCondV1A3TokenLite`, `ActionNormalizer`, `build_actioncond_v1_features`, `CachedLatentWindowDataset`.
- `tools/recon/eval_dino_latent_backbone_health.py` -> A0/A3Small/A3TokenLite loaders and legacy fallback through `run_latent_warp_diagnostic.py`.
- `tools/recon/run_awr_wm_actioncond_v1_a3_small_residual.py` -> `ActionAffineWarpResidualActionCondV1A3Small`.
- `tools/recon/run_awr_wm_actioncond_v1_a0_split.py` -> `ActionAffineWarpResidualActionCondV1A0Split`.
- `configs/recon_dinov2/a3_tokenlite_calibrated_basenorm_g050.yaml` documents inference-time BaseNormBlend gamma=0.50; checkpoint still loads through raw TokenLite model config.
- `configs/recon_dinov2/a3_tokenlite_native_radial_lam001_norm003.yaml` uses same TokenLite class with training losses controlled by runner args/config.

## Legacy/Diagnostic Dependencies

- `run_latent_warp_diagnostic.py`, `audit_warp_*`, `train_latent_baseline.py`, and `eval_latent_baseline.py` depend on early baseline classes.
- Goal ranking scripts currently import only normalizers/count utilities, but conceptually belong outside the active backbone line until planner/ranker work resumes.
- Historical CAGE/EHMD/A1/A2 references are now primarily in reports/archive, not live model classes.
