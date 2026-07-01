# Mainline Failed-Code Cleanup

Date: 2026-07-01

Scope: remove failed or superseded experiment code from the main tool/model structure while preserving A0_split and A3_small_residual.

## Kept In Mainline

- `tools/recon/run_awr_wm_actioncond_v1_a0_split.py`
- `tools/recon/run_awr_wm_actioncond_v1_a3_small_residual.py`
- `tools/recon/benchmark_actioncond_v1_latency.py`
- `tools/recon/latent_window_utils.py`
- `src/recon_latents/models.py` support for:
  - `ActionAffineWarpOnly`
  - `ActionAffineWarpResidual`
  - `ActionAffineWarpResidualActionCondV1A0Split`
  - `ActionAffineWarpResidualActionCondV1A3Small`

## Removed From Main Tool Tree

Moved to `archive/failed_experiments/code/`:

- A1/A1b/A2 ActionCond-v1 ablation scripts.
- A3_CAGE and A3_EHMD failed endpoint-auxiliary sweep scripts.
- 3x3/action-ablation scripts.
- 3x3/action-ablation configs.

## Removed From Main Model Exports

- `NoAction3x3ResidualBaseline`
- `ActionFiLM3x3Lite`

These were tied to the failed 3x3 diagnostic path and are no longer exported from `recon_latents`.

## Mainline Dependency Fixes

- `CachedLatentWindowDataset`, `nhwc_to_chw`, and `make_subset_thresholds` were extracted from the archived ablation runner into `tools/recon/latent_window_utils.py`.
- A3_small no longer imports helper functions from the archived A1 script.
- A3_small treats A1b/A2 historical checkpoints as optional comparisons, so archived checkpoints do not break the retained high-accuracy branch.

## Not Deleted

- Reports remain in `reports/`.
- Archived code remains under `archive/failed_experiments/code/`.
- Archived checkpoints remain under `archive/failed_experiments/generated_outputs/`.
- A0_split and A3_small model code remain active.
