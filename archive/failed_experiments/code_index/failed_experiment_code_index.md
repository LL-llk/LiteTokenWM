# Failed Experiment Code Index

This index records failed or superseded experiment code that has been moved out of the main source/tooling structure. The code is retained for auditability, but should not be used as the current mainline path.

## Training / Sweep Scripts

- `archive/failed_experiments/code/tools/recon/run_awr_wm_actioncond_v1_a1_path.py`
- `archive/failed_experiments/code/tools/recon/run_awr_wm_actioncond_v1_a1b_mixed_path.py`
- `archive/failed_experiments/code/tools/recon/run_awr_wm_actioncond_v1_a2_delta_cos_sweep.py`
- `archive/failed_experiments/code/tools/recon/run_awr_wm_actioncond_v1_a3_cage_sweep.py`
- `archive/failed_experiments/code/tools/recon/run_awr_wm_actioncond_v1_a3_ehmd_sweep.py`
- `archive/failed_experiments/code/tools/recon/run_latent_action_ablations.py`
- `archive/failed_experiments/code/tools/recon/run_latent_3x3_diagnostic.py`

## Eval / Diagnostic Scripts

- `archive/failed_experiments/code/tools/recon/audit_3x3_sanity.py`

## Configs

- `archive/failed_experiments/code/configs/recon/ablate_action_dims.yaml`
- `archive/failed_experiments/code/configs/recon/ablate_no_action.yaml`
- `archive/failed_experiments/code/configs/recon/action_film_3x3_lite.yaml`

## Model / Dataset Code

- Removed from `src/recon_latents/models.py`: `NoAction3x3ResidualBaseline`, `ActionFiLM3x3Lite`.
- Retained in `src/recon_latents/models.py`: A0 split, A3 small residual, warp/residual baselines, and parameter counting.
- Extracted shared window helpers to `tools/recon/latent_window_utils.py` so mainline scripts no longer depend on the archived ablation runner.

## Notes

- A0_split remains the lightweight H8 ActionCond-v1 baseline.
- A3_small_residual remains as the high-accuracy, higher-latency positive branch.
- A1/A1b/A2/CAGE/EHMD and 3x3/ablation code is out of the main tool tree.
- No reports were moved or deleted.
