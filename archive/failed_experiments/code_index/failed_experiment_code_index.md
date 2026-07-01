# Failed Experiment Code Index

Keep these scripts and source files. They are needed to reproduce or understand the failed and superseded experiments.

## Training / Sweep Scripts

- `tools/recon/train_latent_baseline.py`
- `tools/recon/run_latent_warp_diagnostic.py`
- `tools/recon/run_latent_warp_rollout_loss.py`
- `tools/recon/run_awr_wm_stable_sweep.py`
- `tools/recon/run_awr_wm_actioncond_v1_a1_path.py`
- `tools/recon/run_awr_wm_actioncond_v1_a1b_mixed_path.py`
- `tools/recon/run_awr_wm_actioncond_v1_a2_delta_cos_sweep.py`
- `tools/recon/run_awr_wm_actioncond_v1_a3_cage_sweep.py`
- `tools/recon/run_awr_wm_actioncond_v1_a3_ehmd_sweep.py`
- `tools/recon/run_awr_wm_actioncond_v1_a3_small_residual.py`

## Eval / Diagnostic Scripts

- `tools/recon/eval_latent_baseline.py`
- `tools/recon/benchmark_warp_inference.py`
- `tools/recon/benchmark_actioncond_v1_latency.py`
- `tools/recon/audit_3x3_sanity.py`
- `tools/recon/audit_warp_parameters.py`
- `tools/recon/audit_warp_sanity.py`
- `tools/recon/eval_awr_wm_h8_action_diagnostics.py`
- `tools/recon/eval_h8_action_geometry_audit.py`
- `tools/recon/analyze_awr_wm_norm_drift.py`

## Model / Dataset Code

- `src/recon_latents/models.py`
- `src/recon_latents/actions.py`
- `src/recon_latents/dataset.py`

## Notes

- No code was archived or deleted.
- Only non-main checkpoint artifacts were moved to `archive/failed_experiments/generated_outputs/`.
- Current mainline code remains in place.
