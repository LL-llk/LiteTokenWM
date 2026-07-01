# Proposed File Moves

No moves were executed.

## Move to `src/recon_latents/legacy_models.py` candidates

- `IdentityBaseline`
- `NoActionResidualBaseline`
- `Conv1x1FiLMResidualBaseline`
- `NoActionWarpResidualControl`
- `ActionAffineWarpResidual`

Keep `ActionAffineWarpOnly` in `models.py` because A0/A3/TokenLite compose it directly.

## Move to `tools/recon/legacy/` or `tools/recon/diagnostics/` candidates

- `train_latent_baseline.py`, `eval_latent_baseline.py`
- `run_latent_warp_diagnostic.py`, `run_latent_warp_rollout_loss.py`
- `audit_warp_parameters.py`, `audit_warp_sanity.py`
- `run_awr_wm_stable_sweep.py`
- `eval_awr_wm_h8_action_diagnostics.py`, `eval_h8_action_geometry_audit.py`
- `run_goal_ranking_sanity.py`, `run_goal_ranking_v2.py` while planner/ranker work is paused
- `run_server_a0_repro_check.py`

## Config directory split suggestion

- `configs/recon_dinov2/current/`: TokenLite/A3/A0 current configs.
- `configs/recon_dinov2/legacy/`: normloss, radial sweeps, smallblend, historical configs.

Reports should stay in place and be indexed, not moved/deleted.
