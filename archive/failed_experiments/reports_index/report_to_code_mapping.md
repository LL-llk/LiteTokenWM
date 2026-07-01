# Failed Experiment Report-to-Code Mapping

This index was created during the workspace cleanup audit. It records references only; reports and reproducibility code were not moved or deleted.

| Report | Experiment | Train Script | Eval/Diagnostic Script | Model Code | Checkpoint/Output |
|---|---|---|---|---|---|
| `reports/recon_dinov2/awr_wm_actioncond_v1_a3_cage_v1_report.md` | A3_CAGE_v1 | `tools/recon/run_awr_wm_actioncond_v1_a3_cage_sweep.py` | same script | `src/recon_latents/models.py` | referenced ignored `checkpoints/recon_awr_wm_actioncond_v1/a3_cage_v1/...` |
| `reports/recon_dinov2/awr_wm_actioncond_v1_a3_ehmd_v1_report.md` | A3_EHMD_v1 | `tools/recon/run_awr_wm_actioncond_v1_a3_ehmd_sweep.py` | same script | `src/recon_latents/models.py` | referenced ignored `checkpoints/recon_awr_wm_actioncond_v1/a3_ehmd_v1/...` |
| `reports/recon_dinov2/awr_wm_actioncond_v1_a2_delta_cos_sweep_report.md` | A2 delta cosine sweep | `tools/recon/run_awr_wm_actioncond_v1_a2_delta_cos_sweep.py` | same script | `src/recon_latents/models.py` | remote/ignored, not present locally |
| `reports/recon_dinov2/awr_wm_actioncond_v1_a1_path_report.md` | A1_path | `tools/recon/run_awr_wm_actioncond_v1_a1_path.py` | same script | `src/recon_latents/models.py` | archived `archive/failed_experiments/generated_outputs/checkpoints/recon_awr_wm_actioncond_v1/a1_path/best.pt` |
| `reports/recon_dinov2/awr_wm_actioncond_v1_a1b_mixed_path_report.md` | A1b_mixed_path | `tools/recon/run_awr_wm_actioncond_v1_a1b_mixed_path.py` | same script | `src/recon_latents/models.py` | archived `archive/failed_experiments/generated_outputs/checkpoints/recon_awr_wm_actioncond_v1/a1b_mixed_path/best.pt` |
| `reports/recon_dinov2/awr_wm_stable_sweep.md` | E1/E3 stable sweep | `tools/recon/run_awr_wm_stable_sweep.py` | `tools/recon/benchmark_warp_inference.py` | `src/recon_latents/models.py` | E1 kept, E3 archived |
| `reports/recon_dinov2/warp_rollout_loss_summary.md` | H4 rollout-loss warp variants | `tools/recon/run_latent_warp_rollout_loss.py` | `tools/recon/benchmark_warp_inference.py` | `src/recon_latents/models.py` | lambda 0.5 kept, lambda 0.25 archived |
| `reports/recon_dinov2/action_warp_summary.md` | early warp diagnostics | `tools/recon/run_latent_warp_diagnostic.py` | `tools/recon/audit_warp_parameters.py`, `tools/recon/audit_warp_sanity.py` | `src/recon_latents/models.py` | selected non-main warp checkpoints archived |
| `reports/recon_dinov2/action_film_3x3_summary.md` | ActionFiLM 3x3 | `tools/recon/train_latent_baseline.py` | `tools/recon/eval_latent_baseline.py`, `tools/recon/audit_3x3_sanity.py` | `src/recon_latents/models.py` | archived `archive/failed_experiments/generated_outputs/checkpoints/recon_latent_3x3/` |
| `reports/recon_dinov2/action_ablation_summary.md` | action ablations | `tools/recon/train_latent_baseline.py` | `tools/recon/eval_latent_baseline.py` | `src/recon_latents/models.py`, `src/recon_latents/actions.py` | archived `archive/failed_experiments/generated_outputs/checkpoints/recon_latent_ablations/` |
| `reports/recon_dinov2/baseline_eval_summary.json` | minimal latent baseline | `tools/recon/train_latent_baseline.py` | `tools/recon/eval_latent_baseline.py` | `src/recon_latents/models.py` | archived `archive/failed_experiments/generated_outputs/checkpoints/recon_latent_baselines/best.pt` |
