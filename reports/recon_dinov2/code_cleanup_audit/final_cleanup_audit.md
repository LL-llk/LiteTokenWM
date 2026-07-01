# DWM / AWR-WM Code Cleanup Audit

This pass was audit-only. No code was deleted, moved, or refactored. No training/evaluation was run beyond `py_compile`.

## 1. Current Minimum Keep Set

- Core data/actions: `src/recon_latents/actions.py`, `dataset.py`, `io.py`, `tools/recon/latent_window_utils.py`.
- Core models: `ActionAffineWarpOnly`, `ActionAffineWarpResidualActionCondV1A0Split`, `ActionAffineWarpResidualActionCondV1A3Small`, `ActionAffineWarpResidualActionCondV1A3TokenLite`, TokenLite blocks/adapters, `count_parameters`.
- Core evaluator: `tools/recon/eval_dino_latent_backbone_health.py`.
- Core trainers: A0 split, A3 small residual, A3 TokenLite.
- Current configs: raw TokenLite, calibrated gamma=0.50, native radial lam001.
- Current reports: today backbone TokenLite directories and DINO latent backbone audit.

## 2. Main Cleanup Findings

| item | path | category | recommendation | risk | reason |
|---|---|---|---|---|---|
| `IdentityBaseline` | `src/recon_latents/models.py` | archive_legacy | move_to_legacy_models | medium | Early baseline/control model at line 10; useful for old reports/checkpoints but not current backbone. |
| `NoActionResidualBaseline` | `src/recon_latents/models.py` | archive_legacy | move_to_legacy_models | medium | Early baseline/control model at line 21; useful for old reports/checkpoints but not current backbone. |
| `Conv1x1FiLMResidualBaseline` | `src/recon_latents/models.py` | archive_legacy | move_to_legacy_models | medium | Early baseline/control model at line 47; useful for old reports/checkpoints but not current backbone. |
| `NoActionWarpResidualControl` | `src/recon_latents/models.py` | archive_legacy | move_to_legacy_models | medium | Early baseline/control model at line 155; useful for old reports/checkpoints but not current backbone. |
| `ActionAffineWarpResidual` | `src/recon_latents/models.py` | archive_legacy | move_to_legacy_models | medium | Early baseline/control model at line 185; useful for old reports/checkpoints but not current backbone. |
| `run_awr_wm_stable_sweep.py` | `tools/recon/run_awr_wm_stable_sweep.py` | archive_legacy | move_to_archive_dir | medium | E1/stable rollout diagnostics; superseded by A0/A3/TokenLite line. |
| `eval_awr_wm_h8_action_diagnostics.py` | `tools/recon/eval_awr_wm_h8_action_diagnostics.py` | archive_legacy | move_to_archive_dir | medium | Historical action sensitivity diagnostic; useful report provenance but not current canonical evaluator. |
| `eval_h8_action_geometry_audit.py` | `tools/recon/eval_h8_action_geometry_audit.py` | archive_legacy | move_to_archive_dir | medium | Historical geometry diagnostic; keep for provenance or move to diagnostics archive. |
| `run_goal_ranking_sanity.py` | `tools/recon/run_goal_ranking_sanity.py` | archive_legacy | move_to_archive_dir | medium | Offline goal ranking diagnostic; planner/ranker paused and not main backbone. |
| `run_goal_ranking_v2.py` | `tools/recon/run_goal_ranking_v2.py` | archive_legacy | move_to_archive_dir | medium | Offline ranking prototype; do not connect to mainline until planner branch resumes. |
| `run_latent_warp_diagnostic.py` | `tools/recon/run_latent_warp_diagnostic.py` | archive_legacy | keep_until_checkpoint_migration | medium | Old AWR/warp diagnostic and legacy model builder; needed by eval fallback for older checkpoints. |
| `run_latent_warp_rollout_loss.py` | `tools/recon/run_latent_warp_rollout_loss.py` | archive_legacy | move_to_archive_dir | medium | Old rollout-loss diagnostic; not current backbone evaluator. |

## 3. Answers To Required Questions

1. Minimum keep set: A0/A3Small/A3TokenLite model stack, action utilities, dataset/window utilities, canonical health evaluator, active TokenLite configs and acceptance reports.
2. Required `models.py` symbols: A0 split, A3 small residual, A3 TokenLite, TokenLite block/adapter, spatial residual block, `ActionAffineWarpOnly`, `count_parameters`.
3. Legacy move candidates: early identity/no-action/Conv1x1/warp residual controls.
4. Failed/legacy trainer/evaluator/configs: old stable sweep, A1/A1b/A2 reports/scripts if present, warp diagnostics, goal ranking prototypes, normloss/smallblend configs.
5. Delete-after-backup candidates: only future cache/temp files and no-import smoke scripts after manual confirmation; no source deletion recommended today.
6. Cannot delete: current checkpoints, reports, configs, and legacy classes until checkpoint/import migration is in place.
7. Duplicate implementation exists mostly at trainer/evaluator script level, not in current `models.py`.
8. Endpoint/planner/ranker code is present in tools/reports but not in the active model stack; keep isolated from mainline.
9. To clean `models.py`, move early baselines to `legacy_models.py` with compatibility aliases.
10. Use the Phase 1/2/3 plan in `safe_cleanup_plan.md`.

## 4. Key Risk

The main risk is checkpoint compatibility: older scripts and reports may still rely on exported early baseline classes. Migration should be done in a dedicated cleanup commit with import aliases and py_compile/import tests.
