# Safe Cleanup Plan

## Phase 1: No-risk cleanup

Recommendation only; not executed in this pass.

- Move one-off smoke/repro scripts and old warp diagnostics to `tools/recon/legacy/` or `tools/recon/diagnostics/` after import checks.
- Keep all reports in place; add indexes instead of deleting.
- Do not touch checkpoint trees except to document them.
- Remove only Python caches and `.DS_Store` in a later explicit cleanup pass.

## Phase 2: Legacy isolation

Recommendation only; not executed in this pass.

- Create `src/recon_latents/legacy_models.py`.
- Move early baseline/control classes there.
- Keep import aliases in `models.py` for one release/commit so old scripts/checkpoints still load.
- Update legacy scripts to import from `legacy_models.py`.
- Add a checkpoint compatibility note for old baseline/AWR checkpoints.

## Phase 3: Mainline simplification

Recommendation only; not executed in this pass.

- Keep `models.py` focused on A0/A3Small/A3TokenLite and shared warp/TokenLite blocks.
- Consolidate trainer/evaluator entrypoints where practical: current canonical evaluator is `eval_dino_latent_backbone_health.py`; current trainer is `run_awr_wm_actioncond_v1_a3_tokenlite.py` for TokenLite variants.
- Split configs into current vs legacy directories.
- Keep planner/ranker scripts outside the backbone mainline until that branch explicitly resumes.
