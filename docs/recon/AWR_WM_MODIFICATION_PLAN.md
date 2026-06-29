# AWR-WM Modification Plan

This document records the current modification decision for the
Action-Warp-Residual World Model. It does not introduce a planner, ranking loop,
CEM, MPC, goal scoring, image reconstruction, DINOv2 re-encoding, or a larger
backbone.

Validated latent root:

```text
data/processed/recon_dinov2_vits14_224
```

Current baseline checkpoint before this update:

```text
checkpoints/recon_latent_warp_rollout_loss/action_affine_warp_residual_full_lambda_0_5/best.pt
```

## Decision

AWR-WM remains the main transition backbone. The useful modification is not an
architecture change. The useful change is a stable training objective that mixes
one-step, H=4 rollout, and H=8 rollout losses for the same
`action_affine_warp_residual_full` model.

The best current stable objective is:

```text
E1_mixed_h4_h8
L = L_1step + 0.5 * L_rollout_H4 + 0.25 * L_rollout_H8
```

Checkpoint:

```text
checkpoints/recon_awr_wm_stable/E1_mixed_h4_h8/best.pt
```

This checkpoint is ignored by Git and is not committed.

## Norm Gate

The norm counterfactual analysis was run first:

```bash
PYTHONPATH=src .venv/bin/python tools/recon/analyze_awr_wm_norm_drift.py \
  --latent-root data/processed/recon_dinov2_vits14_224 \
  --checkpoint checkpoints/recon_latent_warp_rollout_loss/action_affine_warp_residual_full_lambda_0_5/best.pt \
  --horizons 1 2 4 8 12 \
  --splits val test \
  --device auto
```

Oracle true-norm correction did not help; it made long-horizon final NMSE worse:

| horizon | no correction final NMSE | oracle true-norm final NMSE | relative improvement |
|---|---:|---:|---:|
| H=8 | 0.557176 | 0.644401 | -15.65% |
| H=12 | 0.632046 | 0.734205 | -16.16% |

Decision: do not add norm loss in this round. The observed norm shrink is real,
but simple norm correction is not the right standalone fix.

## Stable Sweep

Command:

```bash
PYTHONPATH=src .venv/bin/python tools/recon/run_awr_wm_stable_sweep.py \
  --latent-root data/processed/recon_dinov2_vits14_224 \
  --current-checkpoint checkpoints/recon_latent_warp_rollout_loss/action_affine_warp_residual_full_lambda_0_5/best.pt \
  --epochs 10 \
  --batch-size 16 \
  --rollout-horizon-train 8 \
  --train-device cpu \
  --eval-device auto
```

E2 was skipped automatically because the norm gate failed. Two experiments were
run:

- `E1_mixed_h4_h8`: mixed H=4/H=8 rollout objective, no norm loss, no sample
  weighting.
- `E3_mixed_h4_h8_turn_highdelta`: same mixed objective, with turning and
  high-latent-delta sample weights of 1.5 capped at 2.0.

Training used local CPU because MPS backward for `grid_sample` is unsupported in
the local PyTorch build. Evaluation used MPS. No remote server was used.

## Results

Test overall:

| model | H1 final | H4 cumulative | H4 final | H8 cumulative | H8 final | H12 cumulative | H12 final | H8 norm ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| current best | 0.312047 | 0.397360 | 0.462502 | 0.458516 | 0.557176 | 0.504784 | 0.632046 | 0.803090 |
| E1 mixed H4/H8 | 0.313345 | 0.393191 | 0.452519 | 0.446100 | 0.529877 | 0.482401 | 0.579786 | 0.806969 |
| E3 weighted | 0.313810 | 0.394207 | 0.454115 | 0.447918 | 0.532918 | 0.484737 | 0.582998 | 0.793605 |

Test subset final NMSE:

| model | horizon | turning-heavy | strongest-turn | forward-slow | forward-fast | high latent-delta |
|---|---:|---:|---:|---:|---:|---:|
| current best | H=4 | 0.507560 | 0.536491 | 0.444360 | 0.497587 | 0.525874 |
| current best | H=8 | 0.583749 | 0.613837 | 0.549957 | 0.602574 | 0.617339 |
| E1 mixed H4/H8 | H=4 | 0.497381 | 0.525707 | 0.436593 | 0.484558 | 0.518123 |
| E1 mixed H4/H8 | H=8 | 0.555373 | 0.586405 | 0.525065 | 0.575133 | 0.591843 |
| E3 weighted | H=4 | 0.498945 | 0.526333 | 0.437951 | 0.486444 | 0.519076 |
| E3 weighted | H=8 | 0.558538 | 0.588928 | 0.528337 | 0.574695 | 0.593334 |

Relative to the prior current best, E1 improved:

- H=4 final NMSE by 2.16%.
- H=8 cumulative NMSE by 2.71%.
- H=8 final NMSE by 4.90%.
- H=12 final NMSE by 8.27%.
- H=8 turning-heavy final NMSE by 4.86%.
- H=8 strongest-turn final NMSE by 4.47%.

One-step final NMSE worsened only 0.42%, which is within the success gate.

## Failure Pattern

The top H=8 final failures still concentrate in the same hard regimes:

| model | top-20 turning-heavy | top-20 strongest-turn | top-20 high latent-delta |
|---|---:|---:|---:|
| current best | 1.00 | 0.80 | 1.00 |
| E1 mixed H4/H8 | 1.00 | 0.80 | 1.00 |
| E3 weighted | 1.00 | 0.80 | 1.00 |

The stable objective reduces error in those regimes, but it does not remove the
underlying concentration. Turning/high-delta examples remain the important hard
cases.

## Current Recommendation

Use `E1_mixed_h4_h8` as the next AWR-WM-Stable checkpoint candidate. Do not
switch to E3 by default: the weighted objective also improves over the old
checkpoint, but E1 is better overall and has a slightly healthier H=8 norm
ratio.

Do not add norm loss yet. Do not rent a server now. The local CPU run completed
two 10-epoch experiments in about 12 minutes total, and MPS inference remains
fast enough for evaluation.

If E1 fails later downstream diagnostics, the next modeling direction should be
Solution 2 rather than broad scaling:

- SE(2)-structured warp.
- mixture-of-warps.
- dynamic-filter residual.
- short history context.
