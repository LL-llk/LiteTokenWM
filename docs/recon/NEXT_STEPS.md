# Next Steps

The comprehensive DINOv2 latent audit is complete. The validated latent root is:

```text
data/processed/recon_dinov2_vits14_224
```

Validated contents:

- 80 trajectories
- 5049 frames
- 4969 continuous transitions
- `patch_latents`: `[T, 16, 16, 384]` float16
- `actions_continuous`: `[T - 1, 3]` float32
- `actions_atomic_onehot`: `[T, 5]` float32

The current stage is the minimal action-conditioned transition baseline. This is
not the final world model. It is a sanity check that asks whether a tiny
`Conv1x1FiLMResidualBaseline` can beat the identity predictor on frozen DINOv2
patch latents.

Identity is a mandatory baseline because DINOv2 latents are temporally smooth:

```text
z_hat_{t+1} = z_t
```

The first learned baseline is:

```text
Conv1x1FiLMResidualBaseline(z_t, a_t) -> z_hat_{t+1}
```

where `a_t = [dx_local, dy_local, dyaw]`. Atomic labels remain auxiliary
metadata, not the primary transition action.

## Baseline Status

Action clipping is disabled for the initial run. The comprehensive audit found
rare `dx_local` and `dy_local` outliers, but they are not clearly corrupt, so the
baseline uses train-split action standardization only.

Train-split action normalizer:

```text
mean = [0.2258136570, -0.0004997775, -0.0048437873]
std  = [0.0806088895,  0.0218595974,  0.1319444627]
```

Baseline training command:

```bash
PYTHONPATH=src .venv/bin/python tools/recon/train_latent_baseline.py \
  --latent-root data/processed/recon_dinov2_vits14_224 \
  --model conv1x1_film \
  --history-len 1 \
  --horizon 1 \
  --epochs 10 \
  --batch-size 32 \
  --lr 1e-3 \
  --weight-decay 1e-4 \
  --device auto
```

Baseline evaluation command:

```bash
PYTHONPATH=src .venv/bin/python tools/recon/eval_latent_baseline.py \
  --latent-root data/processed/recon_dinov2_vits14_224 \
  --checkpoint checkpoints/recon_latent_baselines/best.pt \
  --rollout-horizon 4 \
  --device auto
```

Current 10-epoch result:

- parameters: 132352
- device: MPS
- best checkpoint: epoch 10
- validation one-step normalized MSE: 0.338698
- validation identity normalized MSE: 0.424515
- test one-step normalized MSE: 0.343392
- test identity normalized MSE: 0.427939
- validation H=4 rollout normalized MSE: 0.444558
- validation H=4 identity normalized MSE: 0.562994
- test H=4 rollout normalized MSE: 0.452517
- test H=4 identity normalized MSE: 0.577635
- latency: 0.778 ms per forward pass at batch size 32

This passes the minimal gate: one-step val/test beats identity, H=4 recursive
rollout remains stable relative to identity, and the run did not require action
clipping.

Metrics are written under:

```text
reports/recon_dinov2/baseline_metrics.json
reports/recon_dinov2/baseline_eval_summary.json
```

## Action Ablation Status

The first action ablation run compared identity, no-action residual dynamics,
and Conv1x1 FiLM residual models using selected continuous-action dimensions.
All models used the same train/val/test splits, 10 epochs, batch size 32, MPS,
and the same one-step loss family. Checkpoints and reports are ignored under
`checkpoints/` and `reports/`.

Command:

```bash
PYTHONPATH=src .venv/bin/python tools/recon/run_latent_action_ablations.py \
  --latent-root data/processed/recon_dinov2_vits14_224 \
  --history-len 1 \
  --rollout-horizon 4 \
  --epochs 10 \
  --batch-size 32 \
  --device auto
```

Action normalizers were fit on selected train-split dimensions only:

- `dx_only`: `[dx_local]`
- `dy_only`: `[dy_local]`
- `dyaw_only`: `[dyaw]`
- `dx_dyaw`: `[dx_local, dyaw]`
- `full`: `[dx_local, dy_local, dyaw]`

One-step normalized MSE:

| model | val | test | test vs identity | test vs no_action |
|---|---:|---:|---:|---:|
| identity | 0.424515 | 0.427939 |  | -21.77% |
| no_action | 0.346208 | 0.351431 | 17.88% |  |
| dx_only | 0.339912 | 0.344340 | 19.54% | 2.02% |
| dy_only | 0.344036 | 0.349021 | 18.44% | 0.69% |
| dyaw_only | 0.342062 | 0.346763 | 18.97% | 1.33% |
| dx_dyaw | 0.338337 | 0.343157 | 19.81% | 2.35% |
| full | 0.338554 | 0.343038 | 19.84% | 2.39% |

H=4 recursive rollout normalized MSE:

| model | val | test | test vs identity | test vs no_action |
|---|---:|---:|---:|---:|
| identity | 0.573443 | 0.577635 |  | -26.65% |
| no_action | 0.447268 | 0.456097 | 21.04% |  |
| dx_only | 0.444862 | 0.452039 | 21.74% | 0.89% |
| dy_only | 0.447529 | 0.453546 | 21.48% | 0.56% |
| dyaw_only | 0.444764 | 0.452287 | 21.70% | 0.84% |
| dx_dyaw | 0.442452 | 0.450172 | 22.07% | 1.30% |
| full | 0.442213 | 0.449780 | 22.13% | 1.39% |

Test turning-heavy subset normalized MSE:

| model | one-step | one-step vs no_action | H=4 | H=4 vs no_action |
|---|---:|---:|---:|---:|
| no_action | 0.441960 |  | 0.521729 |  |
| dx_only | 0.438920 | 0.69% | 0.520094 | 0.31% |
| dy_only | 0.437861 | 0.93% | 0.524697 | -0.57% |
| dyaw_only | 0.435264 | 1.52% | 0.525551 | -0.73% |
| dx_dyaw | 0.435975 | 1.35% | 0.521957 | -0.04% |
| full | 0.435525 | 1.46% | 0.521237 | 0.09% |

Test forward subset signal:

- `full` improves over no-action by 10.32% on one-step forward-slow and 0.64%
  on one-step forward-fast.
- `full` improves over no-action by 3.71% on H=4 forward-slow and 0.58% on H=4
  forward-fast.

Interpretation:

- Action conditioning does beat no-action overall, but the margin is modest.
- `dx_local` carries most of the broad one-step improvement.
- `dyaw` helps one-step turning-heavy transitions, but this does not yet become
  a strong H=4 turning-heavy rollout advantage in the Conv1x1 family.
- `dy_local` is weak alone and is not clearly useful in the full model.
- Gains are not only from forward-fast samples; forward-slow improvements are
  larger.

Comprehensive audit command:

```bash
PYTHONPATH=src .venv/bin/python tools/recon/audit_dino_latents_comprehensive.py \
  --latent-root data/processed/recon_dinov2_vits14_224 \
  --output-root reports/recon_dinov2/comprehensive_audit \
  --max-probe-epochs 20 \
  --device auto
```

Before training any transition baseline, check:

- integrity errors are zero
- no obvious cross-split duplicates are reported
- short-horizon goal-distance curves decrease on average
- action-latent offset `0` is plausible
- action and latent outliers are understood
- the chosen `history_len`/`horizon` has enough train/val/test windows

Criteria for moving beyond this baseline:

- one-step val/test beats identity
- H=4 recursive rollout is stable
- no severe sensitivity to action outliers

Recommended branches from here:

- Done: `ActionFiLM3x3Lite` was tested as a lightweight spatial diagnostic.
- Done: `Action-Warp-Residual` was tested as an action-induced feature-warp
  diagnostic.
- The next diagnostic should be H=4 multi-step rollout training for the
  lightweight warp-residual family, not a larger generic backbone.
- If one-step fails, revisit action normalization, latent loss, and action/latent
  alignment before increasing model capacity.

## ActionFiLM3x3Lite Diagnostic

Why this was tested:

- Conv1x1 FiLM proved action signal exists but did not meaningfully improve
  turning-heavy H=4 rollout.
- Local 3x3 spatial mixing was the smallest CNN-style change that could model
  neighboring patch interactions without adding attention, U-Nets, or
  reconstruction heads.

Run:

```bash
PYTHONPATH=src .venv/bin/python tools/recon/run_latent_3x3_diagnostic.py \
  --latent-root data/processed/recon_dinov2_vits14_224 \
  --history-len 1 \
  --rollout-horizon 4 \
  --epochs 10 \
  --batch-size 32 \
  --device auto
```

Models:

- `no_action_3x3`: no-action depthwise-separable 3x3 residual control.
- `action_film_3x3_dx_dyaw`: `[dx_local, dyaw]`.
- `action_film_3x3_full`: `[dx_local, dy_local, dyaw]`.

Parameter counts and latency:

| model | params | ms / forward |
|---|---:|---:|
| no_action_3x3 | 84865 | 1.0244 |
| action_film_3x3_dx_dyaw | 103777 | 1.1420 |
| action_film_3x3_full | 103873 | 1.1437 |

One-step normalized MSE:

| model | val | test | test MSE | test cosine |
|---|---:|---:|---:|---:|
| identity | 0.424515 | 0.427939 | 2.536371 | 0.214045 |
| no_action_3x3 | 0.349526 | 0.356605 | 2.113293 | 0.188722 |
| action_film_3x3_dx_dyaw | 0.336399 | 0.343060 | 2.032531 | 0.182422 |
| action_film_3x3_full | 0.336250 | 0.343301 | 2.033925 | 0.181023 |

H=4 rollout normalized MSE:

| model | val | test |
|---|---:|---:|
| identity | 0.573443 | 0.577635 |
| no_action_3x3 | 0.459723 | 0.470633 |
| action_film_3x3_dx_dyaw | 0.447368 | 0.457191 |
| action_film_3x3_full | 0.448997 | 0.458952 |

Turning-heavy H=4 test normalized MSE:

| model | NMSE |
|---|---:|
| identity | 0.695034 |
| no_action_3x3 | 0.550314 |
| action_film_3x3_dx_dyaw | 0.537467 |
| action_film_3x3_full | 0.540132 |

Forward subset H=4 test normalized MSE:

| model | forward_slow | forward_fast |
|---|---:|---:|
| identity | 0.525520 | 0.603858 |
| no_action_3x3 | 0.439011 | 0.486797 |
| action_film_3x3_dx_dyaw | 0.419072 | 0.475145 |
| action_film_3x3_full | 0.420755 | 0.474888 |

Critical gates:

| gate | dx_dyaw | full |
|---|---:|---:|
| overall H=4 test <= full Conv1x1 0.449780 | fail | fail |
| turning-heavy H=4 test < full Conv1x1 0.521237 | fail | fail |
| turning-heavy H=4 beats NoAction3x3 | pass | pass |
| strong turning-heavy H=4 <= 0.510 | fail | fail |
| params <= 300k | pass | pass |

Interpretation:

- 3x3 action conditioning helps over NoAction3x3.
- NoAction3x3 is worse than the earlier no-action Conv1x1 baseline on H=4
  rollout, so local 3x3 mixing alone did not help.
- ActionFiLM3x3Lite does not beat the existing full Conv1x1 H=4 baseline
  overall or on turning-heavy H=4.
- The important failure mode remains: turning-heavy H=4 rollout is not solved.
- This is not evidence of planning ability.

Next decision:

Proceed to an Action-Warp-Residual diagnostic or revisit action/latent alignment
and rollout loss before increasing generic backbone capacity. Do not move to CEM
or MPC yet.

## ActionFiLM3x3Lite Sanity Audit

The 3x3 implementation and reports were audited after the failed Conv1x1
comparison gates. The audit checked model wiring, initialization, FiLM behavior,
action-dimension selection, train-split action normalization, recursive rollout
alignment, subset thresholds, and training curves.

Initialization audit command:

```bash
PYTHONPATH=src .venv/bin/python tools/recon/audit_3x3_sanity.py \
  --latent-root data/processed/recon_dinov2_vits14_224 \
  --batch-size 8 \
  --device auto
```

Findings:

- `NoAction3x3ResidualBaseline` has no action path.
- `ActionFiLM3x3Lite` uses selected normalized action dimensions.
- `dx_dyaw` maps to `[dx_local, dyaw]`; `full` maps to
  `[dx_local, dy_local, dyaw]`.
- Action normalization is fit only on selected train-split dimensions.
- Both 3x3 models use GroupNorm, depthwise `3x3` with `groups=hidden_dim`,
  pointwise `1x1`, and residual `z_pred = z_t + alpha * delta_z_pred`.
- The final residual projection is zero-initialized.
- `alpha` is learnable and initialized to `0.1`.
- FiLM gamma/beta start at zero residual offsets, so FiLM begins as identity:
  `h * (1 + 0) + 0`.
- Initial untrained predictions are exactly identity on the audited batch:
  `MSE(z_pred, z_t) = 0`.

Rollout/evaluation audit:

- H=4 rollout is recursive: predictions are fed back as the next latent input.
- The action sequence is aligned as `a_t, a_{t+1}, a_{t+2}, a_{t+3}`.
- Targets align to `z_{t+1:t+5}`.
- Conv1x1 and 3x3 diagnostics use the same cached window definitions.
- Turning/forward subsets are applied per evaluated transition; for H=4 this
  means flattened predicted steps are grouped by their own action timestep.
- Strongest-turn test subset has enough samples: 238 evaluated H=4 steps.

Training-curve interpretation:

- The 3x3 models were trained with one-step loss only.
- H=4 was evaluated recursively only.
- There is no multi-step rollout loss and no scheduled sampling.
- Validation NMSE was still improving at epoch 10 for all 3x3 models, so the run
  does not show obvious overfit.
- One-step improved substantially over NoAction3x3, while recursive H=4 still
  failed the Conv1x1 gates, consistent with compounding-error/exposure-bias risk
  or with the local-3x3 hypothesis being insufficient.

No implementation bug was found. The current interpretation is that
`ActionFiLM3x3Lite` failed the main gates because the hypothesis was too weak for
turning-heavy H=4 rollout, not because of an obvious initialization, FiLM,
action-selection, or rollout-alignment bug.

Open questions:

- Are the positions/yaw global map poses, odometry poses, or postprocessed
  annotations?
- Were frames sampled at a fixed rate?
- Are there missing raw velocity commands outside this repo snapshot?
- What goal definition should the planner use: future frame, pose, map waypoint,
  or another representation?

Not in scope yet:

- CEM/MPC planner implementation.
- Image reconstruction or video generation.
- Deployment-time perception/control integration.

## Action-Warp-Residual Diagnostic

Why this was tested:

- Conv1x1 FiLM proved that action signal exists in frozen DINOv2 patch latents,
  but the H=4 turning-heavy gain was small.
- Fixed local `3x3` mixing improved over its no-action 3x3 control but failed
  to beat the earlier Conv1x1 gates.
- The remaining hypothesis was that egomotion should induce spatial feature
  displacement, not just generic local convolution.

Conceptual grounding:

- Spatial Transformer Networks motivate differentiable feature warping.
- Action-conditioned video prediction and visual foresight motivate the idea
  that actions can induce visual motion.
- DINO-WM-style feature prediction motivates predicting frozen patch features
  rather than pixels.
- FiLM remains a lightweight action-conditioning mechanism for residual
  correction after the warp.

Important limitations:

- DINO patch latents are not pixels, depth, occupancy, or a reversible image
  latent.
- A bounded affine warp is a diagnostic inductive bias, not an exact camera
  model.
- The continuous actions are pose-derived pseudo-actions, not raw controls.
- This run still used one-step training only, so H=4 rollout can still suffer
  exposure bias.

MPS note:

- `affine_grid` and `grid_sample` forward passed on local MPS.
- PyTorch 2.12.1 on this machine does not implement
  `aten::grid_sampler_2d_backward` for MPS, so training used local CPU.
- No remote server, CUDA assumption, or DINOv2 re-encoding was used.

Latent warp-fit analysis:

| diagnostic | value |
|---|---:|
| processed transitions | 4969 |
| metadata frames | 5049 |
| metadata transitions | 4969 |
| NaN/Inf values | 0 / 0 |
| nonzero best integer shift fraction | 0.301268 |
| mean best-minus-zero patch cosine | 0.010091 |
| mean best shift magnitude | 0.352037 |
| turning-heavy nonzero shift fraction | 0.642800 |
| straight-low-turn nonzero shift fraction | 0.127565 |

The simple spatial-warp hypothesis looked plausible but not proven: small
integer shifts improved patch-token alignment, and turning-heavy transitions had
larger shift structure than straight-low-turn transitions.

Initialization sanity:

| model | params | theta identity | `MSE(z_pred,z_t)` | initial `MSE(z_pred,z_next)` |
|---|---:|---:|---:|---:|
| action_affine_warp_only_dx_dyaw | 452 | true | 1.837e-12 | 2.463341 |
| action_affine_warp_residual_dx_dyaw | 93765 | true | 1.837e-12 | 2.463341 |
| action_affine_warp_residual_full | 93925 | true | 1.837e-12 | 2.463341 |
| no_action_warp_residual_control | 74401 | true | 0 | 2.463342 |

The tiny nonzero identity-warp MSE is numerical interpolation tolerance from
`grid_sample`; the audited models started effectively at identity.

Training command:

```bash
PYTHONPATH=src .venv/bin/python tools/recon/run_latent_warp_diagnostic.py \
  --latent-root data/processed/recon_dinov2_vits14_224 \
  --history-len 1 \
  --rollout-horizon 4 \
  --epochs 10 \
  --batch-size 32 \
  --device cpu
```

One-step normalized MSE:

| model | val | test | test MSE | test cosine |
|---|---:|---:|---:|---:|
| identity | 0.424515 | 0.427939 | 2.536371 | 0.214049 |
| no_action_warp_residual_control | 0.350843 | 0.356484 | 2.112929 | 0.192674 |
| action_affine_warp_only_dx_dyaw | 0.332141 | 0.336171 | 1.991703 | 0.180709 |
| action_affine_warp_residual_dx_dyaw | 0.315800 | 0.319457 | 1.893263 | 0.175181 |
| action_affine_warp_residual_full | 0.306057 | 0.310842 | 1.841770 | 0.169460 |

H=4 rollout normalized MSE:

| model | val | test |
|---|---:|---:|
| identity | 0.573443 | 0.577635 |
| no_action_warp_residual_control | 0.454647 | 0.462999 |
| action_affine_warp_only_dx_dyaw | 0.442003 | 0.443065 |
| action_affine_warp_residual_dx_dyaw | 0.417755 | 0.423092 |
| action_affine_warp_residual_full | 0.402270 | 0.407421 |

Baseline H=4 references:

| baseline | H=4 test NMSE | turning-heavy H=4 NMSE |
|---|---:|---:|
| no_action Conv1x1 | 0.456097 | 0.521729 |
| dx_dyaw Conv1x1 | 0.450172 | 0.521957 |
| full Conv1x1 | 0.449780 | 0.521237 |
| no_action 3x3 | 0.470633 | 0.550314 |
| action 3x3 dx_dyaw | 0.457191 | 0.537467 |
| action 3x3 full | 0.458952 | 0.540132 |

Subset H=4 test normalized MSE:

| model | turning-heavy | strongest-turn | forward-slow | forward-fast |
|---|---:|---:|---:|---:|
| identity | 0.695034 | 0.720741 | 0.525520 | 0.603858 |
| no_action_warp_residual_control | 0.533032 | 0.558089 | 0.433289 | 0.478394 |
| action_affine_warp_only_dx_dyaw | 0.519206 | 0.537389 | 0.404339 | 0.463608 |
| action_affine_warp_residual_dx_dyaw | 0.488184 | 0.511764 | 0.387465 | 0.441558 |
| action_affine_warp_residual_full | 0.471021 | 0.493009 | 0.374295 | 0.424345 |

Warp diagnostics on test:

| model | mean tx | mean ty | mean warp mag | saturation any % | residual/warp norm |
|---|---:|---:|---:|---:|---:|
| no_action_warp_residual_control | 0 | 0 | 0 | 0 | n/a |
| action_affine_warp_only_dx_dyaw | 0.005056 | 0.026045 | 0.049164 | 0 | n/a |
| action_affine_warp_residual_dx_dyaw | 0.031653 | 0.028990 | 0.044975 | 0 | 0.711250 |
| action_affine_warp_residual_full | 0.004515 | 0.022525 | 0.048098 | 0 | 0.649717 |

Efficiency on local CPU:

| model | params | ms / forward |
|---|---:|---:|
| identity | 0 | 0.0007 |
| no_action_warp_residual_control | 74401 | 11.1069 |
| action_affine_warp_only_dx_dyaw | 452 | 3.3865 |
| action_affine_warp_residual_dx_dyaw | 93765 | 15.9188 |
| action_affine_warp_residual_full | 93925 | 14.3738 |

Critical gates:

| gate | dx_dyaw residual | full residual |
|---|---:|---:|
| H=4 test beats full Conv1x1 `0.449780` | pass | pass |
| turning-heavy H=4 beats full Conv1x1 `0.521237` | pass | pass |
| strongest-turn H=4 beats action 3x3 dx_dyaw `0.570012` | pass | pass |
| beats no-action warp control H=4 | pass | pass |
| beats no-action warp control turning H=4 | pass | pass |
| strong pass: turning `<= 0.510` and overall `<= 0.445` | pass | pass |
| heavy warp-parameter saturation | no | no |

Interpretation:

- Action-induced warp helped. Warp-only already beat no-action controls and the
  prior Conv1x1/3x3 H=4 gates.
- Warp-residual improved beyond warp-only, so the residual correction is useful,
  but it did not erase the warp signal: residual/warp norm stayed below 1 on
  the test split.
- Full action outperformed `dx_dyaw` in this run, so `dy_local` was not harmful
  in the warp-residual parameterization.
- The turning-heavy and strongest-turn H=4 failure modes improved materially.
- This is still a transition-model diagnostic, not a planner.

Exact next decision:

1. Proceed to H=4 multi-step rollout training for the lightweight
   Action-Warp-Residual model.
2. Keep `dx_dyaw` as the prioritized action setting and `full` as a secondary
   comparison, even though full won this diagnostic.
3. If multi-step training weakens the action signal, test target-offset or
   frameskip before increasing backbone size.
4. If learned warp parameters become incoherent or saturated, revisit
   action/latent alignment.
5. Only later consider DINO-WM-lite or an Action-AdaLN transformer.
6. Do not proceed to CEM/MPC yet.

## Warp Reproduction, Rollout-Loss, And Goal Ranking

This stage reproduced the Action-Warp-Residual result, audited learned warp
parameters, added H=4 rollout-loss training, and ran an offline goal-ranking
sanity check. It still did not implement CEM/MPC, reconstruction, DINOv2
training, or DINOv2 re-encoding.

Execution note:

- `--device auto` detects that MPS is available but
  `aten::grid_sampler_2d_backward` is unsupported in PyTorch 2.12.1.
- Warp training therefore falls back to local CPU.
- Reports and checkpoints are ignored under `reports/` and `checkpoints/`.

Reproduction command:

```bash
PYTHONPATH=src .venv/bin/python tools/recon/run_latent_warp_diagnostic.py \
  --latent-root data/processed/recon_dinov2_vits14_224 \
  --history-len 1 \
  --rollout-horizon 4 \
  --epochs 10 \
  --batch-size 32 \
  --device auto \
  --report-path reports/recon_dinov2/action_warp_reproduce_metrics.json \
  --markdown-path reports/recon_dinov2/action_warp_reproduce_summary.md
```

Reproduction result:

| metric | anchor | reproduced |
|---|---:|---:|
| full warp-residual H=4 test NMSE | 0.407421 | 0.407421 |
| full warp-residual turning-heavy H=4 | 0.471021 | 0.471021 |
| full warp-residual strongest-turn H=4 | 0.493009 | 0.493009 |

Warp-parameter audit on test:

| model | warp mag mean | saturation any % | corr(warp mag, abs dyaw) | turn-heavy - straight | residual/warp |
|---|---:|---:|---:|---:|---:|
| action_affine_warp_only_dx_dyaw | 0.049164 | 0 | 0.906006 | 0.041533 | n/a |
| action_affine_warp_residual_dx_dyaw | 0.044975 | 0 | 0.847838 | 0.034967 | 0.711250 |
| action_affine_warp_residual_full | 0.048098 | 0 | 0.958734 | 0.051111 | 0.649717 |

Parameter interpretation:

- Do not assign physical signs to affine parameters; `affine_grid` maps output
  coordinates to input coordinates.
- Warp magnitudes correlate strongly with `abs(dyaw)` and are larger on
  turning-heavy windows than straight-low-turn windows.
- The full model shows empirical `dy_local` coupling through `ty` or warp
  magnitude, but this is not a calibrated physical camera model.
- No bounded parameter showed saturation.

H=4 mixed rollout-loss command:

```bash
PYTHONPATH=src .venv/bin/python tools/recon/run_latent_warp_rollout_loss.py \
  --latent-root data/processed/recon_dinov2_vits14_224 \
  --history-len 1 \
  --rollout-horizon 4 \
  --epochs 10 \
  --batch-size 32 \
  --lambda-rollout 0.25 0.5 \
  --variants action_affine_warp_residual_full \
  --device auto
```

Rollout-loss result:

| model | one-step test | H=4 test | turning-heavy H=4 | strongest-turn H=4 | forward-slow | forward-fast |
|---|---:|---:|---:|---:|---:|---:|
| previous full warp-residual | 0.310842 | 0.407421 | 0.471021 | 0.493009 | 0.374295 | 0.424345 |
| full lambda 0.25 | 0.311337 | 0.399164 | 0.462442 | 0.483864 | 0.367292 | 0.414607 |
| full lambda 0.5 | 0.311814 | 0.397178 | 0.460591 | 0.482040 | 0.365266 | 0.413004 |

Both rollout-loss runs passed the gate: H=4, turning-heavy, and strongest-turn
improved while one-step NMSE degraded only slightly. `lambda_rollout=0.5` is the
best current checkpoint.

Offline goal-ranking sanity used:

```text
checkpoints/recon_latent_warp_rollout_loss/action_affine_warp_residual_full_lambda_0_5/best.pt
```

Primary ranking metric: final-step patchwise cosine distance to `z_{t+4}`.

| split | top1 | random top1 | top2 | mean rank | random mean rank | pairwise | turning pairwise | minimum | strong |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| val | 0.219780 | 0.142857 | 0.596154 | 2.365385 | 4.0 | 0.772436 | 0.745833 | pass | fail |
| test | 0.210616 | 0.142857 | 0.606164 | 2.400685 | 4.0 | 0.766553 | 0.736407 | pass | fail |

Goal-ranking interpretation:

- The true action sequence ranks better than random and beats corrupted
  candidates pairwise more than 70% of the time.
- Top-1 accuracy is above random but below the strong-pass target of 50%.
- Turning-heavy ranking does not collapse.
- Sequence-average patchwise cosine is much stronger than final-step-only
  top-1, which suggests final-goal distance is useful but not yet decisive.
- This is offline ranking only; it does not establish deployed planning ability.

Current go/no-go:

- Action-Warp-Residual with H=4 rollout loss is the strongest transition
  backbone so far.
- Minimum offline goal-ranking sanity passes, so a future CEM/MPC
  candidate-ranking prototype can be considered.
- Strong ranking has not passed, so the next prototype should remain explicitly
  diagnostic and offline-first.
- Do not implement CEM/MPC in this stage, and do not claim planning ability yet.

## Inference Speed And Goal-Ranking V2

This stage measured real forward-only inference speed for the current best model
and strengthened goal-ranking with harder negatives. No CEM/MPC, reconstruction,
DINOv2 training, or DINOv2 re-encoding was performed.

Current checkpoint:

```text
checkpoints/recon_latent_warp_rollout_loss/action_affine_warp_residual_full_lambda_0_5/best.pt
```

Inference benchmark:

| device | single-step | H=4 | H=8 | K=64 H=4 | K=128 H=4 | K=256 H=4 |
|---|---:|---:|---:|---:|---:|---:|
| CPU | 0.301 ms | 1.322 ms | 2.517 ms | 88.910 ms | 155.282 ms | 305.969 ms |
| MPS | 0.943 ms | 2.905 ms | 5.658 ms | 10.118 ms | 17.876 ms | 33.993 ms |

Speed decision:

- MPS forward works for the affine-warp model.
- MPS backward is still unsupported for `grid_sample`, but inference does not
  require backward.
- K=64, H=4 is well below the 500 ms diagnostic target.
- K=128, H=4 is well below the 500 ms interactive-local target.
- `ActionShiftBlendResidual` was skipped because affine-warp inference is fast
  enough and MPS-forward stable.

Goal-ranking v2 candidate set:

- true sequence
- zero sequence
- train-mean sequence
- small, medium, and large Gaussian perturbations in normalized action space
- reversed true sequence
- same-trajectory nearby wrong segment
- same-trajectory far wrong segment
- other-trajectory random sequence
- action-matched other-trajectory sequence
- turn-sign flipped sequence
- dx-scaled sequence

Validation selected `sequence_average_patchwise_cosine` as the best fixed
distance metric. Test results for that selected metric:

| split | candidates | random top1 | top1 | top2 | top3 | mean rank | MRR | pairwise | hard pairwise | turning pairwise |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| val | 13 | 0.076923 | 0.098901 | 0.442308 | 0.758242 | 2.903846 | 0.428746 | 0.841346 | 0.762821 | 0.839583 |
| test | 13 | 0.076923 | 0.068493 | 0.397260 | 0.712329 | 3.023973 | 0.401235 | 0.831336 | 0.740011 | 0.832742 |

Hard-negative behavior on test:

| negative | pairwise accuracy |
|---|---:|
| small_gaussian_perturbation | 0.582192 |
| action_matched_other_sequence | 0.753425 |
| reversed_true_sequence | 0.806507 |
| turn_sign_flipped_sequence | 0.986301 |
| dx_scaled_sequence | 0.388699 |

Ranking v2 decision:

- Pairwise, top-3, mean-rank, and turning-heavy pairwise metrics are strong.
- Top-1 is not clearly above random on test for the selected metric.
- The minimum ranking-v2 gate fails.
- Do not proceed to CEM/MPC yet.
- The next work should improve goal scoring before planner implementation:
  better DINO-space goal distance, target offset/frameskip, sequence-aware
  scoring, or action/latent alignment audit.

Current backbone decision:

- Main transition backbone remains
  `ActionAffineWarpResidualFull + H=4 rollout loss`.
- FiLM remains the residual action-conditioning mechanism.
- Fixed 3x3 FiLM remains stopped.
- Transformer/AdaLN remains a later optional comparison, not the current path.
- ShiftBlend remains only a future speed surrogate if affine-warp inference
  becomes too slow in a larger candidate-loop context.

## AWR-WM-Stable Solution 1 Update

The next task paused planner/ranking work and tested only stable training
objectives for the existing AWR-WM backbone. No planner, ranking loop, CEM, MPC,
goal scoring, DINOv2 re-encoding, remote server, Transformer, or AdaLN model was
used.

Norm counterfactual gate:

| horizon | no correction final NMSE | oracle true-norm final NMSE | decision |
|---|---:|---:|---|
| H=8 | 0.557176 | 0.644401 | skip norm loss |
| H=12 | 0.632046 | 0.734205 | skip norm loss |

The oracle true-norm correction worsened long-horizon final NMSE, so the norm
loss experiment was skipped.

Stable sweep command:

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

The runner trained only `action_affine_warp_residual_full`. It evaluated the
current best checkpoint and two small stable objectives:

- `E1_mixed_h4_h8`: `L_1step + 0.5 * L_H4 + 0.25 * L_H8`.
- `E3_mixed_h4_h8_turn_highdelta`: same objective with turning/high-delta
  sample weighting.

Test overall:

| model | H1 final | H4 cumulative | H4 final | H8 cumulative | H8 final | H12 cumulative | H12 final |
|---|---:|---:|---:|---:|---:|---:|---:|
| previous current best | 0.312047 | 0.397360 | 0.462502 | 0.458516 | 0.557176 | 0.504784 | 0.632046 |
| E1 mixed H4/H8 | 0.313345 | 0.393191 | 0.452519 | 0.446100 | 0.529877 | 0.482401 | 0.579786 |
| E3 weighted | 0.313810 | 0.394207 | 0.454115 | 0.447918 | 0.532918 | 0.484737 | 0.582998 |

Test subset final NMSE:

| model | horizon | turning-heavy | strongest-turn | forward-fast | high latent-delta |
|---|---:|---:|---:|---:|---:|
| previous current best | H=4 | 0.507560 | 0.536491 | 0.497587 | 0.525874 |
| previous current best | H=8 | 0.583749 | 0.613837 | 0.602574 | 0.617339 |
| E1 mixed H4/H8 | H=4 | 0.497381 | 0.525707 | 0.484558 | 0.518123 |
| E1 mixed H4/H8 | H=8 | 0.555373 | 0.586405 | 0.575133 | 0.591843 |
| E3 weighted | H=4 | 0.498945 | 0.526333 | 0.486444 | 0.519076 |
| E3 weighted | H=8 | 0.558538 | 0.588928 | 0.574695 | 0.593334 |

Decision:

- `E1_mixed_h4_h8` is the best AWR-WM-Stable checkpoint candidate.
- It improves H=8 final NMSE by 4.90% and H=12 final NMSE by 8.27% relative to
  the previous current best.
- It also improves H=8 turning-heavy final NMSE by 4.86% and strongest-turn
  final NMSE by 4.47%.
- One-step final NMSE worsens only 0.42%, which is acceptable for this stable
  objective.
- E3 also improves over the previous checkpoint but is slightly weaker overall.

Updated next step:

Keep planner/ranking paused. Treat
`checkpoints/recon_awr_wm_stable/E1_mixed_h4_h8/best.pt` as the next transition
checkpoint candidate and run targeted prediction/failure diagnostics on that
checkpoint before returning to goal scoring or planner prototypes.

## ActionCond-v1 H8 Consolidated Decision

The H8 ActionCond-v1 branch is now decision-complete for the current acceptance
scope. This section is documentation only: no planner, ranking, CEM, MPC, goal
scoring, DINOv2 re-encoding, H12 acceptance gate, A2 delta loss, norm loss, or
endpoint reverse/ranking loss was used.

Current accepted baseline:

- `A0_split` is promoted as the main H8 ActionCond-v1 baseline.
- Checkpoint path:
  `checkpoints/recon_awr_wm_actioncond_v1/a0_split/best.pt`.
- Architecture: A0-split keeps the affine warp branch conditioned on the
  original normalized 3D local action `[dx_local, dy_local, dyaw]`, and gives
  the FiLM/residual branch the normalized 9D ActionCond-v1 feature:
  `[dx_local, dy_local, dyaw, x_cum, y_cum, yaw_cum, step01, sin_step, cos_step]`.
- The cumulative SE(2) pose is computed from raw unnormalized actions before
  feature normalization.

Status summary:

| model | status | reason |
|---|---|---|
| `E1_mixed_h4_h8` | superseded stable predecessor | improved H8 rollout stability, but retained endpoint ordered-action weakness |
| `A0_split` | accepted main baseline | fixed the main action-conditioning weakness and passed latency after vectorized feature construction |
| `A1_path` | stable positive ablation, not promoted | H8 improved, but path NMSE improved only 0.204% vs A0 and early steps/strongest subset regressed slightly |
| `A1b_mixed_path` | stronger positive ablation than A1, not promoted | H8 and path improved, but path NMSE improved only 0.311% vs A0 and endpoint SE2 to H8 reverse-gap correlation did not improve over A0 |

Key H8 comparison:

| model | H1 NMSE | H8 NMSE | path NMSE | H8 norm ratio | endpoint SE2 -> H8 reverse corr | decision |
|---|---:|---:|---:|---:|---:|---|
| `E1_mixed_h4_h8` | 0.308190 | 0.529877 | 0.446100 | 0.806969 | -0.062835 | superseded |
| `A0_split` | 0.307147 | 0.524185 | 0.442822 | 0.784475 | 0.134793 | promoted |
| `A1_path` | 0.307487 | 0.521883 | 0.441919 | 0.787284 | 0.129990 | ablation only |
| `A1b_mixed_path` | 0.307884 | 0.521113 | 0.441445 | 0.787069 | 0.121676 | ablation only |

Decision:

- The main improvement came from action-conditioning structure, not path-loss
  reweighting.
- `A0_split` is the main baseline for later H8 latent world-model comparisons.
- `A1_path` and `A1b_mixed_path` should be retained as evidence that path
  objectives are stable, but neither should replace A0 under the current gate.
- Do not proceed to planner/ranking/CEM/MPC from this branch.
- Do not proceed to A2 unless the next research goal is specifically
  delta-dynamics supervision.

Updated next-step options:

- Option A: freeze `A0_split` and move to the next independent solution branch.
- Option B: if continuing ActionCond-v1 research, run `A2_from_A0` with a very
  small delta cosine loss. Start from A0, not from A1 or A1b, and keep the scope
  H8-only.

Recommended next step: Option A unless the next research question is explicitly
delta-dynamics supervision.
