# Lightweight Backbone Design

This document plans the next small action-conditioned latent dynamics models for
the validated RECON DINOv2-S/14 patch-latent dataset. It does not claim that the
current system can plan yet, and it does not introduce reconstruction,
diffusion, CEM, or MPC.

Validated latent root:

```text
data/processed/recon_dinov2_vits14_224
```

Current data contract:

- `patch_latents`: `[T, 16, 16, 384]` float16, stored NHWC
- `actions_continuous`: `[T - 1, 3]` float32
- primary action: `a_t = [dx_local, dy_local, dyaw]`
- `actions_atomic_onehot`: `[T, 5]` float32, auxiliary metadata only
- transition alignment: `z_t, a_t -> z_{t+1}`

## Conceptual Grounding

The backbone plan follows a feature-space prediction direction rather than a
pixel-generation direction.

- DINO showed that self-supervised ViT features can expose spatial/semantic
  structure, including emergent segmentation-like information in patch-token
  features.
- DINOv2 extended this direction into robust frozen visual features that transfer
  to image-level and dense/pixel-level tasks.
- MSN is relevant because it uses joint-embedding learning with masked views
  while avoiding direct pixel or token reconstruction as the objective.
- I-JEPA and V-JEPA are relevant because they frame representation-space
  prediction as a non-generative way to learn or use visual world structure.

These papers support the choice to model transitions in DINO feature space, but
they do not prove that RECON navigation planning will work. That still has to be
validated locally.

References:

- DINO, "Emerging Properties in Self-Supervised Vision Transformers":
  <https://arxiv.org/abs/2104.14294>
- DINOv2, "Learning Robust Visual Features without Supervision":
  <https://arxiv.org/abs/2304.07193>
- MSN, "Masked Siamese Networks for Label-Efficient Learning":
  <https://arxiv.org/abs/2204.07141>
- I-JEPA, "Self-Supervised Learning from Images with a Joint-Embedding
  Predictive Architecture": <https://arxiv.org/abs/2301.08243>
- V-JEPA, "Revisiting Feature Prediction for Learning Visual Representations
  from Video": <https://arxiv.org/abs/2404.08471>

## What The DINO Latent Represents

Each frame is represented as a `16 x 16` grid of patch tokens with 384 channels.
For the current `224 x 224` encoder input, each token corresponds to a DINOv2
patch location. This is best treated as a spatial semantic/geometric feature map:
local patch tokens preserve image layout, while channels encode learned visual
features from the frozen DINOv2 encoder.

It is not a reversible image latent. It is also not an explicit depth map,
occupancy grid, metric map, or dynamics state. Any downstream planner that scores
trajectories in this space must prove that DINO-space distances correlate with
navigation progress before using them as control objectives.

The latest local reading found:

- 80 shards, 5049 frames, 4969 transitions
- 0 bad latent shards
- 0 NaN/Inf latent values
- trajectory length min/mean/median/max: 7 / 63.1 / 44 / 269 frames
- one-step windows: train 3973, val 388, test 608
- H=4 windows: train 3781, val 364, test 584
- global latent mean/std: 0.0366 / 2.4378
- frame latent L2 norm mean/std: 764.33 / 11.16
- transition cosine similarity mean/std: 0.7881 / 0.0926

## Why Latent Dynamics Is Plausible

The first minimal baseline already beat identity:

- one-step validation normalized MSE improvement: about 20.2%
- one-step test normalized MSE improvement: about 19.8%
- H=4 validation rollout normalized MSE improvement: about 21.0%
- H=4 test rollout normalized MSE improvement: about 21.7%

That result is important because identity is a strong baseline for temporally
smooth DINO latents. A model that predicts a residual `delta_z` is better matched
to this setting than a model that predicts the full next state from scratch:

```text
z_pred = z_t + delta_z_pred
```

The deeper latent reading also found action-latent signal:

- `corr(dx_local, ||delta_z||) = 0.7858`
- `corr(dy_local, ||delta_z||) = -0.0394`
- `corr(dyaw, ||delta_z||) = -0.0449`
- `corr(abs(dyaw), ||delta_z||) = 0.6083`
- straight-heavy transitions have lower mean delta norm than turning-heavy
  transitions
- fast-forward transitions have higher mean delta norm than slow-forward
  transitions

Signed `dyaw` has weak correlation with delta magnitude because left and right
turns can produce similar-magnitude feature changes with opposite signs. The
model should still receive signed `dyaw`, but evaluation must include
turning-heavy subsets and action-dimension ablations.

The action ablations are now complete for the Conv1x1 residual family:

| model | test one-step NMSE | test H=4 NMSE | one-step vs no_action | H=4 vs no_action |
|---|---:|---:|---:|---:|
| no_action | 0.351431 | 0.456097 |  |  |
| dx_only | 0.344340 | 0.452039 | 2.02% | 0.89% |
| dy_only | 0.349021 | 0.453546 | 0.69% | 0.56% |
| dyaw_only | 0.346763 | 0.452287 | 1.33% | 0.84% |
| dx_dyaw | 0.343157 | 0.450172 | 2.35% | 1.30% |
| full | 0.343038 | 0.449780 | 2.39% | 1.39% |

Turning-heavy test subset:

| model | one-step NMSE | H=4 NMSE | one-step vs no_action | H=4 vs no_action |
|---|---:|---:|---:|---:|
| no_action | 0.441960 | 0.521729 |  |  |
| dx_only | 0.438920 | 0.520094 | 0.69% | 0.31% |
| dy_only | 0.437861 | 0.524697 | 0.93% | -0.57% |
| dyaw_only | 0.435264 | 0.525551 | 1.52% | -0.73% |
| dx_dyaw | 0.435975 | 0.521957 | 1.35% | -0.04% |
| full | 0.435525 | 0.521237 | 1.46% | 0.09% |

The ablations show that action conditioning matters beyond no-action dynamics,
but only modestly for this tiny Conv1x1 architecture. `dx_local` dominates broad
improvement. `dyaw` is useful for one-step turning-heavy predictions, but the
Conv1x1 family does not yet produce a meaningful H=4 turning-heavy rollout gain.
This is exactly the gap the next spatial FiLM model should target.

## What Must Still Be Proven

Before any planning claim:

- an action-conditioned spatial model must beat the no-action baseline by more
  than the small Conv1x1 margins
- signed `dyaw` must matter on turning-heavy transitions, especially H=4 rollout
- recursive rollout error must degrade smoothly with horizon
- goal scoring in DINO space must correlate with real navigation progress
- candidate trajectory scoring must rank real future action sequences above
  perturbed or mismatched sequences

The current baseline proves only that a small action-conditioned residual model
contains predictive signal over identity under local one-step and H=4 metrics.

## Candidate 0: NoActionResidualCNN

Purpose: ablation.

Input:

```text
z_t: [384, 16, 16]
```

Architecture:

- `1x1 Conv2d 384 -> 96`
- GroupNorm + SiLU
- depthwise separable `3x3` spatial block
- `1x1 Conv2d 96 -> 384`
- residual output: `z_pred = z_t + alpha * delta_z_pred`

This model receives no action. If it is close to the action-conditioned model,
the action pathway is not doing enough.

## Candidate 1: ActionFiLM3x3Lite

This is the recommended next backbone.

Input:

```text
z_t: [384, 16, 16]
a_t: [3]
```

Architecture:

```text
1x1 Conv2d 384 -> 96
GroupNorm + SiLU
Action MLP normalized action -> FiLM gamma/beta
Depthwise separable 3x3 spatial block
1x1 Conv2d 96 -> 96
GroupNorm + FiLM + SiLU
1x1 Conv2d 96 -> 384
z_pred = z_t + alpha * delta_z_pred
```

Implementation notes:

- keep `hidden_dim = 96` by default
- use GroupNorm rather than BatchNorm because trajectories and batches are small
- use depthwise separable `3x3` to add local spatial mixing cheaply
- zero-initialize the final projection so training starts near identity
- initialize `alpha` small or learn it from a small positive value
- keep the parameter budget around 100k-300k

Why this is lightweight:

- DINOv2 is frozen
- the model operates on `16 x 16` feature maps, not pixels
- spatial mixing is local and depthwise separable
- action conditioning is a small FiLM MLP
- the model predicts a residual delta rather than a full feature map from
  scratch

## Candidate 2: TokenMixerLite

Optional later candidate.

Input:

```text
256 tokens x 384 channels
```

Architecture sketch:

- flatten `16 x 16` patches to 256 tokens
- linear projection `384 -> 96`
- small MLP-Mixer or local attention block
- action token or FiLM conditioning
- projection back to 384 channels
- residual output

This has higher risk with only 80 trajectories because it has fewer spatial
inductive biases than a CNN and may overfit patch-token relationships.

## Losses And Metrics

Training losses:

- one-step MSE
- one-step normalized MSE
- cosine distance
- delta MSE, comparing `delta_z_pred` to `z_{t+1} - z_t`

Evaluation metrics:

- one-step validation/test NMSE
- one-step validation/test cosine distance
- H=4 recursive rollout NMSE
- H=4 recursive rollout cosine distance
- turning-heavy subset NMSE
- no-action ablation gap
- dx-only vs dyaw-only vs dx+dyaw ablation
- continuous-action vs atomic-only ablation

Subset definitions should come from train-split or audit thresholds, then be
applied consistently to val/test.

## Recommended Experiment Order

1. Done: run the no-action ablation.
2. Done: run action-dimension ablations: dx-only, dy-only, dyaw-only, dx+dyaw,
   full action.
3. Done: train and audit `ActionFiLM3x3Lite` one-step.
4. Done: train and audit the Action-Warp-Residual diagnostic.
5. Next: add H=4 multi-step rollout training to the lightweight
   Action-Warp-Residual family.
6. Run goal latent scoring sanity checks using real future goals and perturbed
   candidate trajectories.
7. Only after those pass, test CEM/MPC-style candidate ranking in latent space.

## Stop Criteria

Do not increase model capacity if:

- no-action remains within a small margin of action-conditioned performance after
  adding lightweight spatial mixing
- turning-heavy H=4 rollout does not benefit from signed `dyaw`
- H=4 rollout is unstable or worse than identity
- goal-distance ranking fails on real future windows

In those cases, revisit action normalization, loss weighting, action/latent
alignment, or goal-distance definitions before building a planner.

Current decision:

`ActionFiLM3x3Lite` has now been tested as a targeted diagnostic model, not as a
planner. It uses hidden dim 96, depthwise separable 3x3 spatial mixing,
GroupNorm, SiLU, FiLM action conditioning, zero-initialized residual projection,
and a learnable residual scale initialized to 0.1.

Results:

| model | params | one-step test NMSE | H=4 test NMSE | turning-heavy H=4 |
|---|---:|---:|---:|---:|
| no_action_3x3 | 84865 | 0.356605 | 0.470633 | 0.550314 |
| action_film_3x3_dx_dyaw | 103777 | 0.343060 | 0.457191 | 0.537467 |
| action_film_3x3_full | 103873 | 0.343301 | 0.458952 | 0.540132 |

Conv1x1 references:

- full Conv1x1 H=4 test NMSE: 0.449780
- full Conv1x1 turning-heavy H=4 test NMSE: 0.521237
- no-action Conv1x1 H=4 test NMSE: 0.456097
- no-action Conv1x1 turning-heavy H=4 test NMSE: 0.521729

Gate result:

- ActionFiLM3x3Lite beats NoAction3x3 overall and on turning-heavy H=4.
- ActionFiLM3x3Lite does not beat the prior full Conv1x1 H=4 baseline.
- ActionFiLM3x3Lite does not beat the prior full Conv1x1 turning-heavy H=4
  baseline.
- The strong turning-heavy target of `<= 0.510` was not met.
- Parameter and latency budgets were acceptable on local MPS.

Interpretation:

Local 3x3 spatial mixing did not solve the important failure mode. The action
path helps relative to NoAction3x3, but the 3x3 diagnostic is worse than the
previous Conv1x1 models for H=4 rollout. This suggests the issue is not simply
missing local convolutional capacity.

Recommended next diagnostic:

This has now been completed as the Action-Warp-Residual diagnostic below. Do not
advance to CEM/MPC candidate ranking and do not claim planning ability.

## Sanity Audit After 3x3 Failure

The failed `ActionFiLM3x3Lite` gates were followed by a targeted sanity audit.
No obvious implementation bug was found.

Checked:

- no-action 3x3 control has no action path
- action 3x3 variants receive the intended selected action dimensions
- `dx_dyaw = [dx_local, dyaw]`
- `full = [dx_local, dy_local, dyaw]`
- train-split normalizers are fit only on the selected train action dimensions
- tensors are channel-first `[B, 384, 16, 16]` at model input/output
- depthwise `3x3` uses `groups=hidden_dim` and `padding=1`
- pointwise `1x1` follows the depthwise convolution
- GroupNorm is used instead of BatchNorm
- final projection outputs 384 channels and is zero-initialized
- residual output is `z_pred = z_t + alpha * delta_z_pred`
- `alpha` starts at `0.1`
- FiLM gamma/beta are produced as `2 * hidden_dim`, split correctly, and
  broadcast over spatial dimensions
- FiLM is applied after GroupNorm in the spatial block
- untrained models start exactly as identity on an audited batch
- H=4 rollout is recursive and uses the aligned action sequence

Initialization audit summary:

| model | params | alpha | initial `||z_pred-z_t||` | `MSE(z_pred,z_t)` |
|---|---:|---:|---:|---:|
| no_action_3x3 | 84865 | 0.1 | 0 | 0 |
| action_film_3x3_dx_dyaw | 103777 | 0.1 | 0 | 0 |
| action_film_3x3_full | 103873 | 0.1 | 0 | 0 |

Training interpretation:

- 3x3 models were trained only with one-step loss.
- H=4 rollout was recursive evaluation only.
- There is no multi-step rollout loss or scheduled sampling.
- Validation NMSE was still improving at epoch 10.
- One-step prediction improved, but recursive H=4 did not beat the Conv1x1
  gates, especially for turning-heavy rollout.

Conclusion:

The 3x3 result is more likely hypothesis/training-objective related than caused
by an implementation bug. Reasonable next diagnostics are:

1. Action-Warp-Residual, because turning may require action-structured spatial
   displacement rather than generic local convolution. This diagnostic has now
   passed the main gates.
2. H=4 multi-step rollout loss, because one-step training may not control
   compounding error. This is the next recommended step.
3. A focused action/latent alignment and loss audit if those diagnostics also
   fail.

## Action-Warp-Residual Diagnostic

The Action-Warp-Residual diagnostic tested whether egomotion is better modeled
as an action-induced spatial warp of the frozen DINOv2 patch-latent map than as
fixed local convolution.

The model family is intentionally small:

- `ActionAffineWarpOnly`: normalized action predicts bounded SIM(2)-style
  affine parameters: rotation, isotropic log-scale, `tx`, `ty`.
- `NoActionWarpResidualControl`: identity warp plus lightweight `1x1` residual
  correction with no action path.
- `ActionAffineWarpResidual`: action-induced affine warp plus `1x1` FiLM
  residual correction.

In PyTorch, `affine_grid` maps output coordinates to input coordinates, so the
model does not hard-code physical sign assumptions. The signs are learned from
data.

Why this diagnostic followed the 3x3 run:

- Conv1x1 FiLM proved the transition is learnable and action has modest signal.
- `dx_local` carried broad gain, while signed `dyaw` helped one-step
  turning-heavy transitions.
- Fixed local 3x3 mixing did not convert that turn signal into better H=4
  turning-heavy rollout.
- A feature warp tests a more structured spatial-displacement hypothesis without
  adding attention, reconstruction, dense flow, or a large backbone.

Conceptual grounding:

- Spatial Transformer Networks: differentiable feature warping.
- Action-conditioned video prediction and visual foresight: actions can induce
  visual motion.
- DINO-WM-style feature prediction: predict DINO patch features rather than
  pixels.
- FiLM: lightweight action conditioning for residual correction.

Limitations:

- DINO latents are not pixels, depth, or occupancy maps.
- The affine warp is not a physically exact camera model.
- Pose-derived actions are pseudo-actions, not raw controls.
- The run used one-step training only, so recursive H=4 rollout can still have
  exposure bias.

Local execution note:

- MPS forward for `affine_grid` and `grid_sample` passed.
- MPS backward failed because PyTorch 2.12.1 does not implement
  `aten::grid_sampler_2d_backward` on MPS.
- The diagnostic therefore trained locally on CPU with batch size 32 and did
  not use a remote server.

Pre-model latent warp-fit check:

| diagnostic | value |
|---|---:|
| processed transitions | 4969 |
| nonzero best integer shift fraction | 0.301268 |
| mean best-minus-zero patch cosine | 0.010091 |
| mean best shift magnitude | 0.352037 |
| turning-heavy nonzero shift fraction | 0.642800 |
| straight-low-turn nonzero shift fraction | 0.127565 |

This supports the warp hypothesis as a diagnostic inductive bias but does not
prove physical camera geometry.

Initialization sanity:

| model | params | theta identity | `MSE(z_pred,z_t)` |
|---|---:|---:|---:|
| action_affine_warp_only_dx_dyaw | 452 | true | 1.837e-12 |
| action_affine_warp_residual_dx_dyaw | 93765 | true | 1.837e-12 |
| action_affine_warp_residual_full | 93925 | true | 1.837e-12 |
| no_action_warp_residual_control | 74401 | true | 0 |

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

H=4 test subset normalized MSE:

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

Critical gate result:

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

- Action-induced warp helped more than fixed 3x3 local mixing.
- Warp-only already beat the old Conv1x1 and 3x3 H=4 gates, so the warp itself
  contributes.
- Warp-residual improved beyond warp-only, but residual correction did not
  dominate the warp signal; the residual/warp norm stayed below 1.
- Full action outperformed `dx_dyaw` in this run, so `dy_local` was useful or at
  least not harmful in this parameterization.
- The turning-heavy and strongest-turn H=4 failure modes improved materially.

Next decision:

Proceed to H=4 multi-step training for `ActionAffineWarpResidual`, keeping
`dx_dyaw` as the prioritized setting and `full` as the secondary comparison.
If action remains weak under multi-step training, test target-offset or
frameskip before increasing backbone size. If warp parameters become saturated
or incoherent, revisit action/latent alignment. Do not proceed to CEM/MPC yet.

## Rollout Loss And Ranking Update

The Action-Warp-Residual result was reproduced exactly under the local
`--device auto` path. Because MPS has `grid_sample` forward support but not
`grid_sample` backward support in PyTorch 2.12.1, warp training selected local
CPU. No remote server was used.

Reproduced one-step-trained full Action-Warp-Residual:

| metric | value |
|---|---:|
| one-step test NMSE | 0.310842 |
| H=4 test NMSE | 0.407421 |
| turning-heavy H=4 NMSE | 0.471021 |
| strongest-turn H=4 NMSE | 0.493009 |

Learned warp-parameter audit on the test split:

| model | mean warp magnitude | saturation any % | corr(warp mag, abs dyaw) | turning-heavy - straight | residual/warp |
|---|---:|---:|---:|---:|---:|
| warp_only_dx_dyaw | 0.049164 | 0 | 0.906006 | 0.041533 | n/a |
| warp_residual_dx_dyaw | 0.044975 | 0 | 0.847838 | 0.034967 | 0.711250 |
| warp_residual_full | 0.048098 | 0 | 0.958734 | 0.051111 | 0.649717 |

The affine parameter signs should not be read as direct physical signs because
PyTorch `affine_grid` maps output coordinates to input coordinates. The useful
finding is empirical: warp magnitude tracks turning magnitude, turning-heavy
windows use larger warps than straight-low-turn windows, and no bounded
parameter saturates. The full model also shows empirical `dy_local` coupling,
mostly through `ty` or warp magnitude.

Mixed H=4 rollout-loss training used:

```text
L = L_1step + lambda_rollout * mean_h L_rollout_h
L terms = normalized_mse + cosine_distance
```

Results:

| model | one-step test | H=4 test | turning-heavy H=4 | strongest-turn H=4 | forward-slow | forward-fast |
|---|---:|---:|---:|---:|---:|---:|
| previous full warp-residual | 0.310842 | 0.407421 | 0.471021 | 0.493009 | 0.374295 | 0.424345 |
| full lambda 0.25 | 0.311337 | 0.399164 | 0.462442 | 0.483864 | 0.367292 | 0.414607 |
| full lambda 0.5 | 0.311814 | 0.397178 | 0.460591 | 0.482040 | 0.365266 | 0.413004 |

The rollout loss improved H=4 stability and turning-heavy/strongest-turn
performance while only slightly worsening one-step NMSE. `lambda_rollout=0.5`
is the best current lightweight transition checkpoint.

Offline goal-ranking sanity used the `lambda_rollout=0.5` checkpoint and seven
candidate action sequences: true, normalized-zero, shuffled within trajectory,
shuffled from another trajectory, small perturbation, large perturbation, and
reversed. The primary metric was final-step patchwise cosine distance to
`z_{t+4}`.

| split | top1 | random top1 | top2 | mean rank | pairwise | turning pairwise | minimum | strong |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| val | 0.219780 | 0.142857 | 0.596154 | 2.365385 | 0.772436 | 0.745833 | pass | fail |
| test | 0.210616 | 0.142857 | 0.606164 | 2.400685 | 0.766553 | 0.736407 | pass | fail |

Candidate mean final-step patchwise cosine distances on test:

| candidate | distance |
|---|---:|
| true_sequence | 0.262995 |
| zero_sequence | 0.285704 |
| shuffled_within_trajectory | 0.291629 |
| shuffled_from_other_trajectory | 0.297340 |
| perturbed_sequence_small | 0.263956 |
| perturbed_sequence_large | 0.276737 |
| reversed_sequence | 0.263129 |

Implications:

- The true action sequence is usually closer than corrupted alternatives in
  pairwise comparisons.
- Top-1 accuracy is above random but not strong.
- Ranking does not collapse on turning-heavy windows.
- Sequence-average distances are stronger than final-step-only ranking, so
  future goal scoring may need a sequence-aware or offset-aware distance.
- Planning ability is not established by this result.

Current design decision:

The next step may be an offline CEM/MPC-style candidate-ranking prototype using
the H=4 rollout-loss checkpoint, but it should be treated as a diagnostic
ranking prototype, not a planner. If that prototype is weak, prioritize
target-offset/frameskip, better DINO-space goal distance, or action/latent
alignment audits before increasing model capacity.

## Inference Speed And Hard-Negative Ranking

The current best checkpoint is:

```text
checkpoints/recon_latent_warp_rollout_loss/action_affine_warp_residual_full_lambda_0_5/best.pt
```

Forward-only inference benchmark:

| device | single-step | H=4 rollout | H=8 rollout | K=128 H=4 | candidates/sec at K=128 |
|---|---:|---:|---:|---:|---:|
| CPU | 0.301 ms | 1.322 ms | 2.517 ms | 155.282 ms | 820.2 |
| MPS | 0.943 ms | 2.905 ms | 5.658 ms | 17.876 ms | 7094.8 |

MPS is the right inference device for batched candidate ranking. The MPS
`grid_sample` backward limitation only affects training; forward inference is
stable and fast. Because K=128, H=4 is far below 500 ms on MPS,
`ActionShiftBlendResidual` was not implemented in this stage. It remains a
future speed surrogate only if affine-warp inference becomes too slow in a
larger loop.

Goal-ranking v2 used a harder 13-candidate set:

- true sequence
- zero and train-mean sequences
- small, medium, and large action perturbations
- reversed sequence
- same-trajectory nearby and far wrong segments
- other-trajectory random and action-matched sequences
- turn-sign flipped sequence
- dx-scaled sequence

Validation selected `sequence_average_patchwise_cosine` as the best fixed
distance. Results:

| split | top1 | random top1 | top3 | random top3 | mean rank | pairwise | hard pairwise | turning pairwise |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| val | 0.098901 | 0.076923 | 0.758242 | 0.230769 | 2.903846 | 0.841346 | 0.762821 | 0.839583 |
| test | 0.068493 | 0.076923 | 0.712329 | 0.230769 | 3.023973 | 0.831336 | 0.740011 | 0.832742 |

The fixed distance works well pairwise and for top-3, but not for top-1 under
hard negatives. The dx-scaled negative is especially difficult, with test
pairwise accuracy `0.388699`; small Gaussian perturbations are also difficult
at `0.582192`.

Design conclusion:

- Keep `ActionAffineWarpResidualFull + H=4 rollout loss` as the main transition
  model.
- Do not replace it with fixed 3x3 FiLM or a large Transformer/AdaLN at this
  point.
- Do not add ShiftBlend unless speed becomes a real bottleneck.
- Do not proceed to CEM/MPC yet, because hard-negative top-1 ranking failed.
- Next modeling work should target goal scoring: sequence-aware objective,
  target-offset/frameskip, calibrated DINO-space distance, or action/latent
  alignment checks.

## AWR-WM-Stable Objective Update

Planner and ranking work was paused to execute Solution 1: improve the current
AWR-WM transition model without changing the backbone. The stable sweep kept the
same architecture:

```text
ActionAffineWarpResidualFull
a_t = [dx_local, dy_local, dyaw]
```

No DINOv2 re-encoding, planner, ranking loop, CEM, MPC, Transformer, AdaLN,
image reconstruction, or remote server was used.

Norm drift was checked first with post-hoc counterfactual rescaling. Oracle
true-norm correction made long-horizon NMSE worse:

| horizon | baseline final NMSE | oracle norm final NMSE |
|---|---:|---:|
| H=8 | 0.557176 | 0.644401 |
| H=12 | 0.632046 | 0.734205 |

This means norm shrink is observable but not the main standalone fix. Norm loss
was skipped for the stable sweep.

Stable training objective:

```text
L = L_1step + lambda_h4 * L_rollout_H4 + lambda_h8 * L_rollout_H8
L terms = normalized_mse + cosine_distance
```

Experiments:

| experiment | lambda H4 | lambda H8 | norm loss | sample weighting |
|---|---:|---:|---:|---|
| E1 mixed H4/H8 | 0.5 | 0.25 | 0 | none |
| E3 weighted | 0.5 | 0.25 | 0 | turning/high-delta, 1.5x capped at 2.0 |

Test results:

| model | H1 final | H4 final | H8 final | H12 final | H8 norm ratio |
|---|---:|---:|---:|---:|---:|
| previous current best | 0.312047 | 0.462502 | 0.557176 | 0.632046 | 0.803090 |
| E1 mixed H4/H8 | 0.313345 | 0.452519 | 0.529877 | 0.579786 | 0.806969 |
| E3 weighted | 0.313810 | 0.454115 | 0.532918 | 0.582998 | 0.793605 |

H=8 test subset final NMSE:

| model | turning-heavy | strongest-turn | forward-fast | high latent-delta |
|---|---:|---:|---:|---:|
| previous current best | 0.583749 | 0.613837 | 0.602574 | 0.617339 |
| E1 mixed H4/H8 | 0.555373 | 0.586405 | 0.575133 | 0.591843 |
| E3 weighted | 0.558538 | 0.588928 | 0.574695 | 0.593334 |

E1 is the best current lightweight transition checkpoint candidate. It improves
H=8 final NMSE, H=12 final NMSE, turning-heavy H=8, strongest-turn H=8, and
high-delta H=8 while keeping one-step degradation small.

Current design decision:

- Main backbone is now `ActionAffineWarpResidualFull + mixed H4/H8 stable
  rollout objective`.
- The checkpoint candidate is
  `checkpoints/recon_awr_wm_stable/E1_mixed_h4_h8/best.pt`.
- The weighted E3 objective is useful evidence but not the default candidate.
- Do not add norm loss unless a future train-time objective proves useful;
  post-hoc norm correction failed this gate.
- Server rental is not needed for this scale of diagnostics.
- If E1 later fails targeted prediction/failure diagnostics, move to Solution 2:
  SE(2) warp, mixture-of-warps, dynamic-filter residual, or short history
  context.
