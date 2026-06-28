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
3. Train `ActionFiLM3x3Lite` one-step.
4. Add H=4 rollout training only if one-step and recursive H=4 metrics justify
   it.
5. Run goal latent scoring sanity checks using real future goals and perturbed
   candidate trajectories.
6. Only after those pass, test CEM/MPC-style candidate ranking in latent space.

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

Proceed to an Action-Warp-Residual diagnostic, or revisit action/latent
alignment and rollout loss before increasing generic model capacity. Do not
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
   displacement rather than generic local convolution.
2. H=4 multi-step rollout loss, because one-step training may not control
   compounding error.
3. A focused action/latent alignment and loss audit if those diagnostics also
   fail.
