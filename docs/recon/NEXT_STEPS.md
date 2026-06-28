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
- The next diagnostic should be an action-warp-residual model or a direct review
  of action/latent alignment and loss, not a larger generic backbone.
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
