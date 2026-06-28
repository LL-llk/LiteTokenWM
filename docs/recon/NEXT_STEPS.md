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

- If the minimal baseline passes, try a CNN+FiLM 3x3 residual model next.
- If rollout drifts, try multi-step training or ConvGRU+FiLM.
- If one-step fails, revisit action normalization, latent loss, and action/latent
  alignment before increasing model capacity.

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
