# AWR-WM ActionCond-v1 Plan

Scope: design only. Do not train in this pass. Do not modify planner, ranking, CEM, MPC, DINOv2 encoding, checkpoints, or goal scoring.

## Motivation

The H8 temporal-order diagnostics show that reversed actions are nearly neutral at the H8 latent endpoint, while path-level and delta metrics are sensitive. The H8 action geometry audit shows that reversed action sequences have large SE(2) endpoint/path geometry gaps. Therefore the endpoint-neutral latent behavior is not explained by action geometry alone; it points to endpoint ordered-action weakness in the current action-conditioned transition model.

Current AWR-WM uses the full action sequence during rollout, but the transition block only sees one normalized local action at a time. There is no explicit step index and no cumulative SE(2) pose feature. ActionCond-v1 should make ordered action geometry visible with the smallest possible model change.

## Shared Design

Add an action feature adapter used by training and eval before `model.rollout()`:

1. Input raw action sequence: `[B, H, 3]` with `[dx_local, dy_local, dyaw]`.
2. Compute cumulative SE(2) poses from raw actions:
   - start pose `(x=0, y=0, yaw=0)`
   - rotate local `[dx_local, dy_local]` by current cumulative yaw
   - update position
   - update yaw with `dyaw`
   - output per-step `[x_cum_k, y_cum_k, yaw_cum_k]`
3. Add step features for each rollout step.
4. Concatenate per-step action features.
5. Fit a train-split feature normalizer and apply it to the expanded action feature tensor.
6. Feed `[B, H, A_v1]` into the existing `ActionAffineWarpResidual.rollout()` by increasing `action_dim`.

Recommended initial feature vector:

`[dx_local, dy_local, dyaw, x_cum, y_cum, yaw_cum, step01, sin_step, cos_step]`

where:

- `step01 = k / (H - 1)` for `k=0..H-1`
- `sin_step = sin(2*pi*step01)`
- `cos_step = cos(2*pi*step01)`

Expected model/code changes:

- Add a small action feature builder, ideally in `src/recon_latents/actions.py` or a narrowly scoped helper module.
- Add a train-split normalizer state for expanded action features.
- Add a new model variant name such as `action_affine_warp_residual_actioncond_v1`.
- Reuse `ActionAffineWarpResidual` with `action_dim=9`; no spatial backbone change is required.
- Update only training/eval scripts that directly prepare actions for AWR-WM diagnostics.
- Preserve latent tensor format and checkpoint separation.

Expected inference overhead:

- O(`B * H`) lightweight trigonometry and concatenation before rollout.
- Slightly larger action MLP input: `3 -> 9`.
- No extra convolutional layers, no sequence attention, no planner-side cost.

## A0: SE(2) Cumulative Pose + Step Embedding, Original E1 Loss

Purpose: test whether making ordered action geometry explicit fixes endpoint reverse sensitivity without changing the objective.

Exact input features:

- `[dx_local, dy_local, dyaw]`
- `[x_cum, y_cum, yaw_cum]` from raw-action SE(2) integration
- `[step01, sin_step, cos_step]`

Expected model/code changes:

- Add ActionCond-v1 feature preparation.
- Fit/train-store expanded action normalizer.
- Instantiate current AWR-WM with `action_dim=9`.
- Keep the same latent backbone, same warp residual block, same hidden dim unless a shape mismatch requires config plumbing.

Training objective:

- Original E1 objective only:
  - `L_1step + 0.5 * L_H4_path + 0.25 * L_H8_path`
  - each step loss remains `NMSE + cosine_distance`
- No new losses.

Acceptance gates:

- E1 baseline true-action H8 final NMSE is matched or improved.
- H1 regression is <= 1% relative to E1.
- Reversed-action H8 endpoint gap becomes clearly positive on overall or high-geometry subsets.
- Path reverse gap remains positive.
- No inference latency increase beyond a small action-prep overhead.

Failure criteria:

- H1 regression > 1%.
- H8 true-action final NMSE worsens materially.
- H8 endpoint reverse gap remains near zero on high reverse endpoint SE2 subsets.
- Action feature normalization produces unstable outliers or NaNs.

Expected inference overhead:

- Minimal. One SE(2) feature pass over H8 plus larger linear layers in the action MLPs.

## A1: A0 + H1-H8 Path Supervision

Purpose: strengthen ordered path learning while keeping the same model and no endpoint-only trick.

Exact input features:

- Same ActionCond-v1 features as A0.

Expected model/code changes:

- Same model changes as A0.
- Training script exposes an explicit H1-H8 path objective configuration.
- Evaluation remains H1-H8 stepwise, path, endpoint, and counterfactual action diagnostics.

Training objective:

- Mean step loss across H1-H8:
  - `mean_k=1..8 (NMSE_k + cosine_k)`
- Keep optional one-step anchor if needed to protect H1:
  - `L_1step + lambda_path * mean_H1_H8`
- No delta loss yet.

Acceptance gates:

- H8 final NMSE improves over E1 or stays within a very small tolerance while endpoint reverse gap improves.
- H1 regression <= 1%.
- Path NMSE and path cosine improve or stay stable.
- Reversed/shuffled/repeat/zero action gaps remain ordered as expected:
  - true best
  - reversed harmful on high-geometry subsets
  - shuffled/zero harmful
- No planner/ranking/CEM/MPC changes.

Failure criteria:

- Endpoint reverse sensitivity improves only by degrading true-action accuracy.
- H1 regression > 1%.
- Path metrics improve but endpoint reverse gap remains neutral on high-geometry subsets.
- Inference overhead becomes dominated by feature construction.

Expected inference overhead:

- Same as A0. Objective-only change does not affect inference.

## A2: A1 + Small Delta Cosine Loss

Purpose: encourage predicted latent motion direction to follow ordered action-induced motion, without introducing a large model or a goal scorer.

Exact input features:

- Same ActionCond-v1 features as A0/A1.

Expected model/code changes:

- Same ActionCond-v1 model changes.
- Add a small training-only delta cosine term:
  - `target_delta_k = z_true_{t+k} - z_true_{t+k-1}`
  - `pred_delta_k = z_pred_{t+k} - z_pred_{t+k-1}`
  - use cosine distance between deltas
- Keep loss weight small and swept narrowly.

Training objective:

- `A1_loss + lambda_delta * mean_k delta_cosine_k`
- Start with small `lambda_delta`, for example `0.02` or `0.05`.
- Do not add norm loss unless a separate gate justifies it.

Acceptance gates:

- H8 final NMSE improves or remains within tolerance versus A1.
- H1 regression <= 1%.
- Delta cosine reverse gap increases on high-geometry subsets.
- H8 endpoint reverse gap becomes positive without harming true-action endpoint metrics.
- Latent norm ratio does not degrade materially.

Failure criteria:

- Delta cosine improves but NMSE worsens materially.
- Predicted latent norm drifts more than A1.
- H8 endpoint reverse gap remains neutral on high-geometry subsets.
- Any instability or NaN in delta loss.

Expected inference overhead:

- Same as A0/A1. Delta cosine is training-only and adds no inference cost.

## Recommended Order

1. Implement A0 only.
2. Run the existing H8 action diagnostics and action geometry audit.
3. Proceed to A1 only if A0 improves endpoint ordered-action sensitivity without hurting H1.
4. Proceed to A2 only if A1 improves path metrics but endpoint/delta sensitivity is still weak.

## Acceptance Report Template

Each experiment should report:

- true-action H1-H8 stepwise NMSE/cosine/norm ratio
- H8 final NMSE overall
- H8 final NMSE on turning, strongest, high-delta, and geometry-stress subsets
- reversed/shuffled/repeat/zero action gaps at H8 endpoint
- path-level action gaps
- delta cosine action gaps
- inference latency for H8 rollout
- model parameter count
- decision: `PASS`, `CONDITIONAL_PASS`, or `FAIL`

H12 may be logged for supplementary context only, not used as an acceptance gate.
