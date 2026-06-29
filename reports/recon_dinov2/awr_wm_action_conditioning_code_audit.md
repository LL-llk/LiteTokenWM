# AWR-WM Action Conditioning Code Audit

Scope: H8 action-conditioned latent world model code audit only. No training, DINOv2 re-encoding, checkpoint edits, planner, ranking, CEM, MPC, or goal scoring were run.

Current diagnostic context:

- The latest H8 action geometry audit decided `MODEL_ENDPOINT_ORDER_WEAK`.
- Reversed H8 actions have large SE(2) endpoint/path geometry gaps, but E1 H8 latent endpoint reverse gap remains near zero.
- Path latent reverse gap and delta cosine reverse gap are positive, so the model uses action content and path-level temporal order, but endpoint ordered-action sensitivity is weak.

## Files Audited

- `src/recon_latents/models.py`
- `src/recon_latents/actions.py`
- `tools/recon/run_latent_action_ablations.py`
- `tools/recon/run_latent_warp_diagnostic.py`
- `tools/recon/run_latent_warp_rollout_loss.py`
- `tools/recon/run_awr_wm_stable_sweep.py`
- `tools/recon/eval_awr_wm_h8_action_diagnostics.py`
- `tools/recon/eval_h8_action_geometry_audit.py`

## Current Data And Action Flow

The cached latent dataset returns raw continuous action windows from `actions_continuous[t : t + horizon]`, so an H8 window enters training/eval as `[B, 8, 3]` with dimensions `[dx_local, dy_local, dyaw]` (`tools/recon/run_latent_action_ablations.py:89-103`).

Actions are pose-derived controls, not raw robot commands. The continuous action definition is:

- `dx_local`: global position delta rotated into the previous yaw frame.
- `dy_local`: lateral delta in the previous yaw frame.
- `dyaw`: wrapped yaw difference.

This is implemented in `derive_continuous_actions()` (`src/recon_latents/actions.py:27-44`).

Action normalization uses train-split mean/std standardization via `ActionNormalizer.fit(..., clip=False)` and `ActionNormalizer.transform()` (`src/recon_latents/actions.py:63-111`). Eval/training selects the configured action preset and then normalizes (`tools/recon/run_latent_warp_diagnostic.py:361-367`). For the current full AWR-WM checkpoints, `action_preset="full"`, so all three continuous action dimensions are used.

E1 uses the existing `action_affine_warp_residual_full` backbone and changes the training objective, not the action-conditioning architecture. The stable sweep asserts the existing full backbone, creates `VariantSpec("action_affine_warp_residual_full", "action_affine_warp_residual", "full")`, and saves the same model config (`tools/recon/run_awr_wm_stable_sweep.py:92-95`, `tools/recon/run_awr_wm_stable_sweep.py:290-349`).

## Answers

### Does the transition model consume the full `[B,8,3]` action sequence?

Partly. The rollout API receives the full action sequence as `[B, H, A]`. The model does not encode that sequence as a whole. In `ActionAffineWarpResidual.rollout()`, the loop slices one action per step with `actions[:, t]` and calls the one-step transition repeatedly (`src/recon_latents/models.py:343-349`).

So the rollout consumes all eight actions over time, but the transition block never sees the full `[B,8,3]` tensor at once.

### During rollout step `k`, does it use the corresponding action `a_k`?

Yes. The rollout loop preserves index order and passes `actions[:, t]` to the transition at step `t` (`src/recon_latents/models.py:343-349`). This also holds for `ActionAffineWarpOnly.rollout()` (`src/recon_latents/models.py:236-242`).

### Is action order preserved in the forward path?

Yes at the rollout loop level. Reversal changes which per-step action is applied at each recurrent latent state. There is no pooling or sorting that destroys sequence order before the model.

However, action order is represented only implicitly through recurrent application of a time-shared one-step transition. The model has no explicit notion of "this is step 1" versus "this is step 8", and no explicit cumulative pose feature that says where the action sequence has carried the agent by step `k`.

### Is there any pooling/flattening/aggregation that could make reversal weak?

No direct pooling, flattening, or order-invariant aggregation was found in the action forward path.

The likely weakness is not accidental action aggregation. It is architectural: each step uses the same action MLP on the local normalized action only. The model must infer long-horizon ordered geometry indirectly through repeated latent warps and residuals.

### Is there any step embedding or positional encoding for action time?

No. The current model has no learned step embedding, sinusoidal step feature, horizon-position feature, or action-time positional encoding. The same `ActionAffineWarpResidual.forward(z_t, action_t)` block is reused for every rollout step (`src/recon_latents/models.py:333-349`).

### How is action normalized?

Raw action windows are selected by `select_action_dims()` and standardized by train-split mean/std (`src/recon_latents/actions.py:73-111`, `src/recon_latents/actions.py:158-166`). The diagnostic/training helper applies this in `prepare_actions()` (`tools/recon/run_latent_warp_diagnostic.py:361-367`). Stable E1 reuses the current checkpoint normalizer (`tools/recon/run_awr_wm_stable_sweep.py:92-95`).

Important ActionCond-v1 constraint: SE(2) cumulative pose features should be computed from raw unnormalized `[dx_local, dy_local, dyaw]` first, then normalized as model input features. Integrating z-scored controls would be geometrically wrong.

### Where is action injected into the transition block?

Action is injected in two places:

1. Affine warp parameters: `ActionAffineWarpOnly.action_mlp(action_t)` maps the current action to `[rotation, log_scale, tx, ty]`, bounds the values, builds an affine grid, and warps the latent grid (`src/recon_latents/models.py:193-230`).
2. FiLM residual correction: `ActionAffineWarpResidual.film_mlp(action_t)` maps the same current action to per-channel `gamma, beta`, which FiLM-modulates the residual hidden map after a 1x1 projection and group norm (`src/recon_latents/models.py:300-335`).

This is concat-free action conditioning at the spatial tensor level: action enters through warp control and FiLM modulation, not by concatenating action maps onto latent channels.

### Does current E1 supervision force endpoint ordered-action sensitivity?

Only indirectly. E1 trains the same backbone with a mixed objective:

`step_loss[:, 0] + lambda_h4 * mean(step_loss[:, :4]) + lambda_h8 * mean(step_loss[:, :8])`

using `lambda_h4=0.5` and `lambda_h8=0.25` for E1 (`tools/recon/run_awr_wm_stable_sweep.py:56-64`, `tools/recon/run_awr_wm_stable_sweep.py:375-386`). This is path supervision over H1-H8, but it does not add endpoint-specific reversed-action discrimination, explicit action geometry features, or time indexing.

## Diagnosis

The current code is not silently dropping the H8 sequence, and it is not reversing the wrong dimension. The model receives all H8 actions in order through recurrent rollout, and step `k` uses action `a_k`.

The weakness is more specific:

- The transition is a time-shared one-step Markov block.
- Each action MLP sees only the current normalized local action.
- There is no explicit step index.
- There is no explicit cumulative SE(2) pose/action geometry.
- The affine warp is learned from single-step action features and bounded to a SIM(2)-style warp.

Given the geometry audit, the neutral H8 endpoint reverse gap is therefore best interpreted as model-side endpoint order weakness, not a data-loader or action-transform bug.

## Minimal Safe ActionCond-v1 Modification

The smallest safe modification is to add an action feature adapter before the existing AWR-WM block:

For each H8 raw action sequence, compute per-step features:

- Raw local action: `[dx_local, dy_local, dyaw]`.
- SE(2) cumulative pose after step `k`: `[x_cum_k, y_cum_k, yaw_cum_k]`.
- Step embedding: small deterministic or learned features for `k`, for example normalized step index plus `sin/cos` of step index.

Then normalize these features using train-split statistics and feed the expanded per-step vector to the existing action warp and FiLM MLPs by increasing `action_dim`.

This preserves the existing rollout API and output tensor format, touches only model/training/eval action preparation code, and avoids planner/ranking/CEM/MPC changes. It also directly targets the failure mode: endpoint ordered-action geometry is made available to each one-step transition instead of being recoverable only through recurrent latent state.

## Non-Goals For This Stage

- Do not change checkpoint files.
- Do not re-encode DINOv2.
- Do not add goal scoring.
- Do not modify planner/ranking/CEM/MPC.
- Do not add a transformer, ConvGRU, diffusion model, or large sequence model.
- Do not change action semantics; continuous pose-derived actions remain primary.
