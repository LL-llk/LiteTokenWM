# Import Usage Report

## models.py exports from `src/recon_latents/__init__.py`

- `ActionAffineWarpOnly`, `ActionAffineWarpResidual`, A0/A3/TokenLite classes, early baselines, and `count_parameters` are exported.

## Symbol Usage Evidence

### `IdentityBaseline`
```
src/recon_latents/__init__.py:24:    IdentityBaseline,
src/recon_latents/__init__.py:41:    "IdentityBaseline",
src/recon_latents/models.py:10:class IdentityBaseline(nn.Module):
archive/failed_experiments/code/tools/recon/run_latent_action_ablations.py:27:    IdentityBaseline,
archive/failed_experiments/code/tools/recon/run_latent_action_ablations.py:147:    models = {"identity": {"model": IdentityBaseline().to(device), "normalizer": None, "spec": None, "parameter_count": 0}}
tools/recon/run_latent_warp_rollout_loss.py:23:from recon_latents import ActionNormalizer, IdentityBaseline, count_parameters, select_action_dims  # noqa: E402
tools/recon/run_latent_warp_rollout_loss.py:117:        "identity": {"model": IdentityBaseline().to(device), "normalizer": None, "spec": None, "parameter_count": 0}
archive/failed_experiments/code/tools/recon/run_latent_3x3_diagnostic.py:20:    IdentityBaseline,
archive/failed_experiments/code/tools/recon/run_latent_3x3_diagnostic.py:82:        "identity": {"model": IdentityBaseline().to(device), "normalizer": None, "spec": None, "parameter_count": 0}
tools/recon/eval_latent_baseline.py:22:    IdentityBaseline,
tools/recon/eval_latent_baseline.py:37:    identity = IdentityBaseline().to(device)
tools/recon/train_latent_baseline.py:24:    IdentityBaseline,
tools/recon/train_latent_baseline.py:46:    identity = IdentityBaseline().to(device)
tools/recon/run_latent_warp_diagnostic.py:27:    IdentityBaseline,
tools/recon/run_latent_warp_diagnostic.py:98:    models = {"identity": {"model": IdentityBaseline().to(device), "normalizer": None, "spec": None, "parameter_count": 0}}
reports/recon_dinov2/today_backbone_tokenlite/git_diff.patch:11:     IdentityBaseline,
reports/recon_dinov2/today_backbone_tokenlite/git_diff.patch:19:     "IdentityBaseline",
```
### `NoActionResidualBaseline`
```
src/recon_latents/__init__.py:25:    NoActionResidualBaseline,
src/recon_latents/__init__.py:42:    "NoActionResidualBaseline",
src/recon_latents/models.py:21:class NoActionResidualBaseline(nn.Module):
archive/failed_experiments/code/configs/recon/ablate_action_dims.yaml:23:    model: NoActionResidualBaseline
archive/failed_experiments/code/configs/recon/ablate_no_action.yaml:16:  name: NoActionResidualBaseline
archive/failed_experiments/code/tools/recon/run_latent_action_ablations.py:29:    NoActionResidualBaseline,
archive/failed_experiments/code/tools/recon/run_latent_action_ablations.py:464:        return NoActionResidualBaseline(channels=384, hidden_dim=hidden_dim)
reports/recon_dinov2/today_backbone_tokenlite/git_diff.patch:12:     NoActionResidualBaseline,
reports/recon_dinov2/today_backbone_tokenlite/git_diff.patch:20:     "NoActionResidualBaseline",
```
### `Conv1x1FiLMResidualBaseline`
```
src/recon_latents/__init__.py:23:    Conv1x1FiLMResidualBaseline,
src/recon_latents/__init__.py:40:    "Conv1x1FiLMResidualBaseline",
src/recon_latents/models.py:47:class Conv1x1FiLMResidualBaseline(nn.Module):
archive/failed_experiments/code/configs/recon/ablate_action_dims.yaml:39:  name: Conv1x1FiLMResidualBaseline
archive/failed_experiments/code/tools/recon/run_latent_action_ablations.py:26:    Conv1x1FiLMResidualBaseline,
archive/failed_experiments/code/tools/recon/run_latent_action_ablations.py:470:        return Conv1x1FiLMResidualBaseline(channels=384, action_dim=len(action_dim_names(spec.action_preset)), hidden_dim=hidden_dim)
tools/recon/eval_latent_baseline.py:21:    Conv1x1FiLMResidualBaseline,
tools/recon/eval_latent_baseline.py:92:def build_model(checkpoint: dict[str, Any]) -> Conv1x1FiLMResidualBaseline:
tools/recon/eval_latent_baseline.py:94:    return Conv1x1FiLMResidualBaseline(
tools/recon/train_latent_baseline.py:23:    Conv1x1FiLMResidualBaseline,
tools/recon/train_latent_baseline.py:116:def build_model(args: argparse.Namespace) -> Conv1x1FiLMResidualBaseline:
tools/recon/train_latent_baseline.py:117:    return Conv1x1FiLMResidualBaseline(channels=384, action_dim=3, hidden_dim=args.hidden_dim)
reports/recon_dinov2/today_backbone_tokenlite/git_diff.patch:10:     Conv1x1FiLMResidualBaseline,
reports/recon_dinov2/today_backbone_tokenlite/git_diff.patch:18:     "Conv1x1FiLMResidualBaseline",
```
### `ActionAffineWarpOnly`
```
reports/workspace_cleanup/mainline_failed_code_cleanup.md:14:  - `ActionAffineWarpOnly`
src/recon_latents/__init__.py:18:    ActionAffineWarpOnly,
src/recon_latents/__init__.py:35:    "ActionAffineWarpOnly",
tools/recon/audit_warp_parameters.py:19:from recon_latents import ActionAffineWarpOnly, ActionAffineWarpResidual, ActionNormalizer, count_parameters  # noqa: E402
tools/recon/audit_warp_parameters.py:140:        if isinstance(model, ActionAffineWarpOnly):
src/recon_latents/models.py:82:class ActionAffineWarpOnly(nn.Module):
src/recon_latents/models.py:203:        self.warp = ActionAffineWarpOnly(
src/recon_latents/models.py:286:        self.warp = ActionAffineWarpOnly(
src/recon_latents/models.py:411:        self.warp = ActionAffineWarpOnly(
src/recon_latents/models.py:591:        self.warp = ActionAffineWarpOnly(
tools/recon/audit_warp_sanity.py:19:    ActionAffineWarpOnly,
tools/recon/audit_warp_sanity.py:43:        ("action_affine_warp_only_dx_dyaw", ActionAffineWarpOnly(action_dim=2), "dx_dyaw"),
tools/recon/audit_warp_sanity.py:148:    if isinstance(model, ActionAffineWarpOnly):
tools/recon/audit_warp_sanity.py:190:    warp = model if isinstance(model, ActionAffineWarpOnly) else getattr(model, "warp", None)
tools/recon/run_latent_warp_diagnostic.py:24:    ActionAffineWarpOnly,
tools/recon/run_latent_warp_diagnostic.py:408:        return ActionAffineWarpOnly(action_dim=len(action_dim_names(spec.action_preset)))
tools/recon/run_latent_warp_diagnostic.py:454:        if isinstance(model, ActionAffineWarpOnly):
reports/recon_dinov2/awr_wm_action_conditioning_code_audit.md:48:Yes. The rollout loop preserves index order and passes `actions[:, t]` to the transition at step `t` (`src/recon_latents/models.py:343-349`). This also holds for `ActionAffineWarpOnly.rollout()` (`src/recon_latents/models.py:236-242`).
reports/recon_dinov2/awr_wm_action_conditioning_code_audit.md:76:1. Affine warp parameters: `ActionAffineWarpOnly.action_mlp(action_t)` maps the current action to `[rotation, log_scale, tx, ty]`, bounds the values, builds an affine grid, and warps the latent grid (`src/recon_latents/models.py:193-230`).
reports/recon_dinov2/today_backbone_tokenlite_normfix/git_diff.patch:18:         self.warp = ActionAffineWarpOnly(
reports/recon_dinov2/today_backbone_tokenlite/git_diff.patch:135:+        self.warp = ActionAffineWarpOnly(
```
### `NoActionWarpResidualControl`
```
src/recon_latents/__init__.py:26:    NoActionWarpResidualControl,
src/recon_latents/__init__.py:43:    "NoActionWarpResidualControl",
tools/recon/audit_warp_sanity.py:22:    NoActionWarpResidualControl,
tools/recon/audit_warp_sanity.py:46:        ("no_action_warp_residual_control", NoActionWarpResidualControl(), None),
tools/recon/audit_warp_sanity.py:162:    if isinstance(model, NoActionWarpResidualControl):
src/recon_latents/models.py:155:class NoActionWarpResidualControl(nn.Module):
tools/recon/run_latent_warp_diagnostic.py:28:    NoActionWarpResidualControl,
tools/recon/run_latent_warp_diagnostic.py:406:        return NoActionWarpResidualControl(hidden_dim=hidden_dim)
tools/recon/run_latent_warp_diagnostic.py:463:        elif isinstance(model, NoActionWarpResidualControl):
```
### `ActionAffineWarpResidual`
```
reports/workspace_cleanup/mainline_failed_code_cleanup.md:15:  - `ActionAffineWarpResidual`
src/recon_latents/__init__.py:19:    ActionAffineWarpResidual,
src/recon_latents/__init__.py:36:    "ActionAffineWarpResidual",
tools/recon/audit_warp_parameters.py:19:from recon_latents import ActionAffineWarpOnly, ActionAffineWarpResidual, ActionNormalizer, count_parameters  # noqa: E402
tools/recon/audit_warp_parameters.py:143:        elif isinstance(model, ActionAffineWarpResidual):
src/recon_latents/models.py:185:class ActionAffineWarpResidual(nn.Module):
tools/recon/audit_warp_sanity.py:20:    ActionAffineWarpResidual,
tools/recon/audit_warp_sanity.py:44:        ("action_affine_warp_residual_dx_dyaw", ActionAffineWarpResidual(action_dim=2), "dx_dyaw"),
tools/recon/audit_warp_sanity.py:45:        ("action_affine_warp_residual_full", ActionAffineWarpResidual(action_dim=3), "full"),
tools/recon/audit_warp_sanity.py:151:    if isinstance(model, ActionAffineWarpResidual):
tools/recon/run_latent_warp_diagnostic.py:25:    ActionAffineWarpResidual,
tools/recon/run_latent_warp_diagnostic.py:410:        return ActionAffineWarpResidual(action_dim=len(action_dim_names(spec.action_preset)), hidden_dim=hidden_dim)
tools/recon/run_latent_warp_diagnostic.py:458:        elif isinstance(model, ActionAffineWarpResidual):
reports/recon_dinov2/awr_wm_dino_latent_backbone_audit.json:168:      "model": "E1_mixed_h4_h8 / ActionAffineWarpResidual",
reports/recon_dinov2/awr_wm_action_conditioning_code_audit.md:42:Partly. The rollout API receives the full action sequence as `[B, H, A]`. The model does not encode that sequence as a whole. In `ActionAffineWarpResidual.rollout()`, the loop slices one action per step with `actions[:, t]` and calls the one-step transition repeatedly (`src/recon_latents/models.py:343-349`).
reports/recon_dinov2/awr_wm_action_conditioning_code_audit.md:64:No. The current model has no learned step embedding, sinusoidal step feature, horizon-position feature, or action-time positional encoding. The same `ActionAffineWarpResidual.forward(z_t, action_t)` block is reused for every rollout step (`src/recon_latents/models.py:333-349`).
reports/recon_dinov2/awr_wm_action_conditioning_code_audit.md:77:2. FiLM residual correction: `ActionAffineWarpResidual.film_mlp(action_t)` maps the same current action to per-channel `gamma, beta`, which FiLM-modulates the residual hidden map after a 1x1 projection and group norm (`src/recon_latents/models.py:300-335`).
reports/recon_
```
### `ActionAffineWarpResidualActionCondV1A0Split`
```
reports/workspace_cleanup/mainline_failed_code_cleanup.md:16:  - `ActionAffineWarpResidualActionCondV1A0Split`
src/recon_latents/__init__.py:20:    ActionAffineWarpResidualActionCondV1A0Split,
src/recon_latents/__init__.py:37:    "ActionAffineWarpResidualActionCondV1A0Split",
tools/recon/run_awr_wm_actioncond_v1_a0_split.py:29:    ActionAffineWarpResidualActionCondV1A0Split,
tools/recon/run_awr_wm_actioncond_v1_a0_split.py:244:    model = ActionAffineWarpResidualActionCondV1A0Split(hidden_dim=hidden_dim).to(device)
tools/recon/run_awr_wm_actioncond_v1_a0_split.py:413:    model = ActionAffineWarpResidualActionCondV1A0Split(
src/recon_latents/models.py:262:class ActionAffineWarpResidualActionCondV1A0Split(nn.Module):
archive/failed_experiments/code/tools/recon/run_awr_wm_actioncond_v1_a2_delta_cos_sweep.py:26:    ActionAffineWarpResidualActionCondV1A0Split,
archive/failed_experiments/code/tools/recon/run_awr_wm_actioncond_v1_a2_delta_cos_sweep.py:248:    model = ActionAffineWarpResidualActionCondV1A0Split(hidden_dim=hidden_dim).to(device)
archive/failed_experiments/code/tools/recon/run_awr_wm_actioncond_v1_a1_path.py:25:    ActionAffineWarpResidualActionCondV1A0Split,
archive/failed_experiments/code/tools/recon/run_awr_wm_actioncond_v1_a1_path.py:180:    model = ActionAffineWarpResidualActionCondV1A0Split(hidden_dim=hidden_dim).to(device)
tools/recon/eval_dino_latent_backbone_health.py:27:    ActionAffineWarpResidualActionCondV1A0Split,
tools/recon/eval_dino_latent_backbone_health.py:169:        model = ActionAffineWarpResidualActionCondV1A0Split(
archive/failed_experiments/code/tools/recon/run_awr_wm_actioncond_v1_a1b_mixed_path.py:23:    ActionAffineWarpResidualActionCondV1A0Split,
archive/failed_experiments/code/tools/recon/run_awr_wm_actioncond_v1_a1b_mixed_path.py:208:    model = ActionAffineWarpResidualActionCondV1A0Split(
archive/failed_experiments/code/tools/recon/run_awr_wm_actioncond_v1_a1b_mixed_path.py:239:    model = ActionAffineWarpResidualActionCondV1A0Split(hidden_dim=hidden_dim).to(device)
reports/recon_dinov2/today_repo_audit.md:77:- A0/A3 classes: `ActionAffineWarpResidualActionCondV1A0Split`, `ActionAffineWarpResidualActionCondV1A3Small`, `ActionAffineWarpResidualActionCondV1A3TokenLite`
reports/recon_dinov2/today_backbone_tokenlite/repo_audit.md:77:- A0/A3 classes: `ActionAffineWarpResidualActionCondV1A0Split`, `ActionAffineWarpResidualActionCondV1A3Small`, `ActionAffineWarpResidualActionCondV1A3TokenLite`
reports/recon_dinov2/today_back
```
### `ActionCondV1SpatialResidualBlock`
```
src/recon_latents/models.py:356:class ActionCondV1SpatialResidualBlock(nn.Module):
src/recon_latents/models.py:421:                ActionCondV1SpatialResidualBlock(
src/recon_latents/models.py:601:                ActionCondV1SpatialResidualBlock(
reports/recon_dinov2/today_backbone_tokenlite/git_diff.patch:145:+                ActionCondV1SpatialResidualBlock(
```
### `ActionAffineWarpResidualActionCondV1A3Small`
```
reports/workspace_cleanup/mainline_failed_code_cleanup.md:17:  - `ActionAffineWarpResidualActionCondV1A3Small`
src/recon_latents/__init__.py:21:    ActionAffineWarpResidualActionCondV1A3Small,
src/recon_latents/__init__.py:38:    "ActionAffineWarpResidualActionCondV1A3Small",
src/recon_latents/models.py:385:class ActionAffineWarpResidualActionCondV1A3Small(nn.Module):
archive/failed_experiments/code/tools/recon/run_awr_wm_actioncond_v1_a3_ehmd_sweep.py:27:    ActionAffineWarpResidualActionCondV1A3Small,
archive/failed_experiments/code/tools/recon/run_awr_wm_actioncond_v1_a3_ehmd_sweep.py:557:    model = ActionAffineWarpResidualActionCondV1A3Small(hidden_dim=spec.hidden_dim, residual_depth=2).to(device)
archive/failed_experiments/code/tools/recon/run_awr_wm_actioncond_v1_a3_ehmd_sweep.py:793:    model = ActionAffineWarpResidualActionCondV1A3Small(
tools/recon/eval_dino_latent_backbone_health.py:28:    ActionAffineWarpResidualActionCondV1A3Small,
tools/recon/eval_dino_latent_backbone_health.py:159:        model = ActionAffineWarpResidualActionCondV1A3Small(
tools/recon/run_awr_wm_actioncond_v1_a3_small_residual.py:24:    ActionAffineWarpResidualActionCondV1A3Small,
tools/recon/run_awr_wm_actioncond_v1_a3_small_residual.py:234:    model = ActionAffineWarpResidualActionCondV1A3Small(hidden_dim=hidden_dim, residual_depth=args.residual_depth).to(device)
tools/recon/run_awr_wm_actioncond_v1_a3_small_residual.py:362:    model = ActionAffineWarpResidualActionCondV1A3Small(
archive/failed_experiments/code/tools/recon/run_awr_wm_actioncond_v1_a3_cage_sweep.py:26:    ActionAffineWarpResidualActionCondV1A3Small,
archive/failed_experiments/code/tools/recon/run_awr_wm_actioncond_v1_a3_cage_sweep.py:477:    model = ActionAffineWarpResidualActionCondV1A3Small(hidden_dim=spec.hidden_dim, residual_depth=spec.residual_depth).to(device)
archive/failed_experiments/code/tools/recon/run_awr_wm_actioncond_v1_a3_cage_sweep.py:899:    model = ActionAffineWarpResidualActionCondV1A3Small(
reports/recon_dinov2/today_repo_audit.md:77:- A0/A3 classes: `ActionAffineWarpResidualActionCondV1A0Split`, `ActionAffineWarpResidualActionCondV1A3Small`, `ActionAffineWarpResidualActionCondV1A3TokenLite`
reports/recon_dinov2/today_backbone_tokenlite/repo_audit.md:77:- A0/A3 classes: `ActionAffineWarpResidualActionCondV1A0Split`, `ActionAffineWarpResidualActionCondV1A3Small`, `ActionAffineWarpResidualActionCondV1A3TokenLite`
reports/recon_dinov2/today_backbone_tokenlite/git_diff.patch:8:     ActionAf
```
### `ActionCondV1TokenLiteBlock`
```
src/recon_latents/models.py:483:class ActionCondV1TokenLiteBlock(nn.Module):
src/recon_latents/models.py:538:                ActionCondV1TokenLiteBlock(
reports/recon_dinov2/today_backbone_tokenlite/git_diff.patch:29:+class ActionCondV1TokenLiteBlock(nn.Module):
reports/recon_dinov2/today_backbone_tokenlite/git_diff.patch:84:+                ActionCondV1TokenLiteBlock(
```
### `ActionCondV1TokenLiteAdapter`
```
src/recon_latents/models.py:517:class ActionCondV1TokenLiteAdapter(nn.Module):
src/recon_latents/models.py:612:        self.tokenlite = ActionCondV1TokenLiteAdapter(
reports/recon_dinov2/today_backbone_tokenlite/git_diff.patch:63:+class ActionCondV1TokenLiteAdapter(nn.Module):
reports/recon_dinov2/today_backbone_tokenlite/git_diff.patch:156:+        self.tokenlite = ActionCondV1TokenLiteAdapter(
```
### `ActionAffineWarpResidualActionCondV1A3TokenLite`
```
src/recon_latents/__init__.py:22:    ActionAffineWarpResidualActionCondV1A3TokenLite,
src/recon_latents/__init__.py:39:    "ActionAffineWarpResidualActionCondV1A3TokenLite",
src/recon_latents/models.py:559:class ActionAffineWarpResidualActionCondV1A3TokenLite(nn.Module):
tools/recon/run_awr_wm_actioncond_v1_a3_tokenlite.py:27:    ActionAffineWarpResidualActionCondV1A3TokenLite,
tools/recon/run_awr_wm_actioncond_v1_a3_tokenlite.py:95:    model = ActionAffineWarpResidualActionCondV1A3TokenLite(
tools/recon/eval_dino_latent_backbone_health.py:29:    ActionAffineWarpResidualActionCondV1A3TokenLite,
tools/recon/eval_dino_latent_backbone_health.py:146:        model = ActionAffineWarpResidualActionCondV1A3TokenLite(
reports/recon_dinov2/today_repo_audit.md:77:- A0/A3 classes: `ActionAffineWarpResidualActionCondV1A0Split`, `ActionAffineWarpResidualActionCondV1A3Small`, `ActionAffineWarpResidualActionCondV1A3TokenLite`
reports/recon_dinov2/today_backbone_tokenlite/repo_audit.md:77:- A0/A3 classes: `ActionAffineWarpResidualActionCondV1A0Split`, `ActionAffineWarpResidualActionCondV1A3Small`, `ActionAffineWarpResidualActionCondV1A3TokenLite`
reports/recon_dinov2/today_backbone_tokenlite_normfix/git_diff.patch:5:@@ -573,6 +573,7 @@ class ActionAffineWarpResidualActionCondV1A3TokenLite(nn.Module):
reports/recon_dinov2/today_backbone_tokenlite_normfix/git_diff.patch:13:@@ -586,6 +587,7 @@ class ActionAffineWarpResidualActionCondV1A3TokenLite(nn.Module):
reports/recon_dinov2/today_backbone_tokenlite_normfix/git_diff.patch:21:@@ -649,19 +651,35 @@ class ActionAffineWarpResidualActionCondV1A3TokenLite(nn.Module):
reports/recon_dinov2/today_backbone_tokenlite/git_diff.patch:9:+    ActionAffineWarpResidualActionCondV1A3TokenLite,
reports/recon_dinov2/today_backbone_tokenlite/git_diff.patch:17:+    "ActionAffineWarpResidualActionCondV1A3TokenLite",
reports/recon_dinov2/today_backbone_tokenlite/git_diff.patch:105:+class ActionAffineWarpResidualActionCondV1A3TokenLite(nn.Module):
```
### `count_parameters`
```
src/recon_latents/__init__.py:27:    count_parameters,
src/recon_latents/__init__.py:48:    "count_parameters",
tools/recon/run_goal_ranking_v2.py:22:from recon_latents import ActionNormalizer, action_dim_indices, count_parameters  # noqa: E402
tools/recon/run_goal_ranking_v2.py:134:        "parameter_count": count_parameters(model),
tools/recon/benchmark_warp_inference.py:21:from recon_latents import ActionNormalizer, action_dim_names, count_parameters  # noqa: E402
tools/recon/benchmark_warp_inference.py:116:        "parameter_count": count_parameters(model),
src/recon_latents/models.py:702:def count_parameters(model: nn.Module) -> int:
tools/recon/run_awr_wm_actioncond_v1_a0_split.py:31:    count_parameters,
tools/recon/run_awr_wm_actioncond_v1_a0_split.py:300:            "parameter_count": count_parameters(model),
tools/recon/run_awr_wm_actioncond_v1_a0_split.py:404:        parameter_count=count_parameters(model),
tools/recon/run_awr_wm_actioncond_v1_a0_split.py:427:        parameter_count=count_parameters(model),
tools/recon/audit_warp_parameters.py:19:from recon_latents import ActionAffineWarpOnly, ActionAffineWarpResidual, ActionNormalizer, count_parameters  # noqa: E402
tools/recon/audit_warp_parameters.py:118:        "parameter_count": count_parameters(model),
tools/recon/train_latent_baseline.py:26:    count_parameters,
tools/recon/train_latent_baseline.py:81:        "parameter_count": count_parameters(model),
tools/recon/run_goal_ranking_sanity.py:21:from recon_latents import ActionNormalizer, action_dim_indices, count_parameters  # noqa: E402
tools/recon/run_goal_ranking_sanity.py:136:        "parameter_count": count_parameters(model),
archive/failed_experiments/code/tools/recon/run_awr_wm_actioncond_v1_a3_ehmd_sweep.py:30:    count_parameters,
archive/failed_experiments/code/tools/recon/run_awr_wm_actioncond_v1_a3_ehmd_sweep.py:627:        "parameter_count": count_parameters(model),
archive/failed_experiments/code/tools/recon/run_awr_wm_actioncond_v1_a3_ehmd_sweep.py:808:        parameter_count=count_parameters(model),
tools/recon/eval_awr_wm_h8_action_diagnostics.py:20:from recon_latents import ActionNormalizer, CONTINUOUS_ACTION_NAMES, count_parameters, select_action_dims  # noqa: E402
tools/recon/eval_awr_wm_h8_action_diagnostics.py:172:        "parameter_count": count_parameters(model),
archive/failed_experiments/code/tools/recon/run_awr_wm_actioncond_v1_a2_delta_cos_sweep.py:27:    count_parameters,
archive/failed_experiments/code/tools/r
```
