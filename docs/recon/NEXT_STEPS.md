# Next Steps

This milestone only prepares offline DINOv2 patch latents and diagnostics.

Recommended next steps:

1. Encode the full dataset after installing Torch and confirming DINOv2 weights
   are available.
2. Inspect `reports/recon_dinov2/check_summary.json`, especially continuous
   action ranges and latent distance statistics.
3. Decide whether pose-derived pseudo-actions are sufficient or whether a
   different action source is needed for deployment.
4. Train a small latent dynamics baseline using `actions_continuous` first.
5. Treat atomic labels as auxiliary conditioning or an ablation, not as the
   primary MPC action.
6. Add trajectory-level evaluation splits if a canonical RECON split becomes
   available.

Open questions:

- Are the positions/yaw global map poses, odometry poses, or postprocessed
  annotations?
- Were frames sampled at a fixed rate?
- Are there missing raw velocity commands outside this repo snapshot?
- What goal definition should the planner use: future frame, pose, map waypoint,
  or another representation?

Not in scope yet:

- CNN+FiLM, ConvGRU, or ConvMixer world model training.
- CEM/MPC planner implementation.
- Image reconstruction or video generation.
- Deployment-time perception/control integration.
