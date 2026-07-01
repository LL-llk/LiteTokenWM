# Reproducibility and Root-Cause Audit

Local base commit before this report: `01a6cca90245713f9eccab748fff31317665dd0b`.

Remote execution: RTX 5090 host `/root/DWM`, synchronized from local source/configs with rsync. Remote directory is not treated as authoritative git history.

Self-checks performed:
- `py_compile` passed for the edited evaluator and TokenLite runner.
- Same frozen RECON DINOv2 latent dataset path was used: `data/processed/recon_dinov2_vits14_224`.
- No DINOv2 re-encoding, planner/ranking/CEM/MPC, endpoint loss, target-dependent test rescale, or split changes were used.

Root cause summary:
- Raw TokenLite improves latent accuracy but under-projects output amplitude/radial energy: H8 norm ratio is below 0.800 on val/test for multiple seeds.
- BaseNormBlend gamma=0.50 restores window-level H8 norm above 0.800 with small accuracy cost and no target/future leakage.
- Radial alpha remains around 0.60, so gamma=0.50 is a calibrated inference-safe correction rather than a native architectural fix.

SHA256 snapshots:
```
ca4a738201e369811426b76e92f20154b740c7301d3b52c3408ad1f1c4b435b2  src/recon_latents/models.py
373c50a95161d398f520ed1d9d2012778f4034e0b0ff9dbbe51eec28619dfed9  tools/recon/eval_dino_latent_backbone_health.py
943302a7d7d61beb11d6692cda2f6a323f0a2bcc31af987890aae3f53f760af4  tools/recon/run_awr_wm_actioncond_v1_a3_tokenlite.py
```

Dirty status at report generation:
```
M tools/recon/eval_dino_latent_backbone_health.py
 M tools/recon/run_awr_wm_actioncond_v1_a3_tokenlite.py
?? configs/recon_dinov2/a3_tokenlite_calibrated_basenorm_g050.yaml
?? configs/recon_dinov2/a3_tokenlite_native_radial_lam001_norm003.yaml
?? configs/recon_dinov2/a3_tokenlite_native_radial_lam003_norm003.yaml
?? configs/recon_dinov2/a3_tokenlite_smallblend_g025_radial_lam001_norm003.yaml
```
