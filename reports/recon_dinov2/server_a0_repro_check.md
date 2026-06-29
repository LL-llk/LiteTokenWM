# Server A0 Reproduction Check

Scope: A0_split evaluation only. No training, DINOv2 re-encoding, planner, ranking, CEM, MPC, goal scoring, H12 gate, or checkpoint changes were performed.

Decision: **PASS_REPRO**

## Server

- Device: `cuda`
- GPU: `NVIDIA GeForce RTX 5090`
- GPU memory: `31.356689453125` GB
- Torch: `2.8.0+cu128`
- CUDA: `12.8`

## Metric Comparison

| metric | local | server | abs diff | tolerance | passed |
|---|---:|---:|---:|---:|---:|
| h1_nmse | 0.307147 | 0.307147 | 0.000000 | 0.000500 | `True` |
| h8_nmse | 0.524185 | 0.524187 | 0.000002 | 0.000500 | `True` |
| path_nmse | 0.442822 | 0.442823 | 0.000001 | 0.000500 | `True` |
| h8_norm_ratio | 0.784475 | 0.784470 | 0.000004 | 0.000500 | `True` |
| path_delta_cosine | 0.873289 | 0.873289 | 0.000000 | 0.000500 | `True` |
| high_geometry_endpoint_reverse_gap_min | 0.002067 | 0.002066 | 0.000000 | 0.000500 | `True` |
| path_reverse_gap | 0.031761 | 0.031761 | 0.000000 | 0.000500 | `True` |
| delta_cosine_reverse_gap | 0.044721 | 0.044721 | 0.000000 | 0.000500 | `True` |
| endpoint_se2_to_h8_reverse_corr | 0.134793 | 0.134779 | 0.000015 | 0.001000 | `True` |
| zero_action_h8_gap | 0.169974 | 0.169972 | 0.000002 | 0.000500 | `True` |
| shuffle_action_h8_gap | 0.046434 | 0.046434 | 0.000000 | 0.000500 | `True` |
