# AWR-WM ActionCond-v1 H8 Consolidated Decision

Scope: H8 action-conditioned latent world model only. No planner, ranking, CEM, MPC, goal scoring, DINOv2 re-encoding, H12 acceptance gate, A2 delta loss, norm loss, endpoint reverse loss, or new checkpoint was added in this consolidation pass.

## Decision

`A0_split` is promoted as the main H8 ActionCond-v1 baseline.

The main gain came from the action-conditioning structure: cumulative SE(2) pose plus step features were added to the FiLM/residual branch while the affine warp branch kept the original 3D local action. The later path-loss reweighting variants were stable positive ablations, but neither cleared the required 0.5% path NMSE improvement over A0.

- `E1_mixed_h4_h8`: stable predecessor, superseded by ActionCond-v1.
- `A0_split`: accepted main H8 ActionCond-v1 baseline.
- `A1_path`: stable positive ablation, not promoted. Path NMSE improved only 0.204% vs A0, below the 0.5% gate, with slight H1/H2/H3 and strongest-subset regressions.
- `A1b_mixed_path`: stronger positive ablation than A1, not promoted. H8 NMSE improved and path NMSE improved 0.311% vs A0, but still below the 0.5% gate; endpoint SE2 to H8 reverse-gap correlation did not improve over A0.

Do not proceed to planner/ranking/CEM/MPC from this branch. Do not proceed to A2 unless the next research goal is specifically delta-dynamics supervision.

## Comparison

Latency values below are same-run median H8 latencies from the A1b report. A1b also passed the robust A0-vs-A1b latency cross-check: A0 `20.984 ms`, A1b `20.981 ms`, overhead `-0.017%`.

| model | H1 NMSE | H8 NMSE | path NMSE | H8 norm | turning H8 | strongest H8 | high-delta H8 | high-geom endpoint reverse gap | path reverse gap | delta cosine reverse gap | endpoint SE2 -> H8 reverse corr | median H8 ms | params | final decision |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| E1_mixed_h4_h8 | 0.308190 | 0.529877 | 0.446100 | 0.806969 | 0.602126 | 0.606533 | 0.591843 | -0.000795 | 0.029095 | 0.042387 | -0.062835 | 20.958 | 93,925 | superseded |
| A0_split | 0.307147 | 0.524185 | 0.442822 | 0.784475 | 0.597268 | 0.592318 | 0.587975 | 0.002067 | 0.031761 | 0.044721 | 0.134793 | 20.996 | 94,501 | PROMOTED |
| A1_path | 0.307487 | 0.521883 | 0.441919 | 0.787284 | 0.596020 | 0.594363 | 0.585735 | 0.002633 | 0.031928 | 0.045845 | 0.129990 | 21.963 | 94,501 | positive ablation, not promoted |
| A1b_mixed_path | 0.307884 | 0.521113 | 0.441445 | 0.787069 | 0.594770 | 0.592214 | 0.585457 | 0.002131 | 0.032135 | 0.045941 | 0.121676 | 20.911 | 94,501 | stronger ablation, not promoted |

## Interpretation

A0 is the cleanest baseline decision because it fixes the original endpoint ordered-action weakness while preserving H1, H8 accuracy, action-content gaps, high-geometry reverse gaps, geometry correlation, latency, finite checks, and warp stability.

A1 and A1b confirm that more path supervision can help H8 and later-step metrics, but the gains are too small to replace A0 under the agreed acceptance gate. A1b is preferable to A1 as an ablation because it restores the H4/H8 mixed-horizon anchors and improves H8, path NMSE, strongest subset, and action gaps without latency or stability issues. Even so, its path NMSE gain is only 0.311% vs A0, and its endpoint SE2 to H8 reverse-gap correlation is lower than A0.

## Next Steps

Option A: freeze `A0_split` and move to the next independent solution branch.

Option B: if continuing ActionCond-v1 research, run `A2_from_A0` with a very small delta cosine loss. Start from A0, not A1 or A1b. Keep the scope H8-only and keep planner/ranking/CEM/MPC paused.

Recommended: Option A unless the next research question is explicitly delta-dynamics supervision.
