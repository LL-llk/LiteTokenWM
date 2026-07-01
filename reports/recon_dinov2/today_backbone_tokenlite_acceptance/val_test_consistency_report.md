# Val/Test Consistency Audit

Calibrated TokenLite gamma=0.50 was evaluated on val and test for seeds 0/1/2 against A3_small and raw TokenLite.

| split | seed | H8 beats A3_small trajectories | path beats A3_small trajectories | trajectories with H8_norm >= 0.800 | total trajectories |
|---|---:|---:|---:|---:|---:|
| val | 0 | 8 | 8 | 4 | 8 |
| val | 1 | 8 | 8 | 5 | 8 |
| val | 2 | 8 | 8 | 7 | 8 |
| test | 0 | 8 | 8 | 3 | 8 |
| test | 1 | 8 | 8 | 3 | 8 |
| test | 2 | 8 | 8 | 6 | 8 |

Decision: MIXED. The candidate is highly consistent for accuracy: every val/test trajectory beats A3_small on H8 and path NMSE for all three seeds. The trajectory-level norm audit is weaker: several trajectories remain below 0.800 even though window-level and trajectory-mean norms are much improved. This supports `PROMOTE_CANDIDATE`, not a fully clean accepted backbone.
