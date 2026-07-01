# Final Acceptance Report

## Decision

`PROMOTE_CANDIDATE`, not `ACCEPTED_BASELINE`.

## Why

A3_tokenlite + BaseNormBlend gamma=0.50 fixes the main raw TokenLite failure mode at the window level: H8 norm ratio is above 0.800 on val/test across seeds while preserving a strong H8/path NMSE advantage over A3_small. It is inference-safe because it blends against the model base branch norm only and does not use targets, futures, planners, ranking, CEM, MPC, or test-specific scaling. The candidate is also consistent at trajectory accuracy level: it beats A3_small on H8 and path NMSE for every val/test trajectory in all seeds. However, the trajectory-level norm audit still finds multiple trajectories below 0.800, and the radial alpha remains around 0.60, so the amplitude issue is calibrated rather than natively solved. Gamma sweep shows gamma=0.50 is the smallest robust setting among tested values that clears the norm gate across val/test seeds; gamma=0.75 is safer for norm but hurts accuracy more. Native radial seed0 variants are positive diagnostics but were not promoted because they were not yet multi-seed and did not clearly dominate calibrated gamma=0.50 on test accuracy.

## Key Means

| model | split | H8 | path | H8_norm | radial_alpha_H8 | zero_gap | shuffle_gap |
|---|---|---:|---:|---:|---:|---:|---:|
| A3_small | val | 0.495894 | 0.417127 | 0.812645 | 0.584769 | 0.169715 | 0.057884 |
| A3_small | test | 0.503871 | 0.426668 | 0.814505 | 0.583334 | 0.162571 | 0.066453 |
| TokenLite_raw | val | 0.450489 | 0.385598 | 0.787971 | 0.587076 | 0.246014 | 0.085663 |
| TokenLite_raw | test | 0.461366 | 0.396749 | 0.782946 | 0.578793 | 0.230561 | 0.089586 |
| TokenLite_cal_g050 | val | 0.455350 | 0.388713 | 0.812181 | 0.604350 | 0.253512 | 0.085250 |
| TokenLite_cal_g050 | test | 0.465096 | 0.399309 | 0.807812 | 0.597080 | 0.238639 | 0.090513 |

## Gate Summary

- H8/path accuracy vs A3_small: PASS.
- Window-level H8 norm ratio >= 0.800 for gamma=0.50 val/test seeds: PASS.
- Trajectory-level H8/path accuracy consistency: PASS.
- Trajectory-level norm robustness: MIXED.
- Native radial training root-cause fix: POSITIVE_SEED0, not promoted.
- Planner/ranking/CEM/MPC untouched: PASS.

## Recommendation

Keep `A3_tokenlite_calibrated_basenorm_g050` as the official promote candidate for the next backbone comparison. Do not declare it the final accepted backbone until either trajectory-level norm robustness improves or the downstream planner/ranker objective shows that remaining trajectory-level norm dips are harmless.
