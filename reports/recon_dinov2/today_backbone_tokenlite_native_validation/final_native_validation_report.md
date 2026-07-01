# Native Radial lam001 Validation Report

## Decision

`KEEP_TOKENLITE_CAL_G050`

## Aggregate Comparison

| model | split | H1 | H4 | H6 | H8 | path | H8_norm | radial_alpha_H8 | H8_cosine | turning | strongest | high_delta | zero_gap | shuffle_gap | latency |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A3_small_residual | val | 0.288640 | 0.419191 | 0.462211 | 0.495894 | 0.417127 | 0.812645 | 0.584769 | 0.283131 | 0.552942 | 0.602834 | 0.555862 | 0.169715 | 0.057884 | 0.104518 |
| A3_small_residual | test | 0.298505 | 0.428595 | 0.470430 | 0.503871 | 0.426668 | 0.814505 | 0.583334 | 0.287728 | 0.569711 | 0.574629 | 0.557848 | 0.162571 | 0.066453 | 0.108220 |
| TokenLite_raw | val | 0.274688 | 0.388845 | 0.423309 | 0.450489 | 0.385598 | 0.787971 | 0.587076 | 0.257817 | 0.492029 | 0.526560 | 0.491564 | 0.246014 | 0.085663 | 0.177202 |
| TokenLite_raw | test | 0.283908 | 0.400330 | 0.434217 | 0.461366 | 0.396749 | 0.782946 | 0.578793 | 0.264970 | 0.511821 | 0.520326 | 0.498027 | 0.230561 | 0.089586 | 0.182287 |
| TokenLite_cal_g050 | val | 0.276173 | 0.391748 | 0.427063 | 0.455350 | 0.388713 | 0.812181 | 0.604350 | 0.258858 | 0.499043 | 0.537101 | 0.498753 | 0.253512 | 0.085250 | 0.187470 |
| TokenLite_cal_g050 | test | 0.285505 | 0.402697 | 0.437067 | 0.465096 | 0.399309 | 0.807812 | 0.597080 | 0.265231 | 0.517056 | 0.525695 | 0.503545 | 0.238639 | 0.090513 | 0.186439 |
| native_radial_lam001 | val | 0.274260 | 0.388792 | 0.423817 | 0.451025 | 0.385731 | 0.810036 | 0.603657 | 0.256458 | 0.491328 | 0.522426 | 0.492556 | 0.266368 | 0.091258 | 0.181252 |
| native_radial_lam001 | test | 0.283624 | 0.400906 | 0.435332 | 0.462298 | 0.397318 | 0.804809 | 0.595005 | 0.263794 | 0.512960 | 0.518442 | 0.498337 | 0.250701 | 0.095493 | 0.177121 |

## Gate Checks

- Window metric gate: FAIL
- Radial alpha gate vs TokenLite_cal_g050 mean (0.600715): PASS; native mean 0.599331
- Hard subset gate vs A3_small: PASS
- Trajectory norm robustness gate vs TokenLite_cal_g050: MIXED/FAIL; native count >=0.800 = 30, cal_g050 count >=0.800 = 28; native mean norm 0.803432, cal mean norm 0.804465
- NaN/Inf gate: PASS (finite_ratio = 1.0 for evaluated rows)
- Endpoint/planner/ranking loss: PASS (not used)

## Checkpoint Selection Note

`best_by_val_h8.pt` is the primary candidate checkpoint. `best_by_val_gate.pt` exists for auditability, but seed0 gate selection over-prioritized norm and missed H8/path gates, so it is not the promoted candidate.

## Trajectory Norm Summary

| split | model | seed | mean norm | min norm | count >= 0.800 | total |
|---|---|---:|---:|---:|---:|---:|
| test | TokenLite_cal_g050 | 0 | 0.797078 | 0.773506 | 3 | 8 |
| test | TokenLite_cal_g050 | 1 | 0.796103 | 0.780480 | 3 | 8 |
| test | TokenLite_cal_g050 | 2 | 0.809200 | 0.782097 | 6 | 8 |
| test | native_radial_lam001 | 0 | 0.808313 | 0.788124 | 7 | 8 |
| test | native_radial_lam001 | 1 | 0.794181 | 0.777127 | 2 | 8 |
| test | native_radial_lam001 | 2 | 0.796902 | 0.762347 | 3 | 8 |
| val | TokenLite_cal_g050 | 0 | 0.803309 | 0.783980 | 4 | 8 |
| val | TokenLite_cal_g050 | 1 | 0.804981 | 0.791907 | 5 | 8 |
| val | TokenLite_cal_g050 | 2 | 0.816121 | 0.796456 | 7 | 8 |
| val | native_radial_lam001 | 0 | 0.820392 | 0.805823 | 8 | 8 |
| val | native_radial_lam001 | 1 | 0.797761 | 0.775181 | 4 | 8 |
| val | native_radial_lam001 | 2 | 0.803045 | 0.779912 | 6 | 8 |

## Why

Native radial lam001 passes the requested H8/path/H4/H6 accuracy gates under the primary `best_by_val_h8.pt` selection, but it does not fully pass the window-level norm gate because seed1/test has H8_norm = 0.798006, just below the required 0.800 minimum. Mean test H8/path are very close to TokenLite_cal_g050, with native slightly worse on H8 and slightly better on path. Native H8 norm is essentially tied with cal_g050 at the mean window level, but its minimum seed/split norm is weaker; radial_alpha_H8 is not materially worse. Zero and shuffled action gaps remain positive for every native seed/split, so action conditioning remains active. Hard subsets are consistently better than A3_small on turning, strongest, and high_delta. Trajectory-level norm robustness is not clearly better than TokenLite_cal_g050: the >=0.800 trajectory count improves slightly (30 vs 28), but mean trajectory norm is slightly lower than cal_g050 and some native seed/split trajectory means remain below 0.800. Therefore native_radial_lam001 is cleaner than raw TokenLite and viable as a positive ablation, but it does not replace TokenLite_cal_g050 as the main promote candidate or become an accepted baseline. No planner/ranker/CEM/MPC, endpoint loss, DINO re-encoding, or target-dependent rescale was used.
