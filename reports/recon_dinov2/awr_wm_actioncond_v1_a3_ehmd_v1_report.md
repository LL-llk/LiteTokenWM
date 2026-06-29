# AWR-WM ActionCond-v1 A3_EHMD_v1 Report

Scope: H8 action-conditioned latent world model only. No planner, ranking, CEM, MPC, goal scoring, DINOv2 re-encoding, H12 gate, transformer, GRU, ConvGRU, sequence attention, diffusion, or patch-token model was used.

Decision: **FAIL_HIGH_ACCURACY**
Best variant: `A3_mid_hmix` from `phase2_mean`
Recommendation: Do not promote A3_EHMD_v1; follow the decision logic for reducing endpoint/delta weights or revising endpoint loss.

## Endpoint Probe

- checkpoint: `checkpoints/recon_awr_wm_actioncond_v1/a3_ehmd_v1/endpoint_probe/best.pt`
- frozen for world-model training: `True`
- H4 translation RMSE / MAE: `0.377928` / `0.319808`
- H8 translation RMSE / MAE: `0.739905` / `0.678730`
- H4/H8 rotation MAE: `0.186820` / `0.309507`

## Phase 1

| variant | H8 NMSE | path NMSE | H8 norm | endpoint corr | H8 trans RMSE | H8 rot MAE | turn | strong | high_delta | latency ms | resid mean/p90/max | rank |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| A3_small_hmix | 0.504970 | 0.438062 | 0.797165 | 0.314968 | 1.207567 | 0.512414 | 0.567880 | 0.573148 | 0.562648 | 8.158 | 0.093/0.149/0.346 | 3 |
| A3_small_ehmd | 0.585456 | 0.502754 | 0.841046 | 0.388162 | 0.413912 | 0.308480 | 0.665031 | 0.675441 | 0.663328 | 8.162 | 0.062/0.103/0.196 | 6 |
| A3_mid_hmix | 0.493485 | 0.429518 | 0.792899 | 0.306627 | 1.154303 | 0.480239 | 0.552505 | 0.562212 | 0.545239 | 10.273 | 0.102/0.164/0.408 | 2 |
| A3_mid_ehmd | 0.570632 | 0.491747 | 0.844541 | 0.471506 | 0.385639 | 0.292502 | 0.645500 | 0.652022 | 0.643569 | 10.265 | 0.074/0.121/0.242 | 4 |
| A3_mid_ehmd_delta001 | 0.561165 | 0.485222 | 0.831348 | 0.492239 | 0.380875 | 0.277845 | 0.632178 | 0.637682 | 0.629892 | 10.290 | 0.080/0.129/0.262 | 1 |
| A3_mid_ehmd_delta005 | 0.581968 | 0.498811 | 0.854169 | 0.430642 | 0.389622 | 0.295408 | 0.661715 | 0.670898 | 0.658758 | 10.300 | 0.067/0.109/0.220 | 5 |

## Phase 2

| variant | seeds | H8 NMSE | path NMSE | endpoint corr | H8 trans RMSE | H8 rot MAE | turn | strong | high_delta | latency ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A3_mid_ehmd_delta001 | [0, 1, 42] | 0.560978 +/- 0.007712 | 0.484129 +/- 0.006662 | 0.461800 +/- 0.017920 | 0.379035 +/- 0.032883 | 0.266106 +/- 0.006028 | 0.634650 | 0.637910 | 0.632308 | 10.293 |
| A3_mid_hmix | [0, 1, 42] | 0.502965 +/- 0.001478 | 0.439477 +/- 0.000756 | 0.383249 +/- 0.017312 | 1.158166 +/- 0.053073 | 0.493011 +/- 0.012138 | 0.562303 | 0.572289 | 0.553205 | 10.308 |

## Baseline References

| model | H1 NMSE | H8 NMSE | path NMSE | H8 norm | endpoint corr | H8 trans RMSE | H8 rot MAE | turning | strongest | high_delta |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A0_split | 0.307149 | 0.524183 | 0.442822 | 0.784469 | 0.134875 | 1.186383 | 0.543402 | 0.597258 | 0.592307 | 0.587970 |
| A2_delta_cos_lam005 | 0.310123 | 0.523593 | 0.443723 | 0.784754 | 0.255616 | 1.209209 | 0.536543 | 0.601667 | 0.599325 | 0.591686 |
| A3_small_residual | 0.298505 | 0.503868 | 0.426667 | 0.814499 | 0.147822 | 1.160740 | 0.498182 | 0.569706 | 0.574621 | 0.557848 |

## Gates

| gate | passed |
|---|---:|
| h8_nmse_lt_0_4938 | `False` |
| path_nmse_lt_0_4181 | `False` |
| h8_norm_ratio_ge_a3 | `False` |
| endpoint_corr_gt_0_20 | `True` |
| h8_endpoint_translation_improves_5pct_vs_a3 | `False` |
| h8_endpoint_rotation_improves_5pct_vs_a3 | `False` |
| turning_h8_below_a3 | `True` |
| strongest_h8_below_a3 | `True` |
| high_delta_h8_below_a3 | `True` |
| residual_mean_in_range | `False` |
| residual_p90_lt_0_35 | `True` |
| residual_max_lt_0_60 | `True` |
| finite_predictions | `True` |
| warp_no_saturation | `True` |
| latency_millisecond_scale | `True` |

## Interpretation

- `A3_mid_ehmd_delta001` vs A3_small_residual: H8 NMSE `+11.333%`, path NMSE `+13.466%`, H8 endpoint translation `-67.346%`, H8 endpoint rotation `-46.584%`.
- `A3_mid_hmix` vs A3_small_residual: H8 NMSE `-0.179%`, path NMSE `+3.001%`, H8 endpoint translation `-0.222%`, H8 endpoint rotation `-1.038%`.
- EHMD variants improved endpoint metrics and endpoint SE2 correlation, but they regressed H8/path accuracy and hard-subset NMSE.
- `A3_mid_hmix` was the best Phase2 mean by H8/path accuracy, but it did not meet the stricter H8/path targets and did not improve endpoint error.
- Current result matches the decision rule: do not promote; reduce endpoint/delta weights or revise the frozen endpoint-loss path before another EHMD attempt.

## Notes

- A0 3D local-action affine warp branch was preserved.
- A3 residual branch consumed normalized full 9D ActionCond-v1 features.
- Endpoint probe was trained on ground-truth latent pairs, frozen, and not jointly trained with world models.
- Latency is reported but not a primary rejection criterion unless it leaves millisecond-scale inference.
