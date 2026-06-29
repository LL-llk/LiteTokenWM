# AWR-WM ActionCond-v1 A3 Small Residual Report

Scope: H8 action-conditioned latent world model only. No planner, ranking, CEM, MPC, goal scoring, DINOv2 re-encoding, H12 acceptance gate, A1/A1b tuning, A2 lambda tuning, delta loss, norm loss, endpoint reverse loss, raw delta NMSE loss, transformer, GRU, ConvGRU, sequence attention, diffusion, or patch-token model was used.

Decision: **CONDITIONAL_PASS**
Reason: A3_small clears the primary accuracy, stability, action, and geometry gates, but exceeds the <=25% H8 latency target.
Recommendation: Consider A3_mid or A3_small plus the best A2 delta loss.

## Context

`A0_split` is the accepted lightweight H8 ActionCond-v1 baseline because it fixed the main action-conditioning weakness with 9D ActionCond features while preserving the original 3D local action for the affine warp branch. `A2_delta_cos_lam005` improved delta/geometry sensitivity but did not pass the primary accuracy gate, suggesting a transition-capacity bottleneck rather than only a loss-design issue.

## A3 Architecture

- Warp branch: unchanged A0 3D local-action affine warp.
- Residual branch: 1x1 projection, two depthwise-separable FiLM residual blocks, 1x1 output projection.
- FiLM/residual branch input: normalized full 9D ActionCond-v1 feature.
- Training loss: A0 objective only.
- Parameter count: `135207`.

## True-Action Comparison

| model | metric | H1 | H2 | H3 | H4 | H5 | H6 | H7 | H8 | path |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E1_mixed_h4_h8 | NMSE | 0.308190 | 0.383036 | 0.420610 | 0.448229 | 0.472843 | 0.493283 | 0.512731 | 0.529877 | 0.446100 |
| E1_mixed_h4_h8 | cosine | 0.167383 | 0.212186 | 0.235974 | 0.253552 | 0.269158 | 0.282078 | 0.294250 | 0.304854 | 0.252430 |
| E1_mixed_h4_h8 | norm ratio | 0.896602 | 0.854637 | 0.833945 | 0.822028 | 0.814742 | 0.810405 | 0.807991 | 0.806978 | 0.830916 |
| E1_mixed_h4_h8 | delta cosine | 0.536842 | 0.830861 | 0.899643 | 0.929107 | 0.942781 | 0.952477 | 0.961874 | 0.966376 | 0.877495 |
| A0_split | NMSE | 0.307147 | 0.382304 | 0.418391 | 0.444793 | 0.468843 | 0.489002 | 0.507915 | 0.524187 | 0.442823 |
| A0_split | cosine | 0.167386 | 0.212138 | 0.235109 | 0.252193 | 0.267788 | 0.280910 | 0.293225 | 0.303998 | 0.251593 |
| A0_split | norm ratio | 0.889401 | 0.849386 | 0.828350 | 0.814090 | 0.803683 | 0.795926 | 0.789935 | 0.784470 | 0.819405 |
| A0_split | delta cosine | 0.535653 | 0.828076 | 0.896242 | 0.923741 | 0.937126 | 0.946966 | 0.956109 | 0.962398 | 0.873289 |
| A2_delta_cos_lam005 | NMSE | 0.310118 | 0.384585 | 0.420009 | 0.445938 | 0.469099 | 0.488925 | 0.507478 | 0.523580 | 0.443717 |
| A2_delta_cos_lam005 | cosine | 0.168844 | 0.213150 | 0.235673 | 0.252532 | 0.267738 | 0.280824 | 0.293108 | 0.303935 | 0.251976 |
| A2_delta_cos_lam005 | norm ratio | 0.891183 | 0.853408 | 0.833690 | 0.819284 | 0.807793 | 0.798766 | 0.791506 | 0.784764 | 0.822549 |
| A2_delta_cos_lam005 | delta cosine | 0.538463 | 0.829325 | 0.893489 | 0.918910 | 0.932535 | 0.942624 | 0.951978 | 0.959791 | 0.870889 |
| A1b_mixed_path | NMSE | 0.307884 | 0.382244 | 0.417772 | 0.443559 | 0.467051 | 0.486731 | 0.505200 | 0.521111 | 0.441444 |
| A1b_mixed_path | cosine | 0.167680 | 0.211908 | 0.234504 | 0.251199 | 0.266441 | 0.279243 | 0.291240 | 0.301743 | 0.250495 |
| A1b_mixed_path | norm ratio | 0.890837 | 0.852051 | 0.831507 | 0.817264 | 0.806637 | 0.798750 | 0.792787 | 0.787053 | 0.822111 |
| A1b_mixed_path | delta cosine | 0.536967 | 0.827966 | 0.895428 | 0.922693 | 0.936271 | 0.946053 | 0.955392 | 0.961767 | 0.872817 |
| A3_small_residual | NMSE | 0.298505 | 0.368641 | 0.403165 | 0.428595 | 0.451451 | 0.470430 | 0.488690 | 0.503871 | 0.426668 |
| A3_small_residual | cosine | 0.161300 | 0.202710 | 0.224078 | 0.239944 | 0.254206 | 0.266014 | 0.277576 | 0.287728 | 0.239195 |
| A3_small_residual | norm ratio | 0.901975 | 0.867074 | 0.850200 | 0.839472 | 0.831974 | 0.827396 | 0.822331 | 0.814505 | 0.844366 |
| A3_small_residual | delta cosine | 0.518434 | 0.813407 | 0.877060 | 0.902634 | 0.915060 | 0.925324 | 0.934048 | 0.941196 | 0.853395 |

## H8 Subsets

| model | subset | count | H8 NMSE |
|---|---|---:|---:|
| A0_split | all | 552 | 0.524187 |
| A0_split | turning | 138 | 0.597270 |
| A0_split | strongest | 57 | 0.592322 |
| A0_split | high_delta | 276 | 0.587978 |
| A0_split | top_20_reverse_endpoint_se2_gap | 111 | 0.515038 |
| A0_split | top_20_reverse_path_se2_gap | 111 | 0.507632 |
| A0_split | top_20_reverse_endpoint_translation_gap | 111 | 0.515038 |
| A0_split | top_20_reverse_path_translation_gap | 111 | 0.511342 |
| A2_delta_cos_lam005 | all | 552 | 0.523580 |
| A2_delta_cos_lam005 | turning | 138 | 0.601665 |
| A2_delta_cos_lam005 | strongest | 57 | 0.599327 |
| A2_delta_cos_lam005 | high_delta | 276 | 0.591675 |
| A2_delta_cos_lam005 | top_20_reverse_endpoint_se2_gap | 111 | 0.512303 |
| A2_delta_cos_lam005 | top_20_reverse_path_se2_gap | 111 | 0.505096 |
| A2_delta_cos_lam005 | top_20_reverse_endpoint_translation_gap | 111 | 0.512303 |
| A2_delta_cos_lam005 | top_20_reverse_path_translation_gap | 111 | 0.508143 |
| A3_small_residual | all | 552 | 0.503871 |
| A3_small_residual | turning | 138 | 0.569711 |
| A3_small_residual | strongest | 57 | 0.574629 |
| A3_small_residual | high_delta | 276 | 0.557848 |
| A3_small_residual | top_20_reverse_endpoint_se2_gap | 111 | 0.499991 |
| A3_small_residual | top_20_reverse_path_se2_gap | 111 | 0.492254 |
| A3_small_residual | top_20_reverse_endpoint_translation_gap | 111 | 0.499991 |
| A3_small_residual | top_20_reverse_path_translation_gap | 111 | 0.495470 |

## Action And Geometry Diagnostics

| model | high-geom endpoint reverse gap | path reverse gap | delta reverse gap | endpoint SE2 -> H8 corr | zero gap | shuffle gap | repeat gap | noise0.5 gap | noise1.0 gap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A0_split | +0.002066 | +0.031761 | +0.044721 | 0.134779 | +0.169972 | +0.046434 | +0.067382 | +0.005613 | +0.031297 |
| A2_delta_cos_lam005 | +0.006113 | +0.035353 | +0.049458 | 0.256240 | +0.145226 | +0.052425 | +0.074915 | +0.004818 | +0.025767 |
| A3_small_residual | +0.002723 | +0.041255 | +0.062439 | 0.147422 | +0.162571 | +0.067418 | +0.081063 | +0.007550 | +0.036025 |

## Engineering

| model | params | median H8 ms | robust overhead vs A0 | finite | warp saturation |
|---|---:|---:|---:|---:|---:|
| A0_split | 94501 | 4.140568 | +0.000% | `True` | 0.000000 |
| A2_delta_cos_lam005 | 94501 | 4.154644 | +0.000% | `True` | 0.000000 |
| A3_small_residual | 135207 | 6.484532 | +57.831% | `True` | 0.000000 |

## Residual Scale Stats

- finite: `True`
- alpha: `0.366832`
- block scales: `[0.44795793294906616, 0.4569369852542877]`
- scaled correction / warp norm mean: `0.134110`
- scaled correction / warp norm p90: `0.227407`
- scaled correction / warp norm max: `0.358985`

## Gates

| gate | passed |
|---|---:|
| accuracy_gate_h8_ge_2pct_or_path_ge_1pct | `True` |
| h8_true_nmse_not_worse_0_3pct_vs_a0 | `True` |
| path_nmse_not_worse_vs_a0 | `True` |
| h1_nmse_regression_le_1pct_vs_a0 | `True` |
| h8_norm_ratio_drop_le_1pct_vs_a0 | `True` |
| hard_subsets_not_worse_0_3pct_vs_a0 | `True` |
| endpoint_corr_positive | `True` |
| endpoint_corr_ge_a0 | `True` |
| high_geometry_endpoint_reverse_gap_positive | `True` |
| content_gaps_positive | `True` |
| latency_overhead_le_25pct_vs_a0 | `False` |
| finite_predictions | `True` |
| warp_params_no_saturation | `True` |
| residual_stats_finite | `True` |
