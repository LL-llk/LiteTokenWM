# AWR-WM ActionCond-v1 A0-split Report

Scope: H8 action-conditioned latent world model only. No DINOv2 re-encoding, H12 acceptance gate, planner, ranking, CEM, MPC, goal scoring, A1/A2, or new loss was used.

Decision: **CONDITIONAL_PASS**
Train device: `cpu`; eval device: `mps`
A0 checkpoint: `checkpoints/recon_awr_wm_actioncond_v1/a0_split/best.pt`

## ActionCond-v1 Features

- Feature names: `['dx_local', 'dy_local', 'dyaw', 'x_cum', 'y_cum', 'yaw_cum', 'step01', 'sin_step', 'cos_step']`
- Warp branch input: normalized first three local action features only.
- FiLM/residual branch input: full normalized 9D feature vector.
- Cumulative SE(2) pose is computed from raw actions before feature normalization.

## Normalizer Check

| check | value |
|---|---:|
| rows used to fit 9D normalizer | 28208 |
| max first3 mean abs diff vs train full-action stats | 0.00232740 |
| max first3 std abs diff vs train full-action stats | 0.00197499 |

## True-Action Stepwise Metrics

| model | metric | H1 | H2 | H3 | H4 | H5 | H6 | H7 | H8 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| E1_mixed_h4_h8 | NMSE | 0.308190 | 0.383036 | 0.420611 | 0.448229 | 0.472844 | 0.493284 | 0.512732 | 0.529877 |
| E1_mixed_h4_h8 | cosine | 0.167384 | 0.212187 | 0.235975 | 0.253553 | 0.269159 | 0.282079 | 0.294252 | 0.304856 |
| E1_mixed_h4_h8 | norm ratio | 0.896600 | 0.854635 | 0.833942 | 0.822023 | 0.814737 | 0.810398 | 0.807983 | 0.806969 |
| A0_split | NMSE | 0.307147 | 0.382304 | 0.418391 | 0.444793 | 0.468843 | 0.489001 | 0.507914 | 0.524185 |
| A0_split | cosine | 0.167386 | 0.212138 | 0.235109 | 0.252193 | 0.267788 | 0.280909 | 0.293224 | 0.303996 |
| A0_split | norm ratio | 0.889401 | 0.849386 | 0.828352 | 0.814092 | 0.803686 | 0.795930 | 0.789939 | 0.784475 |

## H8 Final NMSE Subsets

| model | subset | count | H8 final NMSE |
|---|---|---:|---:|
| E1_mixed_h4_h8 | all | 552 | 0.529877 |
| E1_mixed_h4_h8 | turning | 138 | 0.602126 |
| E1_mixed_h4_h8 | strongest | 57 | 0.606533 |
| E1_mixed_h4_h8 | high_delta | 276 | 0.591843 |
| E1_mixed_h4_h8 | top_20_reverse_endpoint_se2_gap | 111 | 0.524330 |
| E1_mixed_h4_h8 | top_20_reverse_path_se2_gap | 111 | 0.516866 |
| E1_mixed_h4_h8 | top_20_reverse_endpoint_translation_gap | 111 | 0.524330 |
| E1_mixed_h4_h8 | top_20_reverse_path_translation_gap | 111 | 0.520052 |
| A0_split | all | 552 | 0.524185 |
| A0_split | turning | 138 | 0.597268 |
| A0_split | strongest | 57 | 0.592318 |
| A0_split | high_delta | 276 | 0.587975 |
| A0_split | top_20_reverse_endpoint_se2_gap | 111 | 0.515037 |
| A0_split | top_20_reverse_path_se2_gap | 111 | 0.507631 |
| A0_split | top_20_reverse_endpoint_translation_gap | 111 | 0.515037 |
| A0_split | top_20_reverse_path_translation_gap | 111 | 0.511341 |

## Action Gaps

| model | mode | subset | H8 endpoint gap | path gap | delta cosine path gap |
|---|---|---|---:|---:|---:|
| E1_mixed_h4_h8 | zero_actions | all | +0.159603 | +0.147442 | +0.067911 |
| E1_mixed_h4_h8 | zero_actions | top_20_reverse_endpoint_se2_gap | +0.131900 | +0.154630 | +0.075149 |
| E1_mixed_h4_h8 | zero_actions | top_20_reverse_path_se2_gap | +0.127872 | +0.154304 | +0.075769 |
| E1_mixed_h4_h8 | shuffled_actions_within_batch | all | +0.042336 | +0.049080 | +0.043759 |
| E1_mixed_h4_h8 | shuffled_actions_within_batch | top_20_reverse_endpoint_se2_gap | +0.035139 | +0.050083 | +0.046848 |
| E1_mixed_h4_h8 | shuffled_actions_within_batch | top_20_reverse_path_se2_gap | +0.036870 | +0.052426 | +0.048709 |
| E1_mixed_h4_h8 | reversed_action_sequence | all | -0.000088 | +0.029095 | +0.042387 |
| E1_mixed_h4_h8 | reversed_action_sequence | top_20_reverse_endpoint_se2_gap | -0.000795 | +0.063085 | +0.065319 |
| E1_mixed_h4_h8 | reversed_action_sequence | top_20_reverse_path_se2_gap | -0.000471 | +0.065637 | +0.067606 |
| E1_mixed_h4_h8 | repeat_first_action | all | +0.058961 | +0.034120 | +0.020822 |
| E1_mixed_h4_h8 | repeat_first_action | top_20_reverse_endpoint_se2_gap | +0.089373 | +0.042667 | +0.025124 |
| E1_mixed_h4_h8 | repeat_first_action | top_20_reverse_path_se2_gap | +0.089871 | +0.042680 | +0.026272 |
| E1_mixed_h4_h8 | gaussian_noisy_actions_0_5x | all | +0.006082 | +0.005821 | +0.008163 |
| E1_mixed_h4_h8 | gaussian_noisy_actions_0_5x | top_20_reverse_endpoint_se2_gap | +0.007818 | +0.005643 | +0.005783 |
| E1_mixed_h4_h8 | gaussian_noisy_actions_0_5x | top_20_reverse_path_se2_gap | +0.008416 | +0.006027 | +0.006025 |
| E1_mixed_h4_h8 | gaussian_noisy_actions_1_0x | all | +0.034093 | +0.032560 | +0.028337 |
| E1_mixed_h4_h8 | gaussian_noisy_actions_1_0x | top_20_reverse_endpoint_se2_gap | +0.033452 | +0.032131 | +0.028445 |
| E1_mixed_h4_h8 | gaussian_noisy_actions_1_0x | top_20_reverse_path_se2_gap | +0.034092 | +0.033218 | +0.029698 |
| A0_split | zero_actions | all | +0.169974 | +0.161274 | +0.062735 |
| A0_split | zero_actions | top_20_reverse_endpoint_se2_gap | +0.141657 | +0.170159 | +0.069670 |
| A0_split | zero_actions | top_20_reverse_path_se2_gap | +0.138608 | +0.170235 | +0.070651 |
| A0_split | shuffled_actions_within_batch | all | +0.046434 | +0.052169 | +0.047174 |
| A0_split | shuffled_actions_within_batch | top_20_reverse_endpoint_se2_gap | +0.043841 | +0.055295 | +0.051176 |
| A0_split | shuffled_actions_within_batch | top_20_reverse_path_se2_gap | +0.045778 | +0.057649 | +0.053311 |
| A0_split | reversed_action_sequence | all | +0.000816 | +0.031761 | +0.044721 |
| A0_split | reversed_action_sequence | top_20_reverse_endpoint_se2_gap | +0.002253 | +0.069091 | +0.070911 |
| A0_split | reversed_action_sequence | top_20_reverse_path_se2_gap | +0.002459 | +0.071675 | +0.073193 |
| A0_split | repeat_first_action | all | +0.067379 | +0.037937 | +0.023031 |
| A0_split | repeat_first_action | top_20_reverse_endpoint_se2_gap | +0.106495 | +0.049399 | +0.028156 |
| A0_split | repeat_first_action | top_20_reverse_path_se2_gap | +0.107214 | +0.049461 | +0.029268 |
| A0_split | gaussian_noisy_actions_0_5x | all | +0.005614 | +0.005416 | +0.008266 |
| A0_split | gaussian_noisy_actions_0_5x | top_20_reverse_endpoint_se2_gap | +0.007780 | +0.005129 | +0.006012 |
| A0_split | gaussian_noisy_actions_0_5x | top_20_reverse_path_se2_gap | +0.008519 | +0.005558 | +0.006456 |
| A0_split | gaussian_noisy_actions_1_0x | all | +0.031301 | +0.030720 | +0.029455 |
| A0_split | gaussian_noisy_actions_1_0x | top_20_reverse_endpoint_se2_gap | +0.033215 | +0.029613 | +0.029917 |
| A0_split | gaussian_noisy_actions_1_0x | top_20_reverse_path_se2_gap | +0.033424 | +0.030536 | +0.031113 |

## Geometry Correlations

| model | geometry gap | corr H8 reverse gap | corr path reverse gap |
|---|---|---:|---:|
| E1_mixed_h4_h8 | endpoint_se2_gap | -0.062835 | 0.719726 |
| E1_mixed_h4_h8 | path_se2_gap | -0.053251 | 0.758041 |
| E1_mixed_h4_h8 | endpoint_translation_gap | -0.062835 | 0.719726 |
| E1_mixed_h4_h8 | path_translation_gap | -0.050466 | 0.721160 |
| A0_split | endpoint_se2_gap | 0.134793 | 0.721787 |
| A0_split | path_se2_gap | 0.140959 | 0.759219 |
| A0_split | endpoint_translation_gap | 0.134793 | 0.721787 |
| A0_split | path_translation_gap | 0.128419 | 0.723340 |

## Latency And Params

| model | params | median H8 ms | mean H8 ms | memory RSS MB |
|---|---:|---:|---:|---:|
| E1_mixed_h4_h8 | 93925 | 21.076938 | 22.217263 | 2833.2 |
| A0_split | 94501 | 22.131354 | 22.129497 | 2833.2 |

## Warp Parameter Stability

| model | param | mean | std | max abs | saturation frac |
|---|---|---:|---:|---:|---:|
| E1_mixed_h4_h8 | rotation | 0.000270 | 0.001990 | 0.008530 | 0.000000 |
| E1_mixed_h4_h8 | log_scale | -0.002439 | 0.007317 | 0.022386 | 0.000000 |
| E1_mixed_h4_h8 | tx | 0.004567 | 0.049637 | 0.097710 | 0.000000 |
| E1_mixed_h4_h8 | ty | 0.016507 | 0.010353 | 0.059597 | 0.000000 |
| A0_split | rotation | 0.000053 | 0.002443 | 0.017485 | 0.000000 |
| A0_split | log_scale | -0.002573 | 0.007342 | 0.018808 | 0.000000 |
| A0_split | tx | 0.003309 | 0.050958 | 0.094474 | 0.000000 |
| A0_split | ty | 0.016080 | 0.007236 | 0.040340 | 0.000000 |

## Gates

| gate | passed |
|---|---:|
| h8_true_nmse_not_worse_0_5pct | `True` |
| h1_regression_le_1pct | `True` |
| high_geometry_h8_endpoint_reverse_gap_positive | `True` |
| high_geometry_h8_endpoint_reverse_gap_ge_0_002 | `True` |
| path_reverse_gap_not_lower_than_e1_by_10pct | `True` |
| delta_cosine_reverse_gap_not_lower_than_e1_by_10pct | `True` |
| geometry_to_h8_latent_corr_improves | `True` |
| content_gaps_positive | `True` |
| latency_overhead_le_3pct | `False` |
| finite_predictions | `True` |
| warp_params_stable | `True` |

## Interpretation

- H8 true-action NMSE relative delta vs E1: `-1.074%`.
- H1 NMSE relative delta vs E1: `-0.338%`.
- Minimum high-geometry H8 endpoint reverse gap: `+0.002067`.
- Path reverse gap: E1 `+0.029095`, A0 `+0.031761`.
- Delta cosine reverse gap: E1 `+0.042387`, A0 `+0.044721`.
- Endpoint SE2 -> H8 latent reverse-gap correlation: E1 `-0.062835`, A0 `0.134793`.
