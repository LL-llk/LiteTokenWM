# AWR-WM ActionCond-v1 A1b Mixed-Path Report

Scope: H8 action-conditioned latent prediction only. No planner, ranking, CEM, MPC, goal scoring, DINOv2 re-encoding, H12 acceptance gate, A2 delta loss, norm loss, endpoint reverse loss, contrastive/ranking loss, or downstream action-selection logic was used.

A1_path was not promoted because path NMSE improved only 0.204% vs A0, below the 0.5% PASS gate, and H1/H2/H3 plus the strongest subset regressed slightly.

A1b keeps the accepted A0-split architecture and restores the original mixed H4/H8 anchors, then adds a small full-path regularizer. This tests whether path supervision can help without diluting early and mid-step supervision.

Decision: **CONDITIONAL_PASS**
Reason: A1b improves path NMSE but remains below the 0.5% PASS gate.
Train device: `cpu`; eval device: `mps`
A1b checkpoint: `checkpoints/recon_awr_wm_actioncond_v1/a1b_mixed_path/best.pt`

## Objective

- Architecture: A0-split (`action_affine_warp_residual_actioncond_v1_a0_split`), unchanged.
- Warp branch input: normalized first three local action features only.
- FiLM/residual branch input: full normalized 9D ActionCond-v1 vector.
- Objective: `L_H1 + 0.5 * mean(L_H1...L_H4) + 0.25 * mean(L_H1...L_H8) + 0.25 * mean(L_H1...L_H8)`.
- No delta, norm, endpoint reverse, contrastive, ranking, planner-aware, CEM, or MPC loss was added.

## Feature Builder Check

| check | value |
|---|---:|
| feature shape | `[64, 8, 9]` |
| all features finite | `True` |
| feature max abs diff vs loop reference | 0.00000036 |
| prediction max abs diff vs loop reference | 0.00000429 |
| features match tolerance | `True` |
| predictions match tolerance | `True` |

## True-Action Stepwise Metrics

| model | metric | H1 | H2 | H3 | H4 | H5 | H6 | H7 | H8 | path |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E1_mixed_h4_h8 | NMSE | 0.308190 | 0.383036 | 0.420611 | 0.448229 | 0.472844 | 0.493284 | 0.512732 | 0.529877 | 0.446100 |
| E1_mixed_h4_h8 | cosine | 0.167384 | 0.212187 | 0.235975 | 0.253553 | 0.269159 | 0.282079 | 0.294252 | 0.304856 | 0.252431 |
| E1_mixed_h4_h8 | norm ratio | 0.896600 | 0.854635 | 0.833942 | 0.822023 | 0.814737 | 0.810398 | 0.807983 | 0.806969 | 0.830911 |
| A0_split | NMSE | 0.307147 | 0.382304 | 0.418391 | 0.444793 | 0.468843 | 0.489001 | 0.507914 | 0.524185 | 0.442822 |
| A0_split | cosine | 0.167386 | 0.212138 | 0.235109 | 0.252193 | 0.267788 | 0.280909 | 0.293224 | 0.303996 | 0.251593 |
| A0_split | norm ratio | 0.889401 | 0.849386 | 0.828352 | 0.814092 | 0.803686 | 0.795930 | 0.789939 | 0.784475 | 0.819408 |
| A1_path | NMSE | 0.307487 | 0.382718 | 0.418461 | 0.444220 | 0.467597 | 0.487196 | 0.505794 | 0.521883 | 0.441919 |
| A1_path | cosine | 0.167464 | 0.212184 | 0.234940 | 0.251660 | 0.266843 | 0.279601 | 0.291689 | 0.302301 | 0.250835 |
| A1_path | norm ratio | 0.891427 | 0.851822 | 0.830914 | 0.816552 | 0.806230 | 0.798647 | 0.792810 | 0.787284 | 0.821961 |
| A1b_mixed_path | NMSE | 0.307884 | 0.382244 | 0.417772 | 0.443560 | 0.467051 | 0.486732 | 0.505201 | 0.521113 | 0.441445 |
| A1b_mixed_path | cosine | 0.167680 | 0.211908 | 0.234504 | 0.251199 | 0.266440 | 0.279242 | 0.291239 | 0.301742 | 0.250494 |
| A1b_mixed_path | norm ratio | 0.890838 | 0.852055 | 0.831513 | 0.817273 | 0.806647 | 0.798763 | 0.792802 | 0.787069 | 0.822120 |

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
| A1_path | all | 552 | 0.521883 |
| A1_path | turning | 138 | 0.596020 |
| A1_path | strongest | 57 | 0.594363 |
| A1_path | high_delta | 276 | 0.585735 |
| A1_path | top_20_reverse_endpoint_se2_gap | 111 | 0.512241 |
| A1_path | top_20_reverse_path_se2_gap | 111 | 0.505087 |
| A1_path | top_20_reverse_endpoint_translation_gap | 111 | 0.512241 |
| A1_path | top_20_reverse_path_translation_gap | 111 | 0.508608 |
| A1b_mixed_path | all | 552 | 0.521113 |
| A1b_mixed_path | turning | 138 | 0.594770 |
| A1b_mixed_path | strongest | 57 | 0.592214 |
| A1b_mixed_path | high_delta | 276 | 0.585457 |
| A1b_mixed_path | top_20_reverse_endpoint_se2_gap | 111 | 0.512562 |
| A1b_mixed_path | top_20_reverse_path_se2_gap | 111 | 0.505265 |
| A1b_mixed_path | top_20_reverse_endpoint_translation_gap | 111 | 0.512562 |
| A1b_mixed_path | top_20_reverse_path_translation_gap | 111 | 0.508800 |

## A0 Vs A1 Vs A1b Action Gaps

| model | mode | subset | H8 endpoint gap | path gap | delta cosine path gap |
|---|---|---|---:|---:|---:|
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
| A1_path | zero_actions | all | +0.208256 | +0.185107 | +0.075782 |
| A1_path | zero_actions | top_20_reverse_endpoint_se2_gap | +0.180267 | +0.194946 | +0.081134 |
| A1_path | zero_actions | top_20_reverse_path_se2_gap | +0.177009 | +0.194913 | +0.082101 |
| A1_path | shuffled_actions_within_batch | all | +0.046646 | +0.052336 | +0.047885 |
| A1_path | shuffled_actions_within_batch | top_20_reverse_endpoint_se2_gap | +0.044905 | +0.055819 | +0.051947 |
| A1_path | shuffled_actions_within_batch | top_20_reverse_path_se2_gap | +0.046568 | +0.057988 | +0.054012 |
| A1_path | reversed_action_sequence | all | +0.001311 | +0.031928 | +0.045845 |
| A1_path | reversed_action_sequence | top_20_reverse_endpoint_se2_gap | +0.002855 | +0.069165 | +0.071573 |
| A1_path | reversed_action_sequence | top_20_reverse_path_se2_gap | +0.002899 | +0.071662 | +0.074133 |
| A1_path | repeat_first_action | all | +0.073022 | +0.040673 | +0.024228 |
| A1_path | repeat_first_action | top_20_reverse_endpoint_se2_gap | +0.113587 | +0.052595 | +0.028418 |
| A1_path | repeat_first_action | top_20_reverse_path_se2_gap | +0.115142 | +0.053072 | +0.029747 |
| A1_path | gaussian_noisy_actions_0_5x | all | +0.005741 | +0.005432 | +0.008517 |
| A1_path | gaussian_noisy_actions_0_5x | top_20_reverse_endpoint_se2_gap | +0.007812 | +0.005145 | +0.006225 |
| A1_path | gaussian_noisy_actions_0_5x | top_20_reverse_path_se2_gap | +0.008470 | +0.005483 | +0.006629 |
| A1_path | gaussian_noisy_actions_1_0x | all | +0.032510 | +0.031225 | +0.029938 |
| A1_path | gaussian_noisy_actions_1_0x | top_20_reverse_endpoint_se2_gap | +0.034735 | +0.030614 | +0.030569 |
| A1_path | gaussian_noisy_actions_1_0x | top_20_reverse_path_se2_gap | +0.035038 | +0.031539 | +0.031812 |
| A1b_mixed_path | zero_actions | all | +0.171816 | +0.158797 | +0.068816 |
| A1b_mixed_path | zero_actions | top_20_reverse_endpoint_se2_gap | +0.143010 | +0.167237 | +0.075135 |
| A1b_mixed_path | zero_actions | top_20_reverse_path_se2_gap | +0.139558 | +0.167170 | +0.076055 |
| A1b_mixed_path | shuffled_actions_within_batch | all | +0.046774 | +0.052849 | +0.048420 |
| A1b_mixed_path | shuffled_actions_within_batch | top_20_reverse_endpoint_se2_gap | +0.044860 | +0.056110 | +0.052493 |
| A1b_mixed_path | shuffled_actions_within_batch | top_20_reverse_path_se2_gap | +0.046745 | +0.058406 | +0.054560 |
| A1b_mixed_path | reversed_action_sequence | all | +0.000892 | +0.032135 | +0.045941 |
| A1b_mixed_path | reversed_action_sequence | top_20_reverse_endpoint_se2_gap | +0.002150 | +0.069650 | +0.071704 |
| A1b_mixed_path | reversed_action_sequence | top_20_reverse_path_se2_gap | +0.002397 | +0.072181 | +0.074166 |
| A1b_mixed_path | repeat_first_action | all | +0.069712 | +0.039043 | +0.023885 |
| A1b_mixed_path | repeat_first_action | top_20_reverse_endpoint_se2_gap | +0.110292 | +0.051303 | +0.028273 |
| A1b_mixed_path | repeat_first_action | top_20_reverse_path_se2_gap | +0.111202 | +0.051396 | +0.029566 |
| A1b_mixed_path | gaussian_noisy_actions_0_5x | all | +0.006043 | +0.005775 | +0.009019 |
| A1b_mixed_path | gaussian_noisy_actions_0_5x | top_20_reverse_endpoint_se2_gap | +0.007850 | +0.005462 | +0.006502 |
| A1b_mixed_path | gaussian_noisy_actions_0_5x | top_20_reverse_path_se2_gap | +0.008608 | +0.005871 | +0.006981 |
| A1b_mixed_path | gaussian_noisy_actions_1_0x | all | +0.034007 | +0.032624 | +0.031245 |
| A1b_mixed_path | gaussian_noisy_actions_1_0x | top_20_reverse_endpoint_se2_gap | +0.036179 | +0.031765 | +0.031761 |
| A1b_mixed_path | gaussian_noisy_actions_1_0x | top_20_reverse_path_se2_gap | +0.036478 | +0.032766 | +0.033080 |

## A0 Vs A1 Vs A1b Geometry Correlations

| model | geometry gap | corr H8 reverse gap | corr path reverse gap |
|---|---|---:|---:|
| A0_split | endpoint_se2_gap | 0.134793 | 0.721787 |
| A0_split | path_se2_gap | 0.140959 | 0.759219 |
| A0_split | endpoint_translation_gap | 0.134793 | 0.721787 |
| A0_split | path_translation_gap | 0.128419 | 0.723340 |
| A1_path | endpoint_se2_gap | 0.129990 | 0.723514 |
| A1_path | path_se2_gap | 0.147525 | 0.763178 |
| A1_path | endpoint_translation_gap | 0.129990 | 0.723514 |
| A1_path | path_translation_gap | 0.137002 | 0.728005 |
| A1b_mixed_path | endpoint_se2_gap | 0.121676 | 0.720661 |
| A1b_mixed_path | path_se2_gap | 0.138932 | 0.759199 |
| A1b_mixed_path | endpoint_translation_gap | 0.121676 | 0.720661 |
| A1b_mixed_path | path_translation_gap | 0.121000 | 0.722341 |

## Latency, Params, And Memory

| model | params | median H8 ms | mean H8 ms | p90 H8 ms | memory RSS MB |
|---|---:|---:|---:|---:|---:|
| A0_split | 94501 | 20.996271 | 21.081413 | 21.153034 | 2556.6 |
| A1_path | 94501 | 21.963104 | 21.803475 | 22.094634 | 2556.6 |
| A1b_mixed_path | 94501 | 20.910979 | 21.024421 | 21.200245 | 2556.6 |

## Robust Latency Cross-Check

Robust timing uses `7` repeats with `50` timed calls per repeat after `10` warmup calls on `mps`.

| model | component | median ms | mean ms | std ms | p95 ms |
|---|---|---:|---:|---:|---:|
| A0_split | feature_construction | 0.257812 | 0.258201 | 0.013348 | 0.271985 |
| A0_split | normalization | 0.454605 | 0.456900 | 0.054545 | 0.520011 |
| A0_split | model_rollout | 20.521625 | 21.197843 | 1.375214 | 23.679511 |
| A0_split | end_to_end | 20.984167 | 21.415306 | 0.855371 | 22.716366 |
| A1b_mixed_path | feature_construction | 0.258750 | 0.258595 | 0.013350 | 0.270625 |
| A1b_mixed_path | normalization | 0.460541 | 0.466925 | 0.047980 | 0.526054 |
| A1b_mixed_path | model_rollout | 20.514105 | 20.945876 | 0.865648 | 22.323904 |
| A1b_mixed_path | end_to_end | 20.980625 | 21.428855 | 0.884458 | 23.325332 |

- Robust A1b end-to-end median overhead vs A0: `-0.017%`.
- Robust A1b model-rollout median overhead vs A0: `-0.037%`.
- Robust latency gate passed: `True`.

## Warp Parameter Stability

| model | param | mean | std | max abs | saturation frac |
|---|---|---:|---:|---:|---:|
| A0_split | rotation | 0.000053 | 0.002443 | 0.017485 | 0.000000 |
| A0_split | log_scale | -0.002573 | 0.007342 | 0.018808 | 0.000000 |
| A0_split | tx | 0.003309 | 0.050958 | 0.094474 | 0.000000 |
| A0_split | ty | 0.016080 | 0.007236 | 0.040340 | 0.000000 |
| A1_path | rotation | -0.000442 | 0.002778 | 0.015873 | 0.000000 |
| A1_path | log_scale | -0.003456 | 0.006773 | 0.016409 | 0.000000 |
| A1_path | tx | 0.003313 | 0.050396 | 0.092867 | 0.000000 |
| A1_path | ty | 0.015519 | 0.006945 | 0.041356 | 0.000000 |
| A1b_mixed_path | rotation | -0.000670 | 0.003002 | 0.021027 | 0.000000 |
| A1b_mixed_path | log_scale | -0.003610 | 0.007290 | 0.019979 | 0.000000 |
| A1b_mixed_path | tx | 0.003213 | 0.051693 | 0.095770 | 0.000000 |
| A1b_mixed_path | ty | 0.015004 | 0.007597 | 0.041419 | 0.000000 |

## Norm Shrink Monitoring

- A0 H8 norm ratio: `0.784475`.
- A1b H8 norm ratio: `0.787069`.
- Relative change vs A0: `+0.331%`.
- Drops by more than 1% relative to A0: `False`.

## Acceptance Gates

| gate | passed |
|---|---:|
| path_nmse_improves_ge_0_5pct_vs_a0 | `False` |
| path_nmse_improves_vs_a0 | `True` |
| h8_true_nmse_not_worse_0_3pct_vs_a0 | `True` |
| h1_nmse_regression_le_1pct_vs_a0 | `True` |
| h8_norm_ratio_drop_le_1pct_vs_a0 | `True` |
| strongest_h8_nmse_not_worse_0_3pct_vs_a0 | `True` |
| high_geometry_endpoint_reverse_gap_positive | `True` |
| high_geometry_endpoint_reverse_gap_ge_a0 | `True` |
| path_reverse_gap_positive | `True` |
| path_reverse_gap_ge_a0 | `True` |
| delta_cosine_reverse_gap_not_down_more_than_10pct | `True` |
| geometry_to_h8_reverse_corr_positive | `True` |
| content_gaps_positive | `True` |
| latency_overhead_le_3pct_vs_a0 | `True` |
| finite_predictions | `True` |
| warp_params_no_saturation | `True` |

## Final Recommendation

Keep A0 unless there is a strong H8/action-order reason. A1b missed these PASS gates: `path_nmse_improves_ge_0_5pct_vs_a0`.
