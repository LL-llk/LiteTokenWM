# AWR-WM ActionCond-v1 A2 Delta-Cosine Sweep

Scope: H8 action-conditioned latent world model only. No planner, ranking, CEM, MPC, goal scoring, DINOv2 re-encoding, H12 acceptance gate, endpoint reverse loss, norm loss, raw delta NMSE training loss, or checkpoint commit was used.

Decision: **CONDITIONAL_PASS**
Best variant: `A2_delta_cos_lam005`
Recommendation: Keep A0 as main baseline and consider A3 deeper residual transition.

## Server Setup

- GPU: `NVIDIA GeForce RTX 5090`
- GPU memory: `31.356689453125` GB
- Torch: `2.8.0+cu128`
- CUDA: `12.8`
- A0 reproduction: `PASS_REPRO`

## Baseline Context

`A0_split` is the accepted main H8 ActionCond-v1 baseline because the ActionCond-v1 structure fixed the main action-conditioning weakness. `A1_path` and `A1b_mixed_path` were retained as stable positive ablations but were not promoted because their path NMSE gains were below the 0.5% gate.

## Lambda Results

| variant | lambda_delta | decision | H8 NMSE | path NMSE | delta cosine path | H8 rel vs A0 | path rel vs A0 | delta rel vs A0 |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| A2_delta_cos_lam0005 | 0.005 | FAIL | 0.527342 | 0.445048 | 0.874670 | +0.602% | +0.503% | +0.158% |
| A2_delta_cos_lam001 | 0.010 | FAIL | 0.526361 | 0.444583 | 0.874738 | +0.415% | +0.397% | +0.166% |
| A2_delta_cos_lam002 | 0.020 | CONDITIONAL_PASS | 0.525630 | 0.444489 | 0.871508 | +0.275% | +0.376% | -0.204% |
| A2_delta_cos_lam005 | 0.050 | CONDITIONAL_PASS | 0.523580 | 0.443717 | 0.870889 | -0.116% | +0.202% | -0.275% |

## True-Action Stepwise Metrics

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
| A1b_mixed_path | NMSE | 0.307884 | 0.382244 | 0.417772 | 0.443559 | 0.467051 | 0.486731 | 0.505200 | 0.521111 | 0.441444 |
| A1b_mixed_path | cosine | 0.167680 | 0.211908 | 0.234504 | 0.251199 | 0.266441 | 0.279243 | 0.291240 | 0.301743 | 0.250495 |
| A1b_mixed_path | norm ratio | 0.890837 | 0.852051 | 0.831507 | 0.817264 | 0.806637 | 0.798750 | 0.792787 | 0.787053 | 0.822111 |
| A1b_mixed_path | delta cosine | 0.536967 | 0.827966 | 0.895428 | 0.922693 | 0.936271 | 0.946053 | 0.955392 | 0.961767 | 0.872817 |
| A2_delta_cos_lam0005 | NMSE | 0.308362 | 0.383394 | 0.419998 | 0.447040 | 0.471319 | 0.491902 | 0.511027 | 0.527342 | 0.445048 |
| A2_delta_cos_lam0005 | cosine | 0.167922 | 0.212613 | 0.235845 | 0.253321 | 0.269110 | 0.282593 | 0.295130 | 0.305971 | 0.252813 |
| A2_delta_cos_lam0005 | norm ratio | 0.890249 | 0.851255 | 0.831202 | 0.817413 | 0.807022 | 0.798848 | 0.792549 | 0.787060 | 0.821950 |
| A2_delta_cos_lam0005 | delta cosine | 0.536550 | 0.829845 | 0.897370 | 0.925272 | 0.938549 | 0.948360 | 0.957415 | 0.963996 | 0.874670 |
| A2_delta_cos_lam001 | NMSE | 0.308619 | 0.383422 | 0.419769 | 0.446568 | 0.470672 | 0.491116 | 0.510134 | 0.526361 | 0.444583 |
| A2_delta_cos_lam001 | cosine | 0.168093 | 0.212671 | 0.235767 | 0.253124 | 0.268825 | 0.282234 | 0.294728 | 0.305532 | 0.252622 |
| A2_delta_cos_lam001 | norm ratio | 0.889752 | 0.850498 | 0.830152 | 0.816042 | 0.805377 | 0.797019 | 0.790492 | 0.784931 | 0.820533 |
| A2_delta_cos_lam001 | delta cosine | 0.536868 | 0.829953 | 0.897273 | 0.925106 | 0.938579 | 0.948452 | 0.957595 | 0.964076 | 0.874738 |
| A2_delta_cos_lam002 | NMSE | 0.309923 | 0.384605 | 0.420187 | 0.446447 | 0.469934 | 0.490072 | 0.509114 | 0.525630 | 0.444489 |
| A2_delta_cos_lam002 | cosine | 0.168735 | 0.213170 | 0.235821 | 0.252899 | 0.268311 | 0.281569 | 0.294109 | 0.305140 | 0.252469 |
| A2_delta_cos_lam002 | norm ratio | 0.890746 | 0.853020 | 0.833155 | 0.818713 | 0.807347 | 0.798678 | 0.791998 | 0.785637 | 0.822412 |
| A2_delta_cos_lam002 | delta cosine | 0.538209 | 0.829501 | 0.893776 | 0.919587 | 0.933331 | 0.943727 | 0.953198 | 0.960735 | 0.871508 |
| A2_delta_cos_lam005 | NMSE | 0.310118 | 0.384585 | 0.420009 | 0.445938 | 0.469099 | 0.488925 | 0.507478 | 0.523580 | 0.443717 |
| A2_delta_cos_lam005 | cosine | 0.168844 | 0.213150 | 0.235673 | 0.252532 | 0.267738 | 0.280824 | 0.293108 | 0.303935 | 0.251976 |
| A2_delta_cos_lam005 | norm ratio | 0.891183 | 0.853408 | 0.833690 | 0.819284 | 0.807793 | 0.798766 | 0.791506 | 0.784764 | 0.822549 |
| A2_delta_cos_lam005 | delta cosine | 0.538463 | 0.829325 | 0.893489 | 0.918910 | 0.932535 | 0.942624 | 0.951978 | 0.959791 | 0.870889 |

## Action And Geometry Diagnostics

| model | high-geom endpoint reverse gap | path reverse gap | delta reverse gap | endpoint SE2 -> H8 corr | zero gap | shuffle gap | repeat gap | noise0.5 gap | noise1.0 gap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A0_split | +0.002066 | +0.031761 | +0.044721 | 0.134779 | +0.169972 | +0.046434 | +0.067382 | +0.005613 | +0.031297 |
| A2_delta_cos_lam0005 | +0.003006 | +0.031195 | +0.044387 | 0.166791 | +0.145238 | +0.045175 | +0.063220 | +0.004597 | +0.023211 |
| A2_delta_cos_lam001 | +0.003460 | +0.031300 | +0.044596 | 0.178807 | +0.144028 | +0.044737 | +0.062705 | +0.004828 | +0.023516 |
| A2_delta_cos_lam002 | +0.004855 | +0.034732 | +0.048892 | 0.163893 | +0.139508 | +0.051660 | +0.075917 | +0.004996 | +0.027393 |
| A2_delta_cos_lam005 | +0.006113 | +0.035353 | +0.049458 | 0.256240 | +0.145226 | +0.052425 | +0.074915 | +0.004818 | +0.025767 |

## Latency And Stability

| model | params | median H8 ms | robust overhead vs A0 | finite | warp saturation |
|---|---:|---:|---:|---:|---:|
| A0_split | 94501 | 4.201711 | +0.000% | `True` | 0.000000 |
| A2_delta_cos_lam0005 | 94501 | 4.195136 | -0.015% | `True` | 0.000000 |
| A2_delta_cos_lam001 | 94501 | 4.205815 | -0.421% | `True` | 0.000000 |
| A2_delta_cos_lam002 | 94501 | 4.186836 | -0.154% | `True` | 0.000000 |
| A2_delta_cos_lam005 | 94501 | 4.206956 | -0.411% | `True` | 0.000000 |

## Variant Gates

| variant | gate | passed |
|---|---|---:|
| A2_delta_cos_lam0005 | h8_or_path_accuracy_gate | `False` |
| A2_delta_cos_lam0005 | h8_true_nmse_not_worse_0_3pct_vs_a0 | `False` |
| A2_delta_cos_lam0005 | h1_nmse_regression_le_1pct_vs_a0 | `True` |
| A2_delta_cos_lam0005 | h8_norm_ratio_drop_le_1pct_vs_a0 | `True` |
| A2_delta_cos_lam0005 | true_delta_cosine_improves_vs_a0 | `False` |
| A2_delta_cos_lam0005 | delta_cosine_reverse_gap_within_10pct_vs_a0 | `True` |
| A2_delta_cos_lam0005 | endpoint_corr_positive_or_improves_with_h8 | `True` |
| A2_delta_cos_lam0005 | high_geometry_endpoint_reverse_gap_positive | `True` |
| A2_delta_cos_lam0005 | content_gaps_positive | `True` |
| A2_delta_cos_lam0005 | latency_overhead_le_3pct_vs_a0 | `True` |
| A2_delta_cos_lam0005 | finite_predictions | `True` |
| A2_delta_cos_lam0005 | warp_params_no_saturation | `True` |
| A2_delta_cos_lam001 | h8_or_path_accuracy_gate | `False` |
| A2_delta_cos_lam001 | h8_true_nmse_not_worse_0_3pct_vs_a0 | `False` |
| A2_delta_cos_lam001 | h1_nmse_regression_le_1pct_vs_a0 | `True` |
| A2_delta_cos_lam001 | h8_norm_ratio_drop_le_1pct_vs_a0 | `True` |
| A2_delta_cos_lam001 | true_delta_cosine_improves_vs_a0 | `False` |
| A2_delta_cos_lam001 | delta_cosine_reverse_gap_within_10pct_vs_a0 | `True` |
| A2_delta_cos_lam001 | endpoint_corr_positive_or_improves_with_h8 | `True` |
| A2_delta_cos_lam001 | high_geometry_endpoint_reverse_gap_positive | `True` |
| A2_delta_cos_lam001 | content_gaps_positive | `True` |
| A2_delta_cos_lam001 | latency_overhead_le_3pct_vs_a0 | `True` |
| A2_delta_cos_lam001 | finite_predictions | `True` |
| A2_delta_cos_lam001 | warp_params_no_saturation | `True` |
| A2_delta_cos_lam002 | h8_or_path_accuracy_gate | `False` |
| A2_delta_cos_lam002 | h8_true_nmse_not_worse_0_3pct_vs_a0 | `True` |
| A2_delta_cos_lam002 | h1_nmse_regression_le_1pct_vs_a0 | `True` |
| A2_delta_cos_lam002 | h8_norm_ratio_drop_le_1pct_vs_a0 | `True` |
| A2_delta_cos_lam002 | true_delta_cosine_improves_vs_a0 | `True` |
| A2_delta_cos_lam002 | delta_cosine_reverse_gap_within_10pct_vs_a0 | `True` |
| A2_delta_cos_lam002 | endpoint_corr_positive_or_improves_with_h8 | `True` |
| A2_delta_cos_lam002 | high_geometry_endpoint_reverse_gap_positive | `True` |
| A2_delta_cos_lam002 | content_gaps_positive | `True` |
| A2_delta_cos_lam002 | latency_overhead_le_3pct_vs_a0 | `True` |
| A2_delta_cos_lam002 | finite_predictions | `True` |
| A2_delta_cos_lam002 | warp_params_no_saturation | `True` |
| A2_delta_cos_lam005 | h8_or_path_accuracy_gate | `False` |
| A2_delta_cos_lam005 | h8_true_nmse_not_worse_0_3pct_vs_a0 | `True` |
| A2_delta_cos_lam005 | h1_nmse_regression_le_1pct_vs_a0 | `True` |
| A2_delta_cos_lam005 | h8_norm_ratio_drop_le_1pct_vs_a0 | `True` |
| A2_delta_cos_lam005 | true_delta_cosine_improves_vs_a0 | `True` |
| A2_delta_cos_lam005 | delta_cosine_reverse_gap_within_10pct_vs_a0 | `True` |
| A2_delta_cos_lam005 | endpoint_corr_positive_or_improves_with_h8 | `True` |
| A2_delta_cos_lam005 | high_geometry_endpoint_reverse_gap_positive | `True` |
| A2_delta_cos_lam005 | content_gaps_positive | `True` |
| A2_delta_cos_lam005 | latency_overhead_le_3pct_vs_a0 | `True` |
| A2_delta_cos_lam005 | finite_predictions | `True` |
| A2_delta_cos_lam005 | warp_params_no_saturation | `True` |
