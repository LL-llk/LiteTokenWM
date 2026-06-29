# AWR-WM ActionCond-v1 A3_CAGE_v1 Report

Scope: H8 action-conditioned latent world model only. No planner, ranking, CEM, MPC, goal scoring, DINOv2 re-encoding, H12 gate, transformer, GRU, ConvGRU, sequence attention, diffusion, or patch-token model was used.

Decision: **REJECT_ENDPOINT_REGRESSION**
Best variant: `best_A3_mid_A0obj_endpoint_lam1e-3` from `phase1_single_seed`
Recommendation: Endpoint improved only with unacceptable H8/path or hard-subset regression.

## Endpoint Probes

| probe | hidden | seed | true H8 trans RMSE | true H8 rot MAE | val H8 trans RMSE | val H8 rot MAE |
|---|---:|---:|---:|---:|---:|---:|
| P_train | 128 | 17 | 0.793942 | 0.472081 | 0.739905 | 0.309507 |
| P_eval | 96 | 1017 | 0.796984 | 0.457385 | 0.761506 | 0.302372 |

## Group A Capacity

| variant | H8 NMSE | path NMSE | H8 norm | turn | strong | high_delta | P_eval H8 trans | P_eval H8 rot | params |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A3_small_residual | 0.503868 | 0.426667 | 0.814499 | 0.569706 | 0.574621 | 0.557848 | 1.198089 | 0.507300 | 135207 |
| A3_small_repro_A0obj | 0.531893 | 0.451089 | 0.784136 | 0.593290 | 0.600950 | 0.580190 | 1.169437 | 0.534017 | 135207 |
| A3_mid_A0obj_width1p5 | 0.515711 | 0.440174 | 0.772463 | 0.575160 | 0.582744 | 0.560387 | 1.108537 | 0.490206 | 243831 |
| A3_mid_A0obj_width2p0 | 0.506444 | 0.433125 | 0.773041 | 0.564143 | 0.572401 | 0.549889 | 1.166549 | 0.494663 | 380103 |
| A3_mid_A0obj_depth3 | 0.514402 | 0.438736 | 0.780407 | 0.572354 | 0.578198 | 0.558780 | 1.129446 | 0.492922 | 309928 |

## Phase 1

| variant | group | latent filter | H8 | path | norm | P_eval trans | P_eval rot | P_train trans | hacking | resid mean/p90/max | latency |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| best_A3_mid_A0obj_endpoint_lam1e-3 | B_low_endpoint | `False` | 0.507329 | 0.433363 | 0.766264 | 0.865361 | 0.419420 | 0.802465 | `False` | 0.141/0.224/0.396 | 10.467 |
| best_A3_mid_A0obj_endpoint_lam1e-3_delta5e-4_gradcap005 | D_tiny_delta | `False` | 0.507231 | 0.433396 | 0.766742 | 0.896654 | 0.434305 | 0.839394 | `False` | 0.141/0.225/0.397 | 10.219 |
| best_A3_mid_A0obj_endpoint_lam1e-3_gradcap005 | C_grad_cap | `False` | 0.506342 | 0.432943 | 0.767625 | 0.906731 | 0.434850 | 0.848165 | `False` | 0.140/0.224/0.396 | 10.227 |
| best_A3_mid_A0obj_endpoint_lam3e-4 | B_low_endpoint | `False` | 0.506491 | 0.433109 | 0.769387 | 1.073845 | 0.473721 | 1.036314 | `False` | 0.140/0.225/0.397 | 10.479 |
| A3_mid_A0obj_width1p5 | A_capacity | `False` | 0.515711 | 0.440174 | 0.772463 | 1.108537 | 0.490206 | 1.084131 | `False` | 0.135/0.212/0.383 | 10.269 |
| A3_mid_A0obj_depth3 | A_capacity | `False` | 0.514402 | 0.438736 | 0.780407 | 1.129446 | 0.492922 | 1.114199 | `False` | 0.141/0.221/0.394 | 12.204 |
| best_A3_mid_A0obj_endpoint_lam1e-4 | B_low_endpoint | `False` | 0.506481 | 0.433114 | 0.771158 | 1.133206 | 0.488161 | 1.100903 | `False` | 0.140/0.224/0.397 | 10.530 |
| A3_mid_A0obj_width2p0 | A_capacity | `False` | 0.506444 | 0.433125 | 0.773041 | 1.166549 | 0.494663 | 1.137632 | `False` | 0.140/0.224/0.397 | 10.243 |

## Phase 2

No Phase 2 variants passed the latent filter.

## Baselines

| model | H1 | H8 | path | norm | endpoint corr | P_eval trans | P_eval rot | turn | strong | high_delta |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A0_split | 0.307149 | 0.524183 | 0.442822 | 0.784469 | 0.134875 | 1.220483 | 0.540102 | 0.597258 | 0.592307 | 0.587970 |
| A2_delta_cos_lam005 | 0.310123 | 0.523593 | 0.443723 | 0.784754 | 0.255616 | 1.249816 | 0.522330 | 0.601667 | 0.599325 | 0.591686 |
| A3_small_residual | 0.298505 | 0.503868 | 0.426667 | 0.814499 | 0.147822 | 1.198089 | 0.507300 | 0.569706 | 0.574621 | 0.557848 |

## Gates

| gate | passed |
|---|---:|
| h8_nmse_lt_0_4938 | `False` |
| path_nmse_lt_0_4181 | `False` |
| h8_norm_ratio_ge_a3 | `False` |
| endpoint_translation_improves_vs_a3 | `True` |
| endpoint_rotation_improves_vs_a3 | `True` |
| hard_subsets_not_worse_vs_a3 | `True` |
| latent_filter_passed | `False` |
| finite_predictions | `True` |
| warp_no_saturation | `True` |
| capacity_scaling_valid | `False` |
| probe_hacking_detected | `False` |

## Gradient Diagnostics

| variant | L_latent | L_endpoint | L_delta | ||g_latent|| | ||g_endpoint raw|| | ||g_endpoint used|| | cos(endpoint, latent) | ||g_delta raw|| | cos(delta, latent) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| best_A3_mid_A0obj_endpoint_lam1e-3 | 0.914326 | 0.527082 | 0.000000 | 0.296011 | 18.644205 | 0.018544 | -0.074551 | 0.000000 | +0.000000 |
| best_A3_mid_A0obj_endpoint_lam1e-3_delta5e-4_gradcap005 | 0.914267 | 0.596744 | 0.848238 | 0.292453 | 19.282337 | 0.014177 | -0.061674 | 0.337149 | +0.225703 |
| best_A3_mid_A0obj_endpoint_lam1e-3_gradcap005 | 0.914293 | 0.597356 | 0.000000 | 0.293932 | 19.271372 | 0.014188 | -0.062160 | 0.000000 | +0.000000 |
| best_A3_mid_A0obj_endpoint_lam3e-4 | 0.914145 | 0.795349 | 0.000000 | 0.291371 | 18.676743 | 0.005584 | -0.038925 | 0.000000 | +0.000000 |
| A3_mid_A0obj_width1p5 | 0.931486 | 0.000000 | 0.000000 | 0.279805 | 0.000000 | 0.000000 | +0.000000 | 0.000000 | +0.000000 |
| A3_mid_A0obj_depth3 | 0.923445 | 0.000000 | 0.000000 | 0.300586 | 0.000000 | 0.000000 | +0.000000 | 0.000000 | +0.000000 |
| best_A3_mid_A0obj_endpoint_lam1e-4 | 0.914171 | 0.867816 | 0.000000 | 0.290979 | 17.977533 | 0.001792 | -0.029423 | 0.000000 | +0.000000 |
| A3_mid_A0obj_width2p0 | 0.914162 | 0.000000 | 0.000000 | 0.291374 | 0.000000 | 0.000000 | +0.000000 | 0.000000 | +0.000000 |

## Interpretation

- Best Group A by Phase1 H8/path was `A3_mid_A0obj_width2p0`.
- Capacity scaling valid: `False`.
- Probe hacking detected: `False`.
- Best selected variant latent filter passed: `False`.
- Endpoint raw gradients were much larger than latent gradients and mildly conflicted with them; the low schedule/cap constrained the used auxiliary gradient, but latent H8/path still missed the filter.

## Notes

- P_train was used only for the endpoint auxiliary loss; P_eval was independent and used for endpoint ranking/diagnostics.
- Phase 2 selection used the latent filter first. Endpoint metrics were considered only after H8/path/hard-subset stability passed.
- Endpoint lambda 0.10 was not used.
- Checkpoints were written under ignored checkpoint paths and were not committed.
