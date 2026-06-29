# AWR-WM ActionCond-v1 A0 Latency Audit

Scope: H8 action-conditioned latent world model inference only. No training, checkpoint edits, DINOv2 re-encoding, H12 gate, planner, ranking, CEM, MPC, or goal scoring was run.

Decision: **PASS_LATENCY**
Device: `mps`; batch size: `64`; repeats: `7`; timed iters/repeat: `50`

## Correctness

| check | value |
|---|---:|
| feature shape | `[64, 8, 9]` |
| all features finite | `True` |
| feature max abs diff vs loop reference | 0.00000036 |
| prediction max abs diff vs loop reference | 0.00000381 |
| features match tolerance | `True` |
| predictions match tolerance | `True` |

## End-to-End Latency

| model | median ms | mean ms | std ms | p90 ms | p95 ms |
|---|---:|---:|---:|---:|---:|
| E1_mixed_h4_h8 | 20.862125 | 21.389148 | 0.970438 | 22.480529 | 23.731130 |
| A0_split | 21.001333 | 21.489380 | 0.909385 | 22.639325 | 23.673573 |

## Latency Decomposition

| model | component | median ms | mean ms | std ms | p95 ms |
|---|---|---:|---:|---:|---:|
| E1_mixed_h4_h8 | feature_construction | n/a | n/a | n/a | n/a |
| E1_mixed_h4_h8 | normalization | 0.465167 | 0.485051 | 0.086238 | 0.610308 |
| E1_mixed_h4_h8 | model_rollout | 20.526292 | 20.961824 | 0.878357 | 22.358311 |
| E1_mixed_h4_h8 | end_to_end | 20.862125 | 21.389148 | 0.970438 | 23.731130 |
| A0_split | feature_construction | 0.258334 | 0.258669 | 0.013726 | 0.274709 |
| A0_split | normalization | 0.462542 | 0.466261 | 0.039504 | 0.524836 |
| A0_split | model_rollout | 20.527375 | 21.003258 | 0.881065 | 22.419536 |
| A0_split | end_to_end | 21.001333 | 21.489380 | 0.909385 | 23.673573 |

## Previous Versus Current

- Previous report: `reports/recon_dinov2/awr_wm_actioncond_v1_a0_split_report.json`
- Previous decision: `CONDITIONAL_PASS`
- Previous E1 median H8: `21.076938 ms`
- Previous A0 median H8: `22.131354 ms`
- Previous overhead: `+5.00%`
- Current A0 median delta vs previous: `-5.11%`

## Interpretation

- A0 median end-to-end overhead: `+0.67%`.
- Likely overhead source: `within_gate_after_vectorized_feature_builder`.
- Feature construction median: `0.258334 ms`.
- Model rollout median overhead: `+0.01%`.
- A0 can upgrade from CONDITIONAL_PASS to PASS on latency: `True`.
