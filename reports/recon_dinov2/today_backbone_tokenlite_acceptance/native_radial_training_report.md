# Native Radial Training Report

Seed0 only. These variants are diagnostics for whether radial/native training can reduce reliance on inference-time BaseNormBlend; they are not promoted without multi-seed confirmation.

| variant | split | H8 | path | H8_norm | radial_alpha_H8 | zero_gap | shuffle_gap | decision |
|---|---|---:|---:|---:|---:|---:|---:|---|
| a3_tokenlite_native_radial_lam001_norm003 | val | 0.452041 | 0.385760 | 0.823540 | 0.613613 | 0.295434 | 0.094064 | POSITIVE_SEED0 |
| a3_tokenlite_native_radial_lam003_norm003 | val | 0.452642 | 0.386093 | 0.828392 | 0.617370 | 0.291329 | 0.094476 | POSITIVE_SEED0 |
| a3_tokenlite_smallblend_g025_radial_lam001_norm003 | val | 0.451495 | 0.385580 | 0.815115 | 0.606922 | 0.286706 | 0.094839 | POSITIVE_SEED0 |
| a3_tokenlite_native_radial_lam001_norm003 | test | 0.467081 | 0.399827 | 0.813774 | 0.599573 | 0.278148 | 0.096456 | POSITIVE_SEED0 |
| a3_tokenlite_native_radial_lam003_norm003 | test | 0.467558 | 0.400092 | 0.818834 | 0.603505 | 0.274257 | 0.096846 | POSITIVE_SEED0 |
| a3_tokenlite_smallblend_g025_radial_lam001_norm003 | test | 0.467253 | 0.400171 | 0.805564 | 0.592851 | 0.269154 | 0.097141 | POSITIVE_SEED0 |

Conclusion: native/small-blend radial training improves the norm gate on seed0 and keeps action gaps positive, but it was not expanded to seed1/2 in this pass because calibrated gamma=0.50 already established the safer official candidate and native test accuracy was not clearly better than the calibrated multi-seed candidate.
