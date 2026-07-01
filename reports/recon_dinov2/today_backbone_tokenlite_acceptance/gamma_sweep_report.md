# Gamma Sweep Report

All rows evaluate the same raw TokenLite checkpoints with inference-time BaseNormBlend only. The blend uses no target/future information.

| split | gamma | mean H8 | mean path | mean H8_norm | min H8_norm | mean radial_alpha_H8 | decision |
|---|---:|---:|---:|---:|---:|---:|---|
| test | 0.00 | 0.461366 | 0.396749 | 0.782946 | 0.778823 | 0.578793 | FAIL_NORM |
| test | 0.10 | 0.461723 | 0.397004 | 0.787513 | 0.783245 | 0.582265 | FAIL_NORM |
| test | 0.20 | 0.462260 | 0.397379 | 0.792270 | 0.787862 | 0.585824 | FAIL_NORM |
| test | 0.25 | 0.462600 | 0.397614 | 0.794725 | 0.790248 | 0.587638 | FAIL_NORM |
| test | 0.35 | 0.463433 | 0.398185 | 0.799791 | 0.795183 | 0.591338 | FAIL_NORM |
| test | 0.50 | 0.465096 | 0.399309 | 0.807812 | 0.802304 | 0.597080 | PASS_NORM; preferred accuracy/norm balance |
| test | 0.75 | 0.469124 | 0.401973 | 0.822414 | 0.814707 | 0.607214 | PASS_NORM; over-blended/worse accuracy |
| val | 0.00 | 0.450489 | 0.385598 | 0.787971 | 0.783006 | 0.587076 | FAIL_NORM |
| val | 0.10 | 0.451082 | 0.385977 | 0.792454 | 0.787254 | 0.590379 | FAIL_NORM |
| val | 0.20 | 0.451852 | 0.386472 | 0.797107 | 0.791672 | 0.593754 | FAIL_NORM |
| val | 0.25 | 0.452308 | 0.386764 | 0.799500 | 0.793948 | 0.595469 | FAIL_NORM |
| val | 0.35 | 0.453367 | 0.387444 | 0.804425 | 0.798639 | 0.598959 | FAIL_NORM |
| val | 0.50 | 0.455350 | 0.388713 | 0.812181 | 0.806048 | 0.604350 | PASS_NORM; preferred accuracy/norm balance |
| val | 0.75 | 0.459825 | 0.391559 | 0.826179 | 0.819484 | 0.613801 | PASS_NORM; over-blended/worse accuracy |
