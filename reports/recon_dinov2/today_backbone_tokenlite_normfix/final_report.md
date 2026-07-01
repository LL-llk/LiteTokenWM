# A3 TokenLite Normfix Final Report

Decision: **PROMOTE_CANDIDATE**

## Summary

The norm shrink was primarily an output-amplitude issue in the TokenLite adapter path rather than a split or checkpoint-selection issue. Raw TokenLite had strong H8/path accuracy but H8 norm ratio stayed below 0.800. Posthoc BaseNormBlend using the A3 base prediction norm at inference with `gamma=0.50` restored norm while preserving most accuracy. Training with BaseNormBlend enabled from the same checkpoint over-amplified autoregressively and failed, so the promoted candidate is a config-only output-mode derived checkpoint with unchanged TokenLite weights.

## Final Metrics

| model | seed | H1 | H4 | H6 | H8 | path | H8_norm | radial_alpha_H8 | turning | strongest | high_delta | zero_gap | shuffle_gap | latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A3_small | - | 0.298505 | 0.428595 | 0.470430 | 0.503871 | 0.426668 | 0.814505 | 0.583334 | 0.569711 | 0.574629 | 0.557848 | 0.162571 | 0.066453 | 0.109049 |
| TokenLite_raw | 0.000000 | 0.283762 | 0.399882 | 0.433943 | 0.461929 | 0.396533 | 0.778823 | 0.575487 | 0.512201 | 0.524238 | 0.498933 | 0.225075 | 0.089098 | 0.193692 |
| TokenLite_raw | 1.000000 | 0.283787 | 0.400568 | 0.434671 | 0.461731 | 0.396973 | 0.781347 | 0.577380 | 0.513350 | 0.519520 | 0.498514 | 0.239213 | 0.091131 | 0.184855 |
| TokenLite_raw | 2.000000 | 0.284177 | 0.400541 | 0.434037 | 0.460437 | 0.396740 | 0.788669 | 0.583512 | 0.509911 | 0.517219 | 0.496633 | 0.227395 | 0.088529 | 0.183829 |
| BaseNormBlend_gamma0.50_derived | 0.000000 | 0.285348 | 0.402245 | 0.436992 | 0.466038 | 0.399197 | 0.803021 | 0.593042 | 0.518337 | 0.530299 | 0.505063 | 0.229909 | 0.089916 | 0.185173 |
| BaseNormBlend_gamma0.50_derived | 1.000000 | 0.285278 | 0.402472 | 0.436809 | 0.464445 | 0.399006 | 0.802304 | 0.593032 | 0.516855 | 0.522902 | 0.502666 | 0.250488 | 0.091271 | 0.189456 |
| BaseNormBlend_gamma0.50_derived | 2.000000 | 0.285891 | 0.403373 | 0.437401 | 0.464806 | 0.399724 | 0.818112 | 0.605164 | 0.515976 | 0.523883 | 0.502908 | 0.235521 | 0.090353 | 0.188078 |

Mean final candidate metrics over seeds: H8 `0.465096`, path `0.399309`, H4 `0.402697`, H6 `0.437067`, H8 norm `0.807812`, radial alpha H8 `0.597080`.

## Root Cause Diagnosis

- Checkpoint selection: not the main cause. Raw TokenLite `best.pt` seeds were consistent; no historical per-epoch raw sweep was available.
- Loss underweighting: partially relevant. Normloss-only fine-tuning raised H8 norm to `0.820565`/`0.828002`, but H8/path slipped just outside the gate.
- Adapter radial shrink: supported. Raw TokenLite H8 norm was `0.778823-0.788669`, and H8 radial alpha was `0.575487-0.583512`; gamma0.5 raised alpha to `0.593042-0.605164`.
- GroupNorm/amplitude effect: plausible from the adapter design, but not isolated by an ablation today.
- Autoregressive compounding: supported by the failed trained BaseNormBlend variant: seed0 H8 jumped to `0.734809` and norm to `1.224505`, showing amplitude correction inside training/rollout can compound if not constrained.

## Diagnostics

| run | H1 | H4 | H6 | H8 | path | H8_norm | radial_alpha_H8 | zero_gap | shuffle_gap | latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A3_small | 0.298505 | 0.428595 | 0.470430 | 0.503871 | 0.426668 | 0.814505 | 0.583334 | 0.162571 | 0.066453 | 0.109049 |
| TokenLite_raw_seed0 | 0.283762 | 0.399882 | 0.433943 | 0.461929 | 0.396533 | 0.778823 | 0.575487 | 0.225075 | 0.089098 | 0.193692 |
| TokenLite_raw_seed1 | 0.283787 | 0.400568 | 0.434671 | 0.461731 | 0.396973 | 0.781347 | 0.577380 | 0.239213 | 0.091131 | 0.184855 |
| TokenLite_raw_seed2 | 0.284177 | 0.400541 | 0.434037 | 0.460437 | 0.396740 | 0.788669 | 0.583512 | 0.227395 | 0.088529 | 0.183829 |
| BlendDiag_seed0_g025 | 0.284399 | 0.400647 | 0.434928 | 0.463318 | 0.397430 | 0.790248 | 0.583974 | 0.227305 | 0.089546 | 0.188107 |
| BlendDiag_seed0_g050 | 0.285348 | 0.402245 | 0.436992 | 0.466038 | 0.399197 | 0.803021 | 0.593042 | 0.229909 | 0.089916 | 0.186414 |
| BlendDiag_seed0_g075 | 0.286607 | 0.404812 | 0.440350 | 0.470385 | 0.401986 | 0.817371 | 0.602796 | 0.233040 | 0.090216 | 0.186954 |
| BlendDiag_seed0_g100 | 0.288177 | 0.408506 | 0.445265 | 0.476729 | 0.405980 | 0.833556 | 0.613351 | 0.236899 | 0.090427 | 0.183600 |
| NormLoss003_seed0 | 0.284534 | 0.407404 | 0.446543 | 0.478660 | 0.405344 | 0.820565 | 0.599956 | 0.235215 | 0.085669 | 0.177277 |
| NormLoss005_seed0 | 0.284651 | 0.407921 | 0.447434 | 0.479904 | 0.405979 | 0.828002 | 0.605490 | 0.236774 | 0.086118 | 0.192387 |
| TrainBlend050_seed0 | 0.291392 | 0.464704 | 0.582559 | 0.734809 | 0.503998 | 1.224505 | 0.892289 | -0.028627 | 0.116853 | 0.178301 |
| BaseNorm050_seed0 | 0.285348 | 0.402245 | 0.436992 | 0.466038 | 0.399197 | 0.803021 | 0.593042 | 0.229909 | 0.089916 | 0.185173 |
| BaseNorm050_seed1 | 0.285278 | 0.402472 | 0.436809 | 0.464445 | 0.399006 | 0.802304 | 0.593032 | 0.250488 | 0.091271 | 0.189456 |
| BaseNorm050_seed2 | 0.285891 | 0.403373 | 0.437401 | 0.464806 | 0.399724 | 0.818112 | 0.605164 | 0.235521 | 0.090353 | 0.188078 |

## Reproducibility

- Local commit at run start: `586bc72548950a44ba36733e86541a3ee57b0a81`
- Local git status before final staging: `M src/recon_latents/models.py
 M tools/recon/eval_dino_latent_backbone_health.py
 M tools/recon/run_awr_wm_actioncond_v1_a3_tokenlite.py
?? configs/recon_dinov2/a3_tokenlite_basenorm_gamma050_lam003.yaml
?? configs/recon_dinov2/a3_tokenlite_normloss_lam003.yaml
?? configs/recon_dinov2/a3_tokenlite_normloss_lam005.yaml`
- Remote `/root/DWM` is not a git repository; code was synchronized with `rsync -az --delete -e 'ssh -o BatchMode=yes -i ~/.ssh/dwm_5090_ed25519 -p 45318' src tools configs requirements.txt requirements-dinov2.txt root@connect.westd.seetacloud.com:/root/DWM/`.
- Git diff saved to `reports/recon_dinov2/today_backbone_tokenlite_normfix/git_diff.patch`.
- `src/recon_latents/models.py` SHA256 after implementation: `ca4a738201e369811426b76e92f20154b740c7301d3b52c3408ad1f1c4b435b2`

## Decision Rationale

`BaseNormBlend_gamma0.50_derived` passes the acceptance gate for all three seeds: H8 <= 0.470, path <= 0.405, H4 <= 0.410, H6 <= 0.445, H8 norm >= 0.800, finite ratio 1.0, and positive zero/shuffle action gaps. It remains clearly better than A3_small on turning, strongest, and high_delta subsets. It is not target-dependent because it uses only the model's own A3 base prediction norm and raw TokenLite output norm at inference. It is not `STRONG_PROMOTE_CANDIDATE` because seed0 H8 is `0.466038`, slightly above the strong threshold of `0.465`. No planner/ranker/CEM/MPC, endpoint loss, DINO re-encoding, or split change was used.
