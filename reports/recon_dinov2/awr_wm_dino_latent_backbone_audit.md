# AWR-WM DINO Latent Backbone Audit

Scope: audit and planning only. No model training, DINO re-encoding, planner/ranker/CEM/MPC work, checkpoint deletion, or core training-behavior changes were performed.

## Executive Summary

- The encoded target is full DINOv2 patch-token structure: `x_norm_patchtokens` from `model.forward_features`, reshaped to `[T,16,16,384]` and stored as `float16` NHWC. It is not cls-token, register-token, compact pooled, projected, compressed, or multi-frame encoded data.
- The canonical dynamics input is `patch_latents[t]` loaded as `[384,16,16]` float32. The canonical H1-H8 target is true future DINO patch latent maps `patch_latents[t+1:t+H+1]`. Current AWR-WM models output absolute future latent maps autoregressively, not only delta latents.
- Training and evaluation use the same latent representation. Latents are not dataset-standardized; NMSE divides by target energy. Actions are normalized from train-split statistics; A0/A3 first build 9D ActionCond-v1 features from raw actions, then normalize.
- For the current target, future DINO latent prediction before planner/ranker integration, `A3_small_residual` is the strongest stable model: H8 NMSE `0.503871`, path NMSE `0.426668`, H8 norm ratio `0.814505`, and all turning/strongest/high-delta subsets beat A0.
- `A0_split` remains the best lightweight baseline. `A2_delta_cos_lam005` is diagnostic: it improves geometry/action sensitivity but misses primary H8/path accuracy. `A3_EHMD_v1` and `A3_CAGE_v1` show endpoint proxy objectives can improve endpoint metrics while hurting latent rollout, so endpoint loss should stay out of dynamics training for now.
- The next rational branch should not be another endpoint-loss variant. The target is full DINO patch-token prediction, so the next backbone should add DINO-compatible patch/token interaction capacity while preserving A3_small as the baseline.

## DINO Encode Output Structure

Dataset: `data/processed/recon_dinov2_vits14_224`. Format `recon_dinov2_npz_v2`, model `dinov2_vits14`, repo/ref `facebookresearch/dinov2:main`, image size `224`, patch size `14`, grid `[16, 16]`, latent dim `384`. Splits: train `64`, val `8`, test `8`.

| field | shape | dtype | semantic meaning | source file/function | normalization | used by which model/loss/metric |
|---|---|---|---|---|---|---|
| `patch_latents` | `[T,16,16,384]` | `float16` | DINOv2 final normalized patch tokens x_norm_patchtokens reshaped to spatial NHWC grid; canonical world-model latent target | `tools/recon/encode_dinov2.py: extract_tokens -> tokens_to_grid -> np.savez` | Input image ImageNet normalization before DINO; DINO forward_features returns x_norm_patchtokens; stored as float16; no dataset-level latent standardization/compression | ReconDinoLatentDataset/CachedLatentWindowDataset as z_t and z_future; all AWR-WM losses and metrics |
| `actions_continuous` | `[T-1,3]` | `float32` | pose-derived transition action [dx_local, dy_local, dyaw] for latent[t] -> latent[t+1] | `src/recon_latents/actions.py: derive_continuous_actions` | raw in shard; train split ActionNormalizer applied in model scripts; A0/A3 build 9D features before normalization | primary dynamics action for E1/A0/A2/A3 training and diagnostics |
| `actions_atomic_onehot` | `[T,5]` | `float32` | one-hot atomic labels; auxiliary metadata, frame aligned | `src/recon_latents/actions.py: one_hot_atomic_labels` | none | optional dataset action_mode only; not main AWR-WM dynamics |
| `action_labels` | `[T]` | `string` | raw atomic labels | `tools/recon/encode_dinov2.py save_payload` | none | audit/metadata |
| `positions` | `[T,2]` | `float32` | raw/global pose positions used to derive continuous actions | `load_recon_trajectories -> save_payload` | none | audit/action derivation provenance |
| `yaw` | `[T]` | `float32` | yaw per frame used to derive local actions | `load_recon_trajectories -> save_payload` | none | audit/action derivation provenance |
| `image_paths` | `[T]` | `string` | source image path strings | `tools/recon/encode_dinov2.py save_payload` | none | traceability only |
| `trajectory_id` | `scalar` | `string` | trajectory identifier | `tools/recon/encode_dinov2.py save_payload` | none | traceability only |
| `cls_latents` | `[T,384] if --include-cls was used; absent in current shard` | `float16 if present` | optional x_norm_clstoken; current dataset did not store it | `tools/recon/encode_dinov2.py extract_tokens when include_cls` | DINO final normalized cls token, but absent here | none in current pipeline |

Canonical latent target: true future `patch_latents[t+1:t+H+1]`, loaded as float32 CHW maps. Canonical input latent: `patch_latents[t]`. Expected model output at H1-H8: absolute future latent maps `z_hat[t+1] ... z_hat[t+8]` on the same DINO patch-token grid.

Representation notes:
- DINO source token: `x_norm_patchtokens`, final normalized patch-token output from DINOv2 `forward_features`.
- Not stored: register tokens, intermediate layer features, compact pooled latent, PCA/projection, or image reconstruction target.
- Spatial structure is preserved as a 16x16 patch grid, but stored NHWC and loaded CHW for PyTorch models.
- `actions_continuous[t]` is aligned to transition `patch_latents[t] -> patch_latents[t+1]`; H8 windows use actions `t:t+8` and targets `t+1:t+9`.
- Metrics and training target use the same absolute latent representation. NMSE normalizes by target energy; cosine is computed over flattened patch maps.

## Current Model Compatibility

| model | latent representation assumption | action conditioning | spatial modeling capacity | temporal/horizon capacity | strengths | likely failure mode | compatibility with DINO output |
|---|---|---|---|---|---|---|---|
| E1_mixed_h4_h8 / ActionAffineWarpResidual | CHW spatial map [B,384,16,16] | 3D normalized local action only | global learned affine grid_sample plus 1x1 FiLM residual; no patch attention | autoregressive one-step repeated to H8; mixed H1/H4/H8 objective | stabilized H8 vs older H4 baseline | retained weak ordered-action endpoint sensitivity and limited patch-token interaction | partial: preserves spatial grid but under-models token interactions |
| A0_split | CHW spatial map [B,384,16,16] from patch-token grid | 3D raw local action for warp branch plus normalized 9D ActionCond-v1 for FiLM residual | affine warp plus 1x1 channel correction; preserves patch grid but no local/attention token mixing | autoregressive H8; explicit step/cumulative action features visible at each rollout step | fixes main action-conditioning geometry weakness, lightweight | H-growth error remains because residual is shallow/channel-local | good lightweight fit but structurally underpowered for full DINO patch tokens |
| A2_delta_cos_lam005 | same as A0 | same as A0 | same as A0 | same rollout plus delta-cosine auxiliary loss | improves geometry/action correlation and reverse/delta gaps | auxiliary delta objective does not add capacity; can trade off H1/path accuracy | diagnostic only; objective helps geometry but not primary patch-latent reconstruction |
| A3_small_residual | CHW spatial map [B,384,16,16] | same split action conditioning as A0 | affine warp plus two depthwise-separable spatial FiLM residual blocks; local patch mixing | autoregressive H8 with original A0 mixed objective | best H1/H8/path/norm/hard-subset latent accuracy among accepted stable models | still local, no global patch-token attention; latency higher | current best fit; uses spatial patch structure but may still under-model long-range DINO token relations |
| A3_mid_hmix | same as A3 with wider/deeper residual | same split features | more residual capacity than A3_small | H-mixed objective, multi-seed phase2 in EHMD report | best H8 endpoint NMSE among A3/EHMD phase2 mean; strong hard subsets | path NMSE and H8 norm ratio worse than historical A3_small; H1 worse | promising but uncertain; capacity may help H8 while hurting norm/path without better regularization |
| A3_EHMD variants | A3-style latent map plus frozen endpoint probe auxiliary | same split features | small/mid residual variants | H-mixed + endpoint/delta variants | endpoint translation/rotation and endpoint correlation improve substantially | endpoint objective pulls latent away from true future DINO representation; H8/path/norm regress | not suitable for current latent reconstruction target |
| A3_CAGE variants | A3-style latent map plus constrained endpoint auxiliary/probes/capacity sweeps | same split features | mid/wider/deeper residual variants | H8 latent objective plus endpoint auxiliary schedules/caps | independent endpoint probe also improves; not just P_train hacking | latent filter fails; norm shrinks; endpoint gradients large and mildly conflicting | not promoted; useful evidence that endpoint proxy is not enough |

## Previous Result Summary

Primary metrics are H8 NMSE, path NMSE, H8 norm ratio, hard-subset stability, and action sensitivity. Endpoint metrics are secondary because endpoint auxiliary losses repeatedly improved endpoint proxies while hurting latent rollout.

| model | H1 NMSE | H8 NMSE | path NMSE | H8 norm | turning | strongest | high_delta | reverse H8/high-geom gap | path reverse gap | endpoint corr | latency ms | params | decision |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| E1_mixed_h4_h8 | 0.308190 | 0.529877 | 0.446100 | 0.806969 | 0.602126 | 0.606533 | 0.591843 | -0.000088 | 0.029095 | -0.062835 | 21.076938 | 93925 | stable predecessor; superseded |
| A0_split | 0.307147 | 0.524185 | 0.442822 | 0.784475 | 0.597268 | 0.592318 | 0.587975 | 0.000816 | 0.031761 | 0.134793 | 22.131354 | 94501 | accepted lightweight baseline |
| A2_delta_cos_lam005 | 0.310118 | 0.523580 | 0.443717 | 0.784764 | 0.601665 | 0.599327 | 0.591675 | 0.001685 | 0.035353 | 0.256240 | 4.206956 | 94501 | diagnostic/conditional; not promoted |
| A1b_mixed_path | 0.307884 | 0.521111 | 0.441444 | 0.787053 | 0.594770 | 0.592211 | 0.585454 | 0.000893 | 0.032135 | 0.121722 | 4.175898 | 94501 | positive ablation; not promoted |
| A3_small_residual | 0.298505 | 0.503871 | 0.426668 | 0.814505 | 0.569711 | 0.574629 | 0.557848 | 0.001092 | 0.041255 | 0.147422 | 6.484532 | 135207 | current strongest stable latent predictor; keep baseline |
| A3_mid_hmix_phase2_mean | 0.324523 | 0.502965 | 0.439477 | 0.801263 | 0.562303 | 0.572289 | 0.553205 | 0.011896 | 0.024739 | 0.383249 | 10.307887 | 243831.000000 | FAIL_HIGH_ACCURACY |
| A3_mid_ehmd_delta001_phase2_mean | 0.346975 | 0.560978 | 0.484129 | 0.832272 | 0.634650 | 0.637910 | 0.632308 | 0.012384 | 0.021231 | 0.461800 | 10.292768 | 243831.000000 | FAIL_HIGH_ACCURACY endpoint/delta representative |
| A3_CAGE_best_endpoint_lam1e-3 | 0.304266 | 0.507329 | 0.433363 | 0.766264 | 0.564670 | 0.572877 | 0.550642 | 0.012072 | 0.031935 | 0.363724 | 10.467351 | 380103 | REJECT_ENDPOINT_REGRESSION |
| A3_CAGE_best_capacity_width2p0 | 0.304314 | 0.506444 | 0.433125 | 0.773041 | 0.564143 | 0.572401 | 0.549889 | 0.011791 | 0.031810 | 0.359469 | 10.225720 | 380103 | REJECT_ENDPOINT_REGRESSION |

Ranked conclusion:
1. Best current latent prediction model: `A3_small_residual`. It is the best match to the current target because it improves H1-H8/path/norm and hard subsets without endpoint-proxy corruption.
2. Best lightweight baseline: `A0_split`. It fixes action-conditioning geometry with only a small parameter increase and remains the clean lightweight reference.
3. Best diagnostic model: `A2_delta_cos_lam005`, because it demonstrates that geometry/action correlation can be improved, but also that loss changes alone do not solve primary patch-latent accuracy.
4. Do not promote: endpoint EHMD/CAGE variants, A1/A1b path-only variants, and old 3x3/action-ablation baselines.
5. Uncertain: `A3_mid_hmix` and capacity-scaling conclusions. A3_mid_hmix has useful H8/hard-subset numbers, but path/norm are worse than historical A3_small. CAGE capacity conclusions are weakened because `A3_small_repro_A0obj` failed to reproduce historical A3_small.

Specific answers:
- Is `A3_small_residual` currently the best match? Yes, for future DINO latent prediction.
- Does `A3_mid_hmix` offer anything useful? Yes, it suggests more capacity can help H8 and hard subsets, but its path/norm/H1 tradeoff and protocol confound mean it should not replace A3_small without a clean reproduction.
- Did CAGE prove endpoint objective conflicts with latent prediction? It gives strong evidence under the current probe/loss design: endpoint metrics improved, including independent P_eval, while H8/path/norm failed. It does not prove all planner-facing heads are bad; it argues they should not be backpropagated into dynamics yet.
- Did CAGE prove capacity scaling invalid? No. That conclusion is weakened by the failed `A3_small_repro_A0obj` reproduction.

## Root-Cause Analysis

### A0 H-growth error
- Evidence: A0 H8 NMSE 0.524 vs H1 0.307; model is affine warp + one 1x1 FiLM residual repeated autoregressively.
- Likely structural cause: action geometry visible, but residual cannot model enough local/global patch-token dynamics; autoregressive errors compound.

### A2 improves geometry but not primary accuracy
- Evidence: A2_lam005 endpoint corr 0.256 vs A0 0.135 and path reverse gap 0.035 vs 0.032, but path NMSE 0.4437 is worse than A0 0.4428 and H1 regresses.
- Likely structural cause: loss changes sensitivity without increasing representational capacity; delta direction can conflict with absolute patch-token target.

### A3_small improves latent prediction
- Evidence: A3_small H8 0.5039/path 0.4267 vs A0 0.5242/0.4428, H8 norm 0.8145 vs 0.7845, hard subsets all improve.
- Likely structural cause: depthwise spatial residual adds local patch mixing over DINO grid while preserving A0 action conditioning and warp prior.

### A3_mid/capacity ambiguity
- Evidence: A3_mid_hmix phase2 H8 0.5030 near A3_small, hard subsets improve, but path 0.4395 and norm 0.8013 are worse than A3_small; CAGE A3_small_repro_A0obj H8 0.5319 failed to reproduce original A3_small.
- Likely structural cause: capacity and protocol/seed/checkpoint conditions are confounded; cannot conclude capacity scaling is invalid.

### Endpoint auxiliary harms latent rollout
- Evidence: EHMD endpoint RMSE drops to ~0.38-0.41 in endpoint variants but H8/path regress to 0.56-0.59/0.48-0.50; CAGE best endpoint improves P_eval but fails latent filter.
- Likely structural cause: endpoint probe target is a low-dimensional proxy; gradients are large and mildly conflict with latent gradients, encouraging latent states that decode pose but no longer match true DINO future features.

### Current family may under-model full patch-token structure
- Evidence: canonical target is 256 patch tokens x 384 dims; A0 uses 1x1 residual and A3_small only local depthwise spatial mixing.
- Likely structural cause: DINO patch tokens contain semantic/spatial relations that may need patch attention, recurrent state, or state-space/global token mixing.

## Literature / Code Solution Map

| direction | reference | problem solved | fit to current data | local code changes | stage | risk | expected gain |
|---|---|---|---|---|---|---|---|
| DINO-WM style patch-token world model | https://arxiv.org/abs/2411.04983 | predict future DINOv2 patch features directly for goal-conditioned planning without image reconstruction | very high; current target is already x_norm_patchtokens grid | medium/new branch: token/patch backbone, action-conditioned transition over [256,384], patch/pos embeddings, H1-H8 loss | before planner/ranker; ideal next backbone | overfit small 80-trajectory dataset; higher compute | better long-range patch interactions and DINO-compatible dynamics |
| Navigation World Models / candidate rollout ranking | https://arxiv.org/abs/2412.03572 | rank/simulate candidate navigation futures using a visual world model | later-stage fit; current dataset too small and current target not video generation | new branch after stronger world model: candidate sampler/ranker, goal features, trajectory scoring | after latent model is stronger | premature ranking can hide dynamics errors | planner-aligned evaluation once dynamics are trustworthy |
| TD-MPC2 style task-oriented latent dynamics | https://arxiv.org/abs/2310.16828 | decoder-free latent dynamics optimized with value/reward/task heads | medium later; we lack reward/value labels now | medium/new branch: add compact projection, value/goal heads, planning objective | after target/task definition | could optimize scoring before latent prediction is reliable | planner-facing sufficiency rather than pure feature reconstruction |
| Dreamer/PlaNet recurrent latent state | https://arxiv.org/abs/2301.04104 | memory and temporal belief state for long-horizon imagination | medium; useful if H-growth error reflects missing temporal state | medium: ConvGRU/RSSM over patch-map or compact state, train H1-H8 prediction | before or alongside stronger backbone | posterior/prior machinery may be heavy for small data | better temporal consistency and error accumulation control |
| JEPA-style predictive representation | https://arxiv.org/abs/2301.08243 | predict representation targets without reconstructing pixels | high conceptually; current setup already predicts embeddings | small/medium: masked patch prediction, predictor head, stop-grad target variants, robust representation loss | before planner/ranker | mask/predictor objectives may dilute exact future latent accuracy | more semantic and less pixel-noise-sensitive latent prediction |
| Slot/object-centric latent dynamics | https://arxiv.org/abs/2006.15055 | bind patch features into object/region slots and model object motion | uncertain; RECON navigation scenes may not have clean moving objects but DINO patches preserve semantic layout | new branch: slot encoder over patch tokens, action-conditioned slot transition, decode/project back to patches for loss | after patch-token audit/visualization | slot collapse or no object structure in data | better compositional scene dynamics if objects/landmarks matter |
| ConvGRU / recurrent patch-map dynamics | local architecture direction | adds hidden temporal state and local spatial recurrence without full transformer | high minimal next step for H-growth error | medium: ConvGRU cell over 16x16 maps with 9D FiLM/action injection; train absolute future patch latents | next branch or branch B-lite | latency and overfit; may still lack global token attention | improved H4-H8 path while preserving patch grid |
| Transformer / sequence attention over patch tokens | DINO-WM-adjacent local direction | global patch-token interactions and action-conditioned token update | very high for full DINO patch-token target | medium/high: flatten 16x16 tokens, add 2D pos embedding, action tokens/FiLM/adapters, residual prediction | most rational ambitious next branch | data size and compute; needs regularization | directly addresses mismatch between full patch-token geometry and local CNN residual |
| Latent diffusion / denoising future latent | https://arxiv.org/html/2505.11528v2 | multimodal future prediction where deterministic NMSE oversmooths | later; current evaluation is deterministic H1-H8 NMSE | new branch: noise schedule in latent space, conditional denoiser, sampling metrics | after deterministic token model baseline | complex, expensive, harder to compare with NMSE | handles multimodal futures if deterministic model saturates |
| Low-rank adapters / hypernetwork action updates | local architecture direction | more expressive action-conditioned channel/token update at small parameter cost | high for incremental A3 continuation | small/medium: action-conditioned low-rank channel mixing or dynamic depthwise kernels in A3 residual | minimal safe continuation | may remain too local | better action sensitivity without full transformer cost |
| Planner-facing projection/goal heads | TD-MPC/NWM-aligned direction | learn scoring features rather than only exact DINO reconstruction | later; no planner/ranker labels yet | medium: frozen dynamics plus goal-distance/value projection heads, ranking data protocol | after next dynamics branch | premature objective can repeat endpoint-proxy conflict | connects world model to downstream trajectory scoring |

Connection to this repo: DINO-WM is the closest conceptual match because it predicts DINOv2 patch features directly for action-conditioned planning. NWM is useful later for navigation-style candidate rollout/ranking but is much larger and video-generative. TD-MPC2/Dreamer motivate planner-facing latent objectives, but adding value/reward/ranking heads before dynamics are strong risks repeating the endpoint-proxy conflict. JEPA-style losses and patch-token transformers are natural because our target is already a predictive embedding grid.

## Ranked Next-Branch Recommendation

### Branch A: A3_tokenlite
- Goal: minimal safe continuation that keeps A3_small baseline and improves DINO compatibility.
- Architecture idea: A3_small + lightweight token/channel adapter: local depthwise block plus low-rank action-conditioned channel mixing or one shallow patch-token attention block.
- Training target: absolute future patch_latents H1-H8 with current NMSE+cosine mixed objective; no endpoint loss.
- Required data audit: patch-token variance/PCA and train/test latent scale check; verify no latent normalization mismatch.
- Success metrics: beat A3_small on H8 NMSE/path NMSE/H8 norm/hard subsets with action gaps positive and latency bounded.
- Why it addresses current failures: adds capacity where A3 helps while avoiding endpoint-proxy conflict.
- Estimated complexity: small-medium.
- Reasons it might fail: may not add enough global token modeling; could overfit small data.

### Branch B: PatchToken Transformer / DINO-WM-lite
- Goal: model the actual 256-token DINO patch grid with global token interactions.
- Architecture idea: flatten [16,16,384] to 256 tokens, add 2D pos embeddings and action tokens/FiLM, shallow transformer or Perceiver-style block, residual absolute latent prediction.
- Training target: true future x_norm_patchtokens grid H1-H8; optional masked patch auxiliary; no endpoint loss.
- Required data audit: token covariance, spatial smoothness, per-patch error heatmaps, data-size/regularization study.
- Success metrics: clear H8/path improvement over A3_small, better hard subsets, stable norm ratio, improved per-patch error maps.
- Why it addresses current failures: directly targets full DINO patch-token structure that A0/A3 only approximate locally.
- Estimated complexity: medium-high.
- Reasons it might fail: 80 trajectories may be too small; latency and overfit.

### Branch C: Planner-facing latent scoring branch
- Goal: prepare ranking once dynamics are reliable.
- Architecture idea: freeze or warm-start best dynamics; add goal-distance/value/ranking projection heads using predicted DINO latents.
- Training target: latent prediction remains primary; ranking/scoring heads trained only when goal/candidate protocol is defined.
- Required data audit: define planner task labels, candidate trajectory generation, goal feature distance validity.
- Success metrics: ranking agreement and planning success, not just endpoint proxy.
- Why it addresses current failures: moves endpoint/goal objectives out of dynamics loss to avoid corrupting latent prediction.
- Estimated complexity: medium.
- Reasons it might fail: premature scoring can hide world-model errors; needs task protocol.

Clear recommendation: keep `A3_small_residual` as the current strongest stable baseline; keep `A0_split` as the lightweight baseline; do not continue endpoint loss inside dynamics training; do not move to planner/ranker training yet. The most rational next model branch is Branch A if the goal is safe local progress, or Branch B if the goal is to better match the actual DINO patch-token structure. Branch C should wait until Branch A/B establishes a stronger predictor or a clean planner/ranker protocol exists.

## Concrete Unresolved Questions

- How much of A3_small error is spatially localized? Need per-patch H1-H8 error heatmaps and token variance/PCA.
- Is A3_mid_hmix genuinely better at H8 under a clean reproduction, or was the result protocol-specific? Need a dedicated A3_mid reproduction with the same data/checkpoint/eval protocol as A3_small.
- Does full patch-token attention beat local depthwise mixing on only 80 trajectories? Need a small DINO-WM-lite/transformer pilot with strict overfit controls.
- Are endpoint/goal features useful if detached from dynamics? Need frozen-dynamics diagnostics or separate ranker head, not dynamics-loss backprop.
- Does the current DINOv2 `main` floating ref create reproducibility risk? Yes for future re-encoding; current stored latents are fixed, but final experiments should pin DINOv2 commit/ref.

## References

- DINO-WM: https://arxiv.org/abs/2411.04983
- Navigation World Models: https://arxiv.org/abs/2412.03572
- TD-MPC2: https://arxiv.org/abs/2310.16828
- DreamerV3: https://arxiv.org/abs/2301.04104
- I-JEPA: https://arxiv.org/abs/2301.08243
- Slot Attention: https://arxiv.org/abs/2006.15055
- LaDi-WM latent diffusion world model direction: https://arxiv.org/html/2505.11528v2
