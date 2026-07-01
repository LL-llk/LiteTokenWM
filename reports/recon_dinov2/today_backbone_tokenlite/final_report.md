# Today Backbone TokenLite Final Report

Conclusion: **INCONCLUSIVE**. A3_tokenlite is a strong positive accuracy branch across 3 seeds, but it is not promoted today because H8 norm ratio drops materially versus A3_small. Keep A3_small as the accepted stable baseline until the norm tradeoff is fixed or shown harmless by an agreed downstream metric.

## Repo / Data

- Commit at start: `98b850927fbd1c0340de7d517bccaf44fc03e78f`
- Training server: RTX 5090, PyTorch `2.8.0+cu128`, CUDA `12.8`
- Canonical latent: `patch_latents` `[T,16,16,384]` float16 on disk, `[B,384,16,16]` float32 in model.
- Target future: `[B,8,384,16,16]`; raw action: `[B,8,3]`; ActionCond-v1: `[B,8,9]`.
- No DINO re-encoding, planner, ranker, CEM/MPC, endpoint loss, goal scoring, or image reconstruction was run.

## Baseline Clean Eval

| model | status | h1_nmse | h4_nmse | h8_nmse | path_nmse | h8_norm_ratio | turning_nmse | strongest_nmse | high_delta_nmse | latency_ms_per_sample | finite_ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| E1_mixed_h4_h8 | ok | 0.308190 | 0.448229 | 0.529876 | 0.446100 | 0.806978 | 0.602130 | 0.606545 | 0.591844 | 0.065638 | 1.000000 |
| A0_split | ok | 0.307147 | 0.444793 | 0.524187 | 0.442823 | 0.784470 | 0.597270 | 0.592322 | 0.587978 | 0.064692 | 1.000000 |
| A3_small_residual | ok | 0.298505 | 0.428595 | 0.503871 | 0.426668 | 0.814505 | 0.569711 | 0.574629 | 0.557848 | 0.107586 | 1.000000 |
| A3_mid_hmix | checkpoint_present_remote_but_not_supported_by_mainline_loader |  |  |  |  |  |  |  |  |  |  |

A3_small clean eval matches the historical reference closely: H8 `0.503871`, path `0.426668`, H8 norm `0.814505`.

## A3 TokenLite

Architecture: A3_small residual backbone plus a zero-warm-start TokenLite adapter: `1x1 384->128`, two depthwise Conv + GroupNorm + ActionCond-v1 FiLM + channel-MLP blocks, `1x1 128->384`, learnable adapter scale initialized to `0.05`. The affine warp branch still consumes the leading raw 3D local action features; the FiLM/residual branch consumes normalized 9D ActionCond-v1 features.

Loss: `L_H1 + 0.5*mean(H1..H4) + 0.25*mean(H1..H8)`, where step loss is `NMSE + 0.02*cosine + 0.01*norm`. `lambda_delta=0`; no endpoint/ranking/goal loss.

## Three-Seed Results

| model | h1_nmse | h4_nmse | h8_nmse | path_nmse | h8_norm_ratio | turning_nmse | strongest_nmse | high_delta_nmse | zero_gap | shuffle_gap | repeat_gap | noise_gap | latency_ms_per_sample | params |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| E1_mixed_h4_h8 | 0.308190 | 0.448229 | 0.529876 | 0.446100 | 0.806978 | 0.602130 | 0.606545 | 0.591844 | 0.159604 | 0.042831 | 0.058962 | 0.008898 | 0.065638 | 93925.000000 |
| A0_split | 0.307147 | 0.444793 | 0.524187 | 0.442823 | 0.784470 | 0.597270 | 0.592322 | 0.587978 | 0.169972 | 0.046792 | 0.067382 | 0.008714 | 0.064692 | 94501.000000 |
| A3_small_residual | 0.298505 | 0.428595 | 0.503871 | 0.426668 | 0.814505 | 0.569711 | 0.574629 | 0.557848 | 0.162571 | 0.066453 | 0.081063 | 0.011540 | 0.107586 | 135207.000000 |
| A3_tokenlite_seed0 | 0.283762 | 0.399882 | 0.461929 | 0.396533 | 0.778823 | 0.512202 | 0.524239 | 0.498933 | 0.225075 | 0.089098 | 0.102429 | 0.017902 | 0.179778 | 569642.000000 |
| A3_tokenlite_seed1 | 0.283787 | 0.400568 | 0.461731 | 0.396973 | 0.781347 | 0.513350 | 0.519520 | 0.498514 | 0.239214 | 0.091132 | 0.104532 | 0.017265 | 0.181218 | 569642.000000 |
| A3_tokenlite_seed2 | 0.284177 | 0.400541 | 0.460437 | 0.396740 | 0.788669 | 0.509911 | 0.517219 | 0.496633 | 0.227395 | 0.088529 | 0.100057 | 0.016937 | 0.183336 | 569642.000000 |

TokenLite mean over seeds:

- H8 NMSE: `0.461366` (-8.44% vs A3_small)
- Path NMSE: `0.396749` (-7.01% vs A3_small)
- H1 NMSE: `0.283908` (-4.89% vs A3_small)
- H8 norm ratio: `0.782946` (-3.87% vs A3_small)

## Action Ablation / Hard Subsets

True action is better than zero/shuffle/repeat/noise for all three TokenLite seeds. Hard subsets improve strongly versus A3_small under the reused historical subset definitions. This supports real action use and improved hard-case prediction, not only smoother priors.

## Heatmap / Norm Observations

Per-patch heatmaps were saved under `reports/recon_dinov2/today_backbone_tokenlite/heatmaps/`. Numeric summaries:

```json
{
  "health_a3_small_residual": {
    "h8_patch_nmse_mean": 0.5012603998184204,
    "h8_patch_nmse_max": 0.6345018148422241,
    "path_patch_nmse_mean": 0.4248625636100769,
    "h8_norm_ratio_mean": 0.81248939037323,
    "h8_norm_ratio_min": 0.7460497617721558,
    "h8_norm_ratio_max": 1.0329794883728027
  },
  "health_a3_tokenlite_seed0": {
    "h8_patch_nmse_mean": 0.4591817557811737,
    "h8_patch_nmse_max": 0.6066014170646667,
    "path_patch_nmse_mean": 0.39463019371032715,
    "h8_norm_ratio_mean": 0.7770940661430359,
    "h8_norm_ratio_min": 0.7134896516799927,
    "h8_norm_ratio_max": 0.9718641042709351
  }
}
```

No NaN/Inf was observed. The main risk is global norm shrink: TokenLite improves NMSE/path substantially but lowers H8 norm ratio from A3_small `0.814505` to mean `0.782946`.

## Reproduction Notes

- Local MPS training smoke failed first because `aten::grid_sampler_2d_backward` is not implemented on MPS. CPU smoke passed. Full training was therefore run on the remote RTX 5090.
- The remote `/root/DWM` directory is not a git repository; code was rsync'd from local commit `98b850927fbd1c0340de7d517bccaf44fc03e78f` plus the current diff saved in `git_diff.patch`.
- A3_mid_hmix was not clean-evaluated today because it belongs to the archived EHMD/CAGE tree and is not supported by the current mainline loader.

## Go / No-Go

Decision: **INCONCLUSIVE**. TokenLite is a promising backbone branch, but today's promotion gate requires norm not to materially degrade. Since norm ratio drops by 3.87%, do not replace A3_small yet.

Next steps, capped to three:

1. Add a norm-preserving TokenLite variant or tune `lambda_norm` while keeping the same clean evaluator.
2. Re-evaluate TokenLite with any agreed downstream metric only after norm tradeoff is addressed.
3. Keep planner/ranker/CEM/MPC untouched until backbone acceptance is clear.
