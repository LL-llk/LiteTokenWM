# Today Baseline Clean Eval

Clean evaluator: `tools/recon/eval_dino_latent_backbone_health.py`; split `test`; H=8; CUDA RTX 5090. Hard subsets reuse the existing A0/A3 definition: turning=max abs dyaw p75, strongest=max abs dyaw p90, high_delta=median final latent delta.

| model | status | h1_nmse | h4_nmse | h8_nmse | path_nmse | h8_norm_ratio | turning_nmse | strongest_nmse | high_delta_nmse | latency_ms_per_sample | finite_ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| E1_mixed_h4_h8 | ok | 0.308190 | 0.448229 | 0.529876 | 0.446100 | 0.806978 | 0.602130 | 0.606545 | 0.591844 | 0.065638 | 1.000000 |
| A0_split | ok | 0.307147 | 0.444793 | 0.524187 | 0.442823 | 0.784470 | 0.597270 | 0.592322 | 0.587978 | 0.064692 | 1.000000 |
| A3_small_residual | ok | 0.298505 | 0.428595 | 0.503871 | 0.426668 | 0.814505 | 0.569711 | 0.574629 | 0.557848 | 0.107586 | 1.000000 |
| A3_mid_hmix | checkpoint_present_remote_but_not_supported_by_mainline_loader |  |  |  |  |  |  |  |  |  |  |
