# Checkpoint Compatibility Report

## Local checkpoint index

- `checkpoints/recon_awr_wm_actioncond_v1/a0_split/best.pt`: requires `ActionAffineWarpResidualActionCondV1A0Split`.
- `checkpoints/recon_awr_wm_actioncond_v1/a3_tokenlite_dwconv_mlp_dim128_b2/seed*/best.pt`: requires `ActionAffineWarpResidualActionCondV1A3TokenLite` and ActionCond-v1 normalizer state.
- `checkpoints/recon_awr_wm_actioncond_v1/a3_tokenlite_basenorm_gamma050_derived/seed*/best.pt`: TokenLite-derived/calibrated checkpoint tree.

## Missing/remote historical checkpoint trees

Reports reference A1/A1b/A2/CAGE/EHMD checkpoint trees, but those are not present in the local live `checkpoints/recon_awr_wm_actioncond_v1/` index scanned in this pass. If copied back from remote/archive, do not delete them without confirming their class loader.

## Cleanup implication

Moving early baseline classes out of `models.py` is safe only if legacy scripts are updated to import from `legacy_models.py` or `models.py` keeps compatibility aliases. Current A0/A3Small/TokenLite classes must remain import-stable.
