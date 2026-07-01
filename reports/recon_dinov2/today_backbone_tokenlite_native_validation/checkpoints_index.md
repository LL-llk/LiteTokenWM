# Checkpoints Index

Primary validation uses `best_by_val_h8.pt`. `best_by_val_gate.pt` is retained but not promoted because it can over-prioritize norm at the cost of H8/path accuracy.

| model | seed | checkpoint | role |
|---|---:|---|---|
| native_radial_lam001 | 0 | checkpoints/recon_awr_wm_actioncond_v1/a3_tokenlite_native_radial_lam001_norm003/seed0/best_by_val_h8.pt | primary eval checkpoint |
| native_radial_lam001 | 0 | checkpoints/recon_awr_wm_actioncond_v1/a3_tokenlite_native_radial_lam001_norm003/seed0/best_by_val_gate.pt | audit checkpoint, not promoted |
| native_radial_lam001 | 0 | checkpoints/recon_awr_wm_actioncond_v1/a3_tokenlite_native_radial_lam001_norm003/seed0/final.pt | final epoch checkpoint |
| native_radial_lam001 | 1 | checkpoints/recon_awr_wm_actioncond_v1/a3_tokenlite_native_radial_lam001_norm003/seed1/best_by_val_h8.pt | primary eval checkpoint |
| native_radial_lam001 | 1 | checkpoints/recon_awr_wm_actioncond_v1/a3_tokenlite_native_radial_lam001_norm003/seed1/best_by_val_gate.pt | audit checkpoint, not promoted |
| native_radial_lam001 | 1 | checkpoints/recon_awr_wm_actioncond_v1/a3_tokenlite_native_radial_lam001_norm003/seed1/final.pt | final epoch checkpoint |
| native_radial_lam001 | 2 | checkpoints/recon_awr_wm_actioncond_v1/a3_tokenlite_native_radial_lam001_norm003/seed2/best_by_val_h8.pt | primary eval checkpoint |
| native_radial_lam001 | 2 | checkpoints/recon_awr_wm_actioncond_v1/a3_tokenlite_native_radial_lam001_norm003/seed2/best_by_val_gate.pt | audit checkpoint, not promoted |
| native_radial_lam001 | 2 | checkpoints/recon_awr_wm_actioncond_v1/a3_tokenlite_native_radial_lam001_norm003/seed2/final.pt | final epoch checkpoint |
