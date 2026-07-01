# Proposed models.py Target Layout

1. Imports and constants.
2. Shared utilities:
   - `count_parameters`
   - small initialization helpers if added later
3. Warp helper:
   - `ActionAffineWarpOnly`
4. ActionCond-v1 core:
   - `ActionAffineWarpResidualActionCondV1A0Split`
   - `ActionCondV1SpatialResidualBlock`
   - `ActionAffineWarpResidualActionCondV1A3Small`
5. TokenLite core:
   - `ActionCondV1TokenLiteBlock`
   - `ActionCondV1TokenLiteAdapter`
   - `ActionAffineWarpResidualActionCondV1A3TokenLite`
6. Compatibility aliases only if required, pointing to `legacy_models.py`.

Do not keep one-off endpoint/CAGE/EHMD/A1/A2/A3_mid classes in this file if they reappear; isolate them under `legacy_models.py` or `experiments/`.
