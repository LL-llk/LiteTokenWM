# models.py Cleanup Audit

## Current Top-Level Symbols

| type | symbol | line | recommendation | risk |
|---|---|---:|---|---|
| class | `IdentityBaseline` | 10 | move_to_legacy_models | medium |
| class | `NoActionResidualBaseline` | 21 | move_to_legacy_models | medium |
| class | `Conv1x1FiLMResidualBaseline` | 47 | move_to_legacy_models | medium |
| class | `ActionAffineWarpOnly` | 82 | keep | low |
| class | `NoActionWarpResidualControl` | 155 | move_to_legacy_models | medium |
| class | `ActionAffineWarpResidual` | 185 | move_to_legacy_models | medium |
| class | `ActionAffineWarpResidualActionCondV1A0Split` | 262 | keep | low |
| class | `ActionCondV1SpatialResidualBlock` | 356 | keep | low |
| class | `ActionAffineWarpResidualActionCondV1A3Small` | 385 | keep | low |
| class | `ActionCondV1TokenLiteBlock` | 483 | keep | low |
| class | `ActionCondV1TokenLiteAdapter` | 517 | keep | low |
| class | `ActionAffineWarpResidualActionCondV1A3TokenLite` | 559 | keep | low |
| function | `count_parameters` | 702 | keep | low |

## Keep In models.py

- `ActionAffineWarpOnly`: shared warp helper used by A0/A3 and legacy builders.
- `ActionAffineWarpResidualActionCondV1A0Split`: accepted lightweight baseline.
- `ActionAffineWarpResidualActionCondV1A3Small`: stable old high-accuracy baseline.
- `ActionCondV1SpatialResidualBlock`: A3 small residual block.
- `ActionCondV1TokenLiteBlock`, `ActionCondV1TokenLiteAdapter`, `ActionAffineWarpResidualActionCondV1A3TokenLite`: current TokenLite candidate implementation.
- `count_parameters`: evaluator/trainer utility.

## Move To legacy_models.py Candidates

- `IdentityBaseline`: Early baseline/control model at line 10; useful for old reports/checkpoints but not current backbone. Risk: medium; blocked by checkpoint.
- `NoActionResidualBaseline`: Early baseline/control model at line 21; useful for old reports/checkpoints but not current backbone. Risk: medium; blocked by checkpoint.
- `Conv1x1FiLMResidualBaseline`: Early baseline/control model at line 47; useful for old reports/checkpoints but not current backbone. Risk: medium; blocked by checkpoint.
- `NoActionWarpResidualControl`: Early baseline/control model at line 155; useful for old reports/checkpoints but not current backbone. Risk: medium; blocked by checkpoint.
- `ActionAffineWarpResidual`: Early baseline/control model at line 185; useful for old reports/checkpoints but not current backbone. Risk: medium; blocked by checkpoint.

## Findings

No CAGE/EHMD/A1/A1b/A2/A3_mid concrete model classes are currently present in `models.py`. The file is already cleaner than the historical reports imply. Remaining cleanup is mostly early baseline/control classes and old exports in `__init__.py`.

## Compatibility Risk

Old checkpoints and scripts may still import `IdentityBaseline`, `Conv1x1FiLMResidualBaseline`, `NoActionResidualBaseline`, `NoActionWarpResidualControl`, and `ActionAffineWarpResidual`. Move them only with alias/import fallback or a checkpoint migration note.
