# Environment Audit

Last updated: 2026-06-28

## Project Status

`/Users/linkailiu/Documents/GitHub/DWM` is now an independent Git repository.

- Initial pipeline commit: `89f8ffa Initialize RECON DINOv2 latent pipeline`
- Raw data symlink: `data/raw/recon -> ../../recon_data/recon`
- Raw data resolves to: `/Users/linkailiu/Documents/GitHub/DWM/recon_data/recon`
- Generated data, reports, raw data, venvs, caches, and `.npz` shards are ignored by Git.

## Machine And Python

- Machine: Apple M5 Pro
- Architecture: `arm64`
- macOS platform string: `macOS-26.5.1-arm64-arm-64bit`
- Homebrew: `/opt/homebrew/bin/brew`, version 6.0.5
- Python executable: `/Users/linkailiu/Documents/GitHub/DWM/.venv/bin/python`
- Python version: 3.12.13
- Python provider: Homebrew Python at `/opt/homebrew/bin/python3.12`

## Dependencies

Installed in `.venv`:

- torch: 2.12.1
- torchvision: 0.27.1
- numpy: 2.5.0
- pillow/PIL: 12.2.0
- tqdm: 4.68.3

MPS status:

- `torch.backends.mps.is_available()`: true
- `torch.backends.mps.is_built()`: true
- Encoder device used for full validation: `mps`

## DINOv2 Source

Full validation used:

```text
facebookresearch/dinov2:main
```

This is a floating ref. It is acceptable for local validation, but final
reproducible experiments should replace it with a concrete commit hash:

```bash
--dinov2-repo facebookresearch/dinov2:<commit-hash>
```

The local Torch Hub cache at
`~/.cache/torch/hub/facebookresearch_dinov2_main` has no `.git` metadata, so no
cached commit hash was recovered.

Torch Hub behavior:

- Model: `dinov2_vits14`
- Weight cache:
  `~/.cache/torch/hub/checkpoints/dinov2_vits14_pretrain.pth`
- First run requires internet if code or weights are not already cached.
- xFormers warnings appeared and were non-fatal.

## Full RECON Audit

Command:

```bash
.venv/bin/python tools/recon/audit_recon.py --recon-root data/raw/recon
```

Result:

- Usable trajectories: 80
- Usable frames: 5049
- Continuous transitions: 4969
- Transition invariant: `5049 - 80 = 4969`
- Skipped incomplete trajectories: 1
- Skipped trajectory:
  `jackal_2019-09-19-14-34-19_12_r03` missing `traj_data.pkl`
- Seeded trajectory-level splits: train 64, val 8, test 8

## Full DINOv2 Encoding

Command:

```bash
PYTHONPATH=src .venv/bin/python tools/recon/encode_dinov2.py \
  --recon-root data/raw/recon \
  --output-root data/processed/recon_dinov2_vits14_224 \
  --model-name dinov2_vits14 \
  --image-size 224 \
  --batch-size 8 \
  --overwrite \
  --dinov2-repo facebookresearch/dinov2:main
```

Result:

- Encoded trajectories: 80
- Encoded frames: 5049
- Continuous transitions: 4969
- Model: `dinov2_vits14`
- DINOv2 repo/ref: `facebookresearch/dinov2:main`
- Device: `mps`
- Patch grid: `[16, 16]`
- Latent dimension: 384
- Patch latent dtype: float16
- Continuous action dtype: float32
- Output directory: `data/processed/recon_dinov2_vits14_224`
- Output disk size: 953M

## Full Latent Checker

Command:

```bash
.venv/bin/python tools/recon/check_dino_latents.py \
  --latent-root data/processed/recon_dinov2_vits14_224 \
  --history-len 1 \
  --horizon 4
```

Result:

- Checker status: ok
- Valid windows for `history_len=1`, `horizon=4`: 4729
- Atomic label histogram:
  - `go forward`: 3289
  - `turn right`: 615
  - `turn left`: 463
  - `adjust right`: 374
  - `adjust left`: 308
- Goal-distance monotonicity checks: 1253
- Decreasing fraction: 0.8435754189944135

Verified for every shard:

```text
len(patch_latents) == len(actions_continuous) + 1
patch_latents shape is [T, 16, 16, 384]
actions_continuous shape is [T-1, 3]
actions_atomic_onehot shape is [T, 5]
```

The dynamics training tuple remains:

```text
z_t, a_t, z_{t+1}
a_t = [dx_local, dy_local, dyaw]
```

Atomic labels are auxiliary metadata only.

## Remaining Risks

1. No timestamps are present, so sensor/action synchronization cannot be
   independently verified.
2. Continuous actions are pose-derived pseudo-actions, not raw controls.
3. `facebookresearch/dinov2:main` is floating unless replaced by a commit hash.
4. Splits are seeded trajectory-level splits, not official RECON splits.

## Next Command

Inspect the latent dataset loader before model work:

```bash
PYTHONPATH=src .venv/bin/python - <<'PY'
from recon_latents import ReconDinoLatentDataset
ds = ReconDinoLatentDataset(
    "data/processed/recon_dinov2_vits14_224",
    split="train",
    history_len=1,
    horizon=4,
    action_mode="continuous",
)
print(len(ds))
sample = ds[0]
print(sample["z_history"].shape, sample["actions"].shape, sample["z_future"].shape)
PY
```
