# DINOv2 Latent Pipeline

This pipeline is for offline world-model pretraining diagnostics. It is not a
final robot deployment stack and does not implement reconstruction, diffusion,
video generation, or a dynamics model.

`DWM` is an independent Git repository. The initial pipeline code was committed
as `89f8ffa Initialize RECON DINOv2 latent pipeline`.

## Setup

Use Python 3.10 or newer. Current `facebookresearch/dinov2` Torch Hub code uses
Python 3.10+ union type syntax and fails on Python 3.9.

```bash
pip install -r requirements-dinov2.txt
python tools/recon/check_env.py
```

Optionally verify Torch Hub can load DINOv2:

```bash
python tools/recon/check_env.py --check-dinov2
```

## Data Location

Default commands expect:

```text
data/raw/recon/
```

The current repository also supports the existing local path:

```bash
--recon-root recon_data/recon
```

You can symlink the local data if desired:

```bash
ln -s ../../recon_data/recon data/raw/recon
```

## Audit

```bash
python tools/recon/audit_recon.py --recon-root recon_data/recon
```

This writes `reports/recon_dinov2/audit_summary.json`.

## Encode

```bash
python tools/recon/encode_dinov2.py \
  --recon-root recon_data/recon \
  --output-root data/processed/recon_dinov2_vits14_224 \
  --model-name dinov2_vits14 \
  --dinov2-repo facebookresearch/dinov2 \
  --image-size 224 \
  --batch-size 16
```

The script uses:

```python
torch.hub.load("facebookresearch/dinov2", "dinov2_vits14")
model.forward_features(images)["x_norm_patchtokens"]
```

For reproducible full runs, pin the Torch Hub source with:

```bash
--dinov2-repo facebookresearch/dinov2:<commit-or-ref>
```

The first run requires internet access to download Torch Hub code and weights.
Torch Hub caches code under `~/.cache/torch/hub/` and weights under
`~/.cache/torch/hub/checkpoints/`.

The full validation run used `facebookresearch/dinov2:main`. This is a floating
ref and should be replaced with a concrete commit hash for final experiments.

Preprocessing:

- Convert frame to RGB.
- Resize to `image_size x image_size` with bicubic interpolation.
- `image_size` must be a multiple of patch size 14.
- Normalize with ImageNet/DINOv2 mean/std.

For `dinov2_vits14` at `224x224`, the patch grid is `16x16` with latent
dimension 384.

## Output

```text
data/processed/recon_dinov2_vits14_224/
  metadata.json
  splits.json
  trajectories.jsonl
  shards/
    <trajectory_id>.npz
```

Each shard contains:

- `patch_latents`: `[T, H_patch, W_patch, C]`, float16, NHWC.
- `cls_latents`: optional `[T, C]`, float16.
- `actions_continuous`: `[T-1, 3]`, float32.
- `actions_atomic_onehot`: `[T, num_atomic_labels]`, float32.
- `action_labels`: `[T]`, string.
- `positions`: `[T, 2]`, float32.
- `yaw`: `[T]`, float32.
- `image_paths`: `[T]`, string.
- `trajectory_id`: scalar string.

Continuous actions are derived pseudo-actions:

```text
delta_global = position[t+1] - position[t]
delta_local = R(-yaw[t]) @ delta_global
delta_yaw = wrap_to_pi(yaw[t+1] - yaw[t])
actions_continuous[t] = [dx_local, dy_local, delta_yaw]
```

Atomic labels are auxiliary metadata or optional conditioning. The main dynamics
action for future CEM/MPC-style latent rollouts is `actions_continuous`.

## Dataset

Until this repository has packaging metadata, run from the repo root with:

```bash
export PYTHONPATH="$PWD/src"
```

```python
from recon_latents import ReconDinoLatentDataset

dataset = ReconDinoLatentDataset(
    "data/processed/recon_dinov2_vits14_224",
    split="train",
    history_len=1,
    horizon=4,
    action_mode="continuous",
)
sample = dataset[0]
```

For a horizon `H` starting at timestep `t`:

- `z_history` ends at `z_t`.
- `actions` is `actions[t:t+H]`.
- `z_future` is `z[t+1:t+H+1]`.

Set `action_mode` to `atomic` or `continuous+atomic` only for ablations or
auxiliary-conditioning experiments.

## Check Latents

```bash
python tools/recon/check_dino_latents.py \
  --latent-root data/processed/recon_dinov2_vits14_224 \
  --history-len 1 \
  --horizon 4
```

This writes `reports/recon_dinov2/check_summary.json`.

## Full Validation

Full validation was run on Apple Silicon (`arm64`, Apple M5 Pro) with:

- Python: `/Users/linkailiu/Documents/GitHub/DWM/.venv/bin/python`, 3.12.13
- torch: 2.12.1
- torchvision: 0.27.1
- numpy: 2.5.0
- pillow/PIL: 12.2.0
- tqdm: 4.68.3
- MPS available/built: true/true
- Encoder device: `mps`
- DINOv2 repo/ref: `facebookresearch/dinov2:main`

Full RECON audit:

- Usable trajectories: 80
- Usable frames: 5049
- Continuous transitions: 4969
- Skipped incomplete trajectories: 1
- Split counts: train 64, val 8, test 8

Full encoded latent dataset:

- Encoded trajectories: 80
- Encoded frames: 5049
- Continuous transitions: 4969
- Patch latent shape: `[T, 16, 16, 384]`, float16
- Continuous action shape: `[T-1, 3]`, float32
- Atomic auxiliary shape: `[T, 5]`, float32
- Valid windows for `history_len=1`, `horizon=4`: 4729
- Output disk size: 953M

Every shard satisfied:

```text
len(patch_latents) == len(actions_continuous) + 1
```

Remaining risks:

- No timestamps are present, so sensor/action synchronization cannot be
  independently verified.
- Continuous actions are pose-derived pseudo-actions, not raw controls.
- `facebookresearch/dinov2:main` is floating unless replaced by a commit hash.
- Splits are seeded trajectory-level splits, not official RECON splits.

## Comprehensive DINOv2 Latent Audit

Run:

```bash
PYTHONPATH=src .venv/bin/python tools/recon/audit_dino_latents_comprehensive.py \
  --latent-root data/processed/recon_dinov2_vits14_224 \
  --output-root reports/recon_dinov2/comprehensive_audit \
  --max-probe-epochs 20 \
  --device auto
```

The audit checks:

- shard integrity, dtypes, shapes, NaN/Inf status, and action/frame alignment
- global feature statistics, patch norms, channel summaries, and latent outliers
- temporal smoothness for gaps `{1, 2, 4, 8, 16}`
- continuous action distributions and large outliers
- atomic label distributions and action statistics by label
- action-latent alignment for offsets `{-1, 0, +1}`
- tiny diagnostic action probes, not world-model training
- goal-distance monotonicity and latent-vs-pose distance correlation
- cross-split nearest neighbors for possible split leakage
- patch spatial norm/residual maps for CNN-style future models
- training window counts and estimated batch tensor memory
- reproducibility metadata and command-line arguments

Why action-latent alignment matters:

The future transition model will consume `z_t, a_t` to predict `z_{t+1}`. The
audit compares `z_{t+1} - z_t` against actions at offsets `-1`, `0`, and `+1`.
The full audit found offset `0` to be the best-looking offset by simple
correlation, supporting the current convention:

```text
actions_continuous[t] -> patch_latents[t] to patch_latents[t+1]
```

Why goal-distance reliability matters:

Future planning will score predicted latents against goal latents. The audit
samples real future goals and checks whether latent distance tends to decrease
as the trajectory approaches the goal. This is not a planner yet; it is a sanity
check that DINOv2 latent distance contains usable progress-to-goal signal.

Why patch spatial structure matters:

Patch latents are stored as `[T, 16, 16, 384]` so CNN+FiLM and ConvGRU models
can use local spatial structure. The comprehensive audit computes average patch
norm maps, temporal residual maps, residual maps by atomic label, high/low turn
maps, and center-vs-border statistics.

Metrics to inspect before training the next baseline:

- integrity errors must be zero
- every shard must satisfy `len(patch_latents) == len(actions_continuous) + 1`
- offset `0` should remain the most plausible action-latent alignment
- cross-split nearest-neighbor distances should not reveal obvious duplicates
- goal-distance curves should decrease on average for short horizons
- training window counts should support the intended `K/H` setting
- action outliers should be understood before fitting dynamics

Latest comprehensive audit outputs:

```text
reports/recon_dinov2/comprehensive_audit/
  comprehensive_audit_summary.json
  comprehensive_audit_report.md
  figures/
  outliers/
  tables/
```
