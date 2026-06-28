# Environment Audit

Last updated: 2026-06-28

## Git Status

`/Users/linkailiu/Documents/GitHub/DWM` is not currently a Git repository.
Running `git rev-parse --show-toplevel` and `git status --short --branch` from
this directory returns:

```text
fatal: not a git repository (or any of the parent directories): .git
```

Nearby repository search found:

```text
/Users/linkailiu/Documents/GitHub/RRT2W/.git
```

No `.git` directory was found for `DWM`. The safest action is to confirm whether
`DWM` is intended to be a new repository, a copied working directory, or files
that should live inside another repo. Do not run `git init` until that is
confirmed.

## Python Environment

System Python:

```text
/usr/bin/python3
Python 3.9.6
```

Homebrew Python checks:

```text
/opt/homebrew/bin/python3.12: not found
/opt/homebrew/bin/python3: not found
pyenv: not found
```

Current DINOv2 Torch Hub code requires Python 3.10+ because it uses PEP 604
union type syntax such as `float | None`. Python 3.9 is not suitable for this
pipeline.

Install local Python 3.12 before rebuilding `.venv`:

```bash
brew install python@3.12
```

Then recreate the project environment:

```bash
rm -rf .venv
/opt/homebrew/bin/python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements-dinov2.txt
python tools/recon/check_env.py
```

## Dependencies

`requirements.txt` delegates to `requirements-dinov2.txt`.

The DINOv2 requirements are intentionally minimal:

- `torch>=2.2`
- `torchvision>=0.17`
- `numpy>=1.24`
- `pillow>=10`
- `tqdm>=4.66`

Use official stable PyPI macOS arm64 wheels. Do not add `timm`,
`transformers`, or `safetensors` unless the pipeline starts using them.

## DINOv2 Source Policy

The encoder now supports a configurable Torch Hub source:

```bash
--dinov2-repo facebookresearch/dinov2:<commit-or-ref>
```

Default:

```text
facebookresearch/dinov2
```

For reproducible full runs, pass an explicit commit or release ref. The local
Torch Hub cache currently has no `.git` metadata at
`~/.cache/torch/hub/facebookresearch_dinov2_main/.git`, so the cached commit
could not be recovered from this checkout.

Torch Hub behavior:

- DINOv2 code source: `facebookresearch/dinov2`
- Model: `dinov2_vits14`
- Weight cache path:
  `~/.cache/torch/hub/checkpoints/dinov2_vits14_pretrain.pth`
- First run requires internet to download code and weights.

## RECON Audit Result

Known RECON audit numbers:

- Usable trajectories: 80
- Usable frames: 5049
- Continuous transitions: 4969
- Skipped incomplete trajectories: 1
- Transition invariant: `5049 - 80 = 4969`

The skipped trajectory is missing `traj_data.pkl`:

```text
jackal_2019-09-19-14-34-19_12_r03
```

## Smoke-Test Result

The previous real five-trajectory DINOv2 smoke test produced:

- Encoded trajectories: 5
- Encoded frames: 515
- Continuous transitions: 510
- Device: `mps`
- Patch latent shape: `[T, 16, 16, 384]`, float16
- Continuous action shape: `[T-1, 3]`, float32
- Atomic auxiliary shape: `[T, 5]`, float32

Verified invariant:

```text
len(patch_latents) == len(actions_continuous) + 1
```

Action semantics remain:

```text
z_t, a_t, z_{t+1}
a_t = [dx_local, dy_local, dyaw]
```

Atomic labels are auxiliary metadata only.

## Remaining Risks

- `DWM` is not currently version-managed as a Git repository.
- A stable local Python 3.12 installation is missing.
- Full 80-trajectory DINOv2 encoding has not been validated after introducing
  configurable DINOv2 repo/ref support.
- No timestamps are present in RECON, so synchronization cannot be independently
  verified.
- Pose-derived continuous actions are pseudo-actions, not raw robot controls.

## Next Commands

After installing Homebrew Python 3.12:

```bash
rm -rf .venv
/opt/homebrew/bin/python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements-dinov2.txt
python tools/recon/check_env.py
```

Then run full validation with an explicit DINOv2 ref:

```bash
.venv/bin/python tools/recon/audit_recon.py --recon-root data/raw/recon
PYTHONPATH=src .venv/bin/python tools/recon/encode_dinov2.py \
  --recon-root data/raw/recon \
  --output-root data/processed/recon_dinov2_vits14_224 \
  --batch-size 8 \
  --overwrite \
  --dinov2-repo facebookresearch/dinov2:<commit-or-ref>
.venv/bin/python tools/recon/check_dino_latents.py \
  --latent-root data/processed/recon_dinov2_vits14_224
du -sh data/processed/recon_dinov2_vits14_224
```
