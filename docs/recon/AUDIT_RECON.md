# RECON Dataset Audit

The local RECON snapshot is trajectory-based. A usable trajectory has:

```text
<trajectory_id>/
  0.jpg
  1.jpg
  ...
  traj_data.pkl
```

`traj_data.pkl` contains:

- `position`: `[T, 2]`
- `yaw`: `[T]`
- `atomic_labels`: length `T`

The repository snapshot has no existing dataset code, dataloader, training
script, config, timestamp file, raw continuous controls, stored image goals, or
official train/val/test split.

The latest local audit found:

- 80 complete trajectories.
- 5049 usable frames.
- JPEG images are `128x128`.
- One incomplete folder is skipped because it has no `traj_data.pkl`:
  `jackal_2019-09-19-14-34-19_12_r03`.

Alignment convention:

- `position[t]`, `yaw[t]`, and `atomic_labels[t]` align with image `t.jpg`.
- Derived continuous action `actions_continuous[t]` is paired with
  `z_t -> z_{t+1}`.

Important limitations:

- There are no raw continuous controls in this snapshot.
- There are no timestamps, so sensor/action synchronization cannot be
  independently verified.
- There are no stored goals; future-frame goals are sampled by the latent
  dataset when requested.
- Splits must be generated at trajectory level to avoid frame leakage.
