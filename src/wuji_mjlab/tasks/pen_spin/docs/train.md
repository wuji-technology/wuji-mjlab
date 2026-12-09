# PenSpin · Train

[中文版](train_zh.md) · [Task home](../README.md) · [Setup](setup.md) · [Train](train.md) · [Deploy](deploy.md)

## Environment

Run all commands from the **repository root**. Training requires Linux x86_64, an NVIDIA GPU and the repository's CUDA 12.8/PyTorch environment. See [project installation](../../../../../README.md) for Pixi setup.

```bash
pixi install
pixi run list-envs
```

Task ID: `WujiHand2_PenSpin`.

PenSpin simulates the WUJI Hand 2 glove model `mjcf/right_with_glove.xml` from the `wuji-hand2-2-description` package. The glove covers collide with PenSpin's contact settings, all vendor contact excludes are kept, and the seven palm covers are merged into one convex hull, as in Reorient.

## Dataset

The motion data for training is in the [v2026.12.8 asset bundle](https://github.com/wuji-technology/wuji-mjlab/releases/download/v2026.12.8/wuji-mjlab-v2026.12.8-assets.zip). Download and extract it, then copy `pen_spin/data/rawdata/clips/` into the task directory:

```bash
# Requires the GitHub CLI (https://cli.github.com) and unzip.
# Skip the next three commands if release-assets/ already holds this release.
gh release download v2026.12.8 --repo wuji-technology/wuji-mjlab --pattern 'wuji-mjlab-v2026.12.8-assets.zip'
unzip wuji-mjlab-v2026.12.8-assets.zip
mv -T wuji-mjlab-v2026.12.8-assets release-assets
mkdir -p src/wuji_mjlab/tasks/pen_spin/data/rawdata
cp -r release-assets/pen_spin/data/rawdata/clips src/wuji_mjlab/tasks/pen_spin/data/rawdata/
```

Training uses the default recipe `data/recipe/03_continuous_multi_axis.json`, already in the repository, which selects continuous multi-axis rotation. The bundle's policy is under `pen_spin/checkpoints/`; see [Deploy](deploy.md) for placement.

```text
src/wuji_mjlab/tasks/pen_spin/data/
├── rawdata/clips/
│   └── 03_continuous_multi_axis/
│       ├── index.json
│       ├── clip_001.npz
│       └── ...
└── recipe/
    └── 03_continuous_multi_axis.json
```

Trajectories are NPZ files with a **0.02 s (50 Hz)** frame interval. Place the dataset's `clips/` directory under `data/rawdata/`, preserving the `index.json` files, NPZ filenames and contents. Training reads the catalog and verifies SHA-256 digests. To keep the clips outside the package, set `env.commands.motion.clips_root=<directory>` to a directory holding `03_continuous_multi_axis/index.json` and its `clip_*.npz` files; a missing path or a failed SHA-256 check stops the run instead of falling back to the package path.

## Train

```bash
pixi run train --task WujiHand2_PenSpin \
  --agent.logger tensorboard --agent.upload-model False \
  agent.run_name="PenSpin"
```

Reduce `env.scene.num_envs` if GPU memory is insufficient.

Disturbances ramp up with training progress. Random object wrenches, fingertip bumps, random joint-target freezes and pen slide and roll noise at reset are off for the first 10% of `agent.max_iterations`, then grow linearly to full strength at 60%. Changing `agent.max_iterations` rescales this schedule. When resuming from a checkpoint, it is computed over the total iterations: the checkpoint's iteration plus `agent.max_iterations`.

Logs and checkpoints are saved under:

```text
logs/rsl_rl/wuji_pen_spin_hand2/<timestamp>_<run_name>/
├── model_*.pt
└── params/
    ├── actuator_gains.yaml
    ├── agent.yaml
    └── env.yaml
```

A checkpoint is saved every 500 iterations by default. Retain the complete run directory. For W&B logging, set both `WANDB_PROJECT` and `WANDB_API_KEY` in your environment, then replace `--agent.logger tensorboard` with `--agent.logger wandb`. Missing or blank values stop training with an error; cached login credentials do not replace them. TensorBoard requires neither variable.

## Play a pretrained or custom policy

The example below uses your own training result; replace `<run>` and the filename with the actual run and checkpoint:

```bash
CHECKPOINT="logs/rsl_rl/wuji_pen_spin_hand2/<run>/model_3999.pt"

pixi run play --task WujiHand2_PenSpin \
  --checkpoint-file "$CHECKPOINT"
```

For your own training runs, point `CHECKPOINT` to a PT file under `logs/rsl_rl/...`.

## Export ONNX

```bash
pixi run export-onnx "$CHECKPOINT"
```

This creates `policy.onnx` and `config.json` beside the checkpoint. Keep the companion configuration and use the exported ONNX for deployment.

The export also writes `joint_order` and the actuator gains and torque limit of the trained model into `config.json`, as `kp_nm_per_rad` (N·m/rad), `kd_nm_s_per_rad` (N·m·s/rad) and `torque_limit_nm` (N·m), each a list of 20 numbers in `joint_order`. They are copied from `params/actuator_gains.yaml`, which training writes from the gains of its simulation model, so a later change to the code's gains does not change an exported policy. The record's `joint_order` must equal the policy's, and the export stops if it does not or if the record is malformed. A run without the record, such as a checkpoint trained before this release, cannot be exported: use a policy from this release's asset bundle, or retrain with this version's code; keep `params/` with the checkpoint. The control settings in `config.json` come from `params/env.yaml`: `ctrl_dt` (`decimation` × `timestep`; 0.02 s, i.e. 50 Hz, for this task), `action_scale`, `action_residual_clip` and `action_ema_alpha`. Deployment reads these settings and the gains from the `config.json` beside the ONNX and rejects a policy without them; keep the file with the model. A policy without them cannot be deployed: use a policy from this release's asset bundle, or train and export your own with this release's code.

Next: use [Deploy](deploy.md) to run the policy on the physical hand.
