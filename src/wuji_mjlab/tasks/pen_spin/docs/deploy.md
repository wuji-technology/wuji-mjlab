# PenSpin · Deploy

[中文版](deploy_zh.md) · [Task home](../README.md) · [Setup](setup.md) · [Train](train.md) · [Deploy](deploy.md)

Run all commands from the **repository root**. Hardware and printable resources are in [Setup](setup.md); training and export are in [Train](train.md).

**Startup order: start camera observations, confirm a valid pen pose, then start the policy. `pen-policy` opens the live mirror by default.** See [Start the camera and policy](#start-the-camera-and-policy) for commands.

## Policy

Download and extract the [v2026.12.25 asset bundle](https://github.com/wuji-technology/wuji-mjlab/releases/download/v2026.12.25/wuji-mjlab-v2026.12.25-assets.zip) (skip if `release-assets/` already holds this release), then copy `pen_spin/checkpoints/` into `src/wuji_mjlab/tasks/pen_spin/data/checkpoints/`, preserving the directory and all companion files as shown below.

```bash
# Option A: GitHub CLI
gh release download v2026.12.25 --repo wuji-technology/wuji-mjlab --pattern 'wuji-mjlab-v2026.12.25-assets.zip'

# Option B: curl (no GitHub login required)
curl -fLO https://github.com/wuji-technology/wuji-mjlab/releases/download/v2026.12.25/wuji-mjlab-v2026.12.25-assets.zip

unzip wuji-mjlab-v2026.12.25-assets.zip
if [ -e release-assets ]; then mv release-assets "release-assets.bak-$(date +%Y%m%d%H%M%S)"; fi
mv -T wuji-mjlab-v2026.12.25-assets release-assets

# Copy checkpoints into the task directory
mkdir -p src/wuji_mjlab/tasks/pen_spin/data
cp -r release-assets/pen_spin/checkpoints src/wuji_mjlab/tasks/pen_spin/data/
```

```text
src/wuji_mjlab/tasks/pen_spin/data/checkpoints/03_continuous_multi_axis/
├── model.pt
├── policy.onnx
├── config.json
└── params/
    ├── actuator_gains.yaml
    ├── agent.yaml
    └── env.yaml
```

Keep these files together and deploy `policy.onnx` with a reference trajectory from `src/wuji_mjlab/tasks/pen_spin/data/rawdata/clips/03_continuous_multi_axis/`, copied from the bundle as described in [Train · Dataset](train.md#dataset). For your own training runs, retain the original `params/` directory separately to reproduce the training configuration.

The runtime loads the control settings and the actuator gains and torque limits from the `config.json` beside the ONNX (`<policy>.onnx.config.json`, or a plain `config.json` in the same directory), so keep it with the model. The control settings are `ctrl_dt` in seconds (0.02, i.e. 50 Hz, for the policy in the bundle), `action_scale`, `action_residual_clip` (a `[low, high]` pair) and `action_ema_alpha`. The gains need `joint_order` and three lists of 20 numbers in that order:

| Key | Unit |
|---|---|
| `kp_nm_per_rad` | N·m/rad |
| `kd_nm_s_per_rad` | N·m·s/rad |
| `torque_limit_nm` | N·m |

A policy without these fields is rejected at load, with a message to use a policy from this release's asset bundle or to train and export your own with this release's code.

## Hardware and environment

Prepare WUJI Hand 2, a 250 mm tagged pen, a wrist AprilTag, a Hikrobot camera and the vendor MVS SDK. The pen has a 178 mm exposed shaft and a 14.9 mm shaft diameter. The hand requires firmware 3.1.0 or later (minimum) on the main controller and the joints, and we recommend upgrading to 3.3.1 (`3.3.0+`) for compatibility with `wuji_sdk` 2026.12.21 and this release's torque limits; see the [upgrade guide](https://docs.wuji.tech/docs/en/wuji-hand-upgrader/latest/upgrade). After connecting, `pen-policy` checks the firmware version and stops with an upgrade hint if it is older than 3.1.0. It then switches the hand to MIT_V2, writes the gains and torque limits from the policy's `config.json`, reads them back and powers the hand only when every value matches. The deployment environment pins `wuji_sdk` 2026.12.21. Install the separate deployment environment:

```bash
pixi install -e pen-spin-deploy
```

Check [camera calibration](../../../../../deploy/pen_spin/config/camera.yaml), [pen tag layout](../../../../../deploy/pen_spin/config/pen_tags.json) and [control settings](../../../../../deploy/pen_spin/config/control.yaml). Camera intrinsics must match the actual device. MVS SDK installation and setup checks are covered in the [hardware setup guide](setup.md).

## Camera placement and observation quality

Establish a camera position that provides stable, continuous pen poses with minimal occlusion and motion blur before running the policy. See the assembly photo and camera preview in the [PenSpin hardware guide](setup.md#5-camera-placement-and-lighting).

1. Keep both tagged pen ends, the full motion envelope and the wrist reference tag in view. Avoid sustained finger/mount occlusion; adjust focus, exposure and lighting to keep moving tags sharp.
2. Prefer an oblique view showing multiple tag faces. A `1 faces / COPLANAR` label indicates single-face coplanar observations; adjusting the viewpoint can improve pose stability.
3. Confirm the wireframe matches the physical pen's position, axis and ends. Check the entire motion for jumps, flips and sustained dropouts.
4. Keep the camera and hand mount fixed after establishing the world frame. If either moves, press `w` in the preview to resample the wrist reference and check alignment again.

## Start the camera and policy

The default deployment uses **two terminals**, both at the repository root. `pen-policy` starts **real-hand control and the live MuJoCo mirror together**, showing measured joints, the camera-observed pen and the reference motion. The mirror renders the WUJI Hand 2 glove model and visualizes the physical run; enabling it does not make deployment simulation-only.

### 1. Start camera observations first and keep them running

```bash
# Terminal 1: start first and keep running throughout deployment
pixi run -e pen-spin-deploy pen-observer --preview
```

Wait for wrist-tag sampling to finish and the world frame to become fixed. Confirm that the pen outline is aligned and poses update continuously before starting the policy. An open camera preview alone does not establish readiness. If observations are unavailable, the policy exits before connecting the hand; restore camera observations, then restart the policy.

### 2. Start policy control with its live mirror

Prepare the ONNX and an NPZ reference trajectory; both paths must point to existing files.

```bash
# Terminal 2: real-hand control + live mirror; the window opens by default
pixi run -e pen-spin-deploy pen-policy \
  --policy src/wuji_mjlab/tasks/pen_spin/data/checkpoints/03_continuous_multi_axis/policy.onnx \
  --motion src/wuji_mjlab/tasks/pen_spin/data/rawdata/clips/03_continuous_multi_axis/clip_001.npz
```

Run only one policy process per hand; stop the previous policy before starting another. The camera observer can remain running.

`--motion` selects one supplied `.npz` trajectory. Use `--hand-sn "<serial>"` to select a device when multiple hands are connected.

`pen-sim` is an optional standalone read-only observer for checking observations before policy startup. Both `pen-policy` and `pen-sim` enable high-quality studio rendering by default (hiding collision geoms and debug coordinate axes). If you hit GPU performance issues on integrated graphics or low-spec machines, or need the debug coordinate axes and collision geoms to troubleshoot calibration alignment, pass `--no-hq-render` to switch back to the raw low-load debug view.

**The control process drives the physical hand: clear its motion area before startup.** It moves slowly toward the initial hand pose, then enters `FROZEN`:

| Input | Effect |
|---|---|
| First Enter | Check pen placement, enter `HOLD` and hold the first frame |
| Second Enter | Enter `POLICY` and advance along the reference trajectory |
| `r` | Open the hand and exit |
| Ctrl+C | Exit the process; not a replacement for a hardware emergency stop |

Use `--hold-last-frame` to hold the final reference after the motion. Additional runtime options are described below.

## Policy contract and runtime options

Use a ready-to-use `.npz` reference trajectory from the release with the PenSpin policy. Runtime control and action settings are read from the policy's `config.json` (see [Policy](#policy)).

The first Enter is refused if the pen was not seen, the sample is too old, its
position differs by over 50 mm, its shaft differs by over 60 degrees, or the
pen is end-for-end.

`--hold-last-frame` keeps the final reference frame, with zero reference
velocity, until `r` or Ctrl+C. `--open-loop` feeds joint state from the clip
for policy inference. `--pen-axis-offset-m d`
shifts the live pen observation by `d` along the pen axis toward A_top.

`--servo-hz` sets the servo rate; it defaults to `timing.servo_hz` in [`control.yaml`](../../../../../deploy/pen_spin/config/control.yaml).

## Pen tag layouts

`deploy/pen_spin/config/pen_tags.json` already contains the layout for the 250 mm pen (178 mm exposed shaft). Use it directly. Check that it loads and print the tag count and total length:

```bash
pixi run -e pen-spin-deploy python - <<'PY'
from lib.pen_pose import PenTagLayout
layout = PenTagLayout("deploy/pen_spin/config/pen_tags.json")
print(f"tags={len(layout)}, length_mm={layout.total_length * 1000:.1f}")
PY
```

Expected output: `tags=18, length_mm=250.0`. Physical dimensions and textures must match the layout.
