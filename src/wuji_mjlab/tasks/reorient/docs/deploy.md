# Cube Reorientation · Deploy

[中文版](deploy_zh.md) · [Task home](../README.md) · [Setup](setup.md) · [Train](train.md) · [Deploy](deploy.md)

Run all commands from the **repository root**. Hardware and printable resources are in [Setup](setup.md); training and export are in [Train](train.md).

**Startup order: start camera observations, confirm a valid cube pose, then start the policy. The optional visual mirror runs as a separate process.** See [Start the camera and policy](#start-the-camera-and-policy) for commands.

## Checkpoint Releases

| Policy | Download | Bundle directory |
|---|---|---|
| WUJI Hand 1 · Reorient | [Asset bundle](https://github.com/wuji-technology/wuji-mjlab/releases/download/v2026.12.25/wuji-mjlab-v2026.12.25-assets.zip) | `reorient/checkpoints/hand1/` |
| WUJI Hand 2 · Reorient | [Asset bundle](https://github.com/wuji-technology/wuji-mjlab/releases/download/v2026.12.25/wuji-mjlab-v2026.12.25-assets.zip) | `reorient/checkpoints/hand2/` |

Policy inference uses **numpy + onnxruntime**, with no torch/mjlab imports.
GRU deployment additionally uses MuJoCo CPU forward kinematics to detect
cage-drop reset events; it does not step a simulation or open a viewer.
One deploy tree supports **both** WUJI Hand generations via `--gen {1,2}`:

| | gen1 (`wuji_hand`) | gen2 (glove model) |
|---|---|---|
| Driver | `wujihandpy` | `wuji_sdk` |

Gen2 rendering and model validation use the published glove MJCF
`mjcf/right_with_glove.xml` from the PyPI package
[wuji-hand2-2-description](https://pypi.org/project/wuji-hand2-2-description/2026.12.21/),
which PenSpin loads too. New Hand 2 exports must come from the 50 Hz glove task; see
[Export ONNX](train.md#export-onnx).

Policy weights are distributed separately from the source repository in the asset bundle: [`wuji-mjlab` release `v2026.12.25`](https://github.com/wuji-technology/wuji-mjlab/releases/tag/v2026.12.25).

**WUJI Hand 2 deployment drives the hand in MIT_V2 and reads its gains and torque limits from the policy `config.json`.** A WUJI Hand 2 policy without them is rejected; use a policy from this release's asset bundle, or train and export your own with this release's code.

**`--gen 1` needs the published gen1 policy — it is not committed here; see
[Policies](#policies-not-tracked-in-git).**

## Architecture: 3 ZMQ processes

```
Terminal 1 (vision):     cube_world_observer.py  --preview
                          camera -> AprilTag/ArUco PnP -> cube pose
                          publishes on ZMQ:5555 (default)

Terminal 2 (play-real):  run_policy.py --gen N --hand H
                          cube pose (default 5555) -> obs[69*history_len] -> ONNX -> action[20]
                          -> interpolated joint targets -> hand driver
                          publishes goal quat on ZMQ:5556 (default), joints on
                          ZMQ:5557 (default)

Terminal 3 (optional):   render_viewer.py --gen N --hand H
                          subscribes to defaults 5555 (cube), 5556 (goal),
                          5557 (joints)
                          animates a passive MuJoCo scene — visualization only,
                          no policy/hardware in this process
```

The actual ports are read uniformly by all three processes from the `zmq`
section of `config/control.yaml`.

Terminal 3 is optional and purely a visual mirror; the closed loop is
terminals 1 + 2 (camera -> policy -> hand).

`fast_roi` in `config/camera.yaml` and `goal.timeout_s` in
`config/control.yaml` are defaults; adjust them for your rig, selecting
`fast_roi` with the vision program's interactive selector (see
[camera mounting](setup.md#52-camera-mounting)). `play-real` reads control
settings, not camera files; it consumes the observer's
already calibrated tag-frame pose.

## Install

Single pixi environment, `reorient-deploy` (covers both generations):

```bash
pixi install -e reorient-deploy
```

The environment has a host glibc floor, and one dependency is not on PyPI at all:

- **glibc ≥ 2.34** on the host (e.g. Ubuntu 22.04+): pinned by the workspace
  platform constraint in `pixi.toml`.
- **Hikvision MVS camera SDK** (`MvImport`) is a vendor install, not on PyPI.
  Install it from https://www.hikrobotics.com. Only needed for
  `cube_world_observer.py` / `camera_calibrate.py` (the camera
  path) — `play-real -- --mock` doesn't need it.

Per-generation prerequisites:

- **WUJI Hand 2** requires firmware **3.1.0 or later** (minimum) on the main
  controller and the joints, and we recommend upgrading to **3.3.1** (`3.3.0+`)
  to match `wuji_sdk` 2026.12.21 (pinned by the `reorient-deploy` environment)
  and this release's firmware torque limits. Firmware older than 3.1.0 is
  refused at connect time; upgrade it by following the
  [WUJI Hand Upgrader guide](https://docs.wuji.tech/docs/en/wuji-hand-upgrader/latest/upgrade).
- **WUJI Hand 1** reads its model from the `wuji-description` submodule, which
  is not fetched by default. Before any `--gen 1` run, including the
  [smoke test](#end-to-end-smoke-test-wuji-hand-1), run
  `git submodule update --init src/wuji_mjlab/assets/robots/wuji-description`.

## Start the camera and policy

The policy/hand scripts take `--gen {1,2}` (default 2)
and `--hand right`. The camera observer (`vision`) is gen-agnostic (no `--gen`).

Download and extract the [Asset bundle](https://github.com/wuji-technology/wuji-mjlab/releases/download/v2026.12.25/wuji-mjlab-v2026.12.25-assets.zip). Keep each generation's `policy.onnx` and `config.json` together in its own directory; do not mix generations. Skip the download if you already extracted this release's bundle during setup.

```bash
# Option A: GitHub CLI
gh release download v2026.12.25 --repo wuji-technology/wuji-mjlab --pattern 'wuji-mjlab-v2026.12.25-assets.zip'

# Option B: curl (no GitHub login required)
curl -fLO https://github.com/wuji-technology/wuji-mjlab/releases/download/v2026.12.25/wuji-mjlab-v2026.12.25-assets.zip

unzip wuji-mjlab-v2026.12.25-assets.zip
if [ -e release-assets ]; then mv release-assets "release-assets.bak-$(date +%Y%m%d%H%M%S)"; fi
mv -T wuji-mjlab-v2026.12.25-assets release-assets
```

### 1. Start camera observations

```bash
pixi run -e reorient-deploy vision

# use a custom cube tag configuration
pixi run -e reorient-deploy vision -- --cube path/to/cube_tags.json

```

### 2. Start policy control

WUJI Hand 2 runs only in the `wuji_sdk` MIT_V2 control mode; it requires
firmware 3.1.0 or later (minimum) and recommends upgrading to 3.3.1 (`3.3.0+`)
on the main controller and the joints (see [Install](#install) for the upgrade
guide). After connecting, `play-real`
checks the firmware version and stops with an upgrade hint if it is older than
3.1.0. It then switches the hand to MIT_V2, writes per-joint stiffness,
damping and torque limits, reads every value back and powers the hand only when
all of them match.

The values come from the `config.json` next to the ONNX policy
(`<name>.onnx.config.json`, or a plain `config.json` in the same directory).
Each key is a list of 20 numbers in the order of that file's `joint_order`:

| Key | Unit |
|---|---|
| `kp_nm_per_rad` | N·m/rad |
| `kd_nm_s_per_rad` | N·m·s/rad |
| `torque_limit_nm` | N·m |

A policy that lacks any of the three keys is rejected before the driver is
created, with a message to use a policy from this release's asset bundle or to
train and export your own with this release's code. `--verbose`
prints the per-joint stiffness, damping and torque limit. `--effort-limit` (in
A) applies to WUJI Hand 1 only; passing it with `--gen 2` is an error.

```bash
pixi run -e reorient-deploy play-real -- --gen 2 --hand right \
  --ckpt release-assets/reorient/checkpoints/hand2/policy.onnx
# or, no hardware (still subscribes to live vision on ZMQ:5555):
pixi run -e reorient-deploy play-real -- --gen 2 --hand right --mock \
  --ckpt release-assets/reorient/checkpoints/hand2/policy.onnx
# or, camera-free and hardware-free pipeline smoke check:
pixi run -e reorient-deploy play-real -- --gen 2 --hand right --mock --mock-cube \
  --ckpt release-assets/reorient/checkpoints/hand2/policy.onnx
```

`--mock-cube` is only allowed together with `--mock` (passing it without `--mock` is rejected so synthetic poses can never drive real hardware). It synthesizes a slowly rotating cube pose in the wrist-tag frame inside the palm cage, feeds it into `ObsAssembler`, and publishes it over ZMQ so the full observation, ONNX inference, and ZMQ bridge can be verified without a camera or hand.

Each run saves a per-tick log (observation, action, target, encoders, cube pose,
goal) on exit and prints its path at startup:
`/tmp/wuji-reorient-deploy/<YYYYMMDD>/<YYYYMMDD-HHMMSS>_<sn>_<hand>_<run>-<sha256 prefix>.npz`.
`<sn>` is the hand's serial number (`mock` with `--mock`, `auto` when the hand is
auto-connected), `<run>` is the directory that holds `policy.onnx`, and `<sha256 prefix>`
is the first 8 hex digits of its SHA-256. `WUJI_REORIENT_LOG_DIR` replaces
`/tmp/wuji-reorient-deploy`, `--log-npz PATH.npz` picks the file, and `--no-log`
records nothing. A log is never overwritten: if the name is taken, `-2`, `-3`, …
is appended (for a taken `--log-npz` path, `-YYYYMMDD-HHMMSS`).

### 3. Optional visual mirror

```bash
pixi run -e reorient-deploy render -- --gen 2 --hand right
```

The mirror enables high-quality studio rendering by default (hiding debug
coordinate frames and collision geoms). If you hit GPU performance issues on
integrated graphics or low-spec machines, or need the debug coordinate axes and
collision geoms to troubleshoot calibration alignment, pass `--no-hq-render` to
switch back to the raw low-load debug view.

### Additional tools

```bash
# home the hand (smooth ramp to the cage home pose)
# (--ckpt defaults to deploy/reorient/policies/policy_hand{gen}_{hand}.onnx; for
# WUJI Hand 2 the holding gains and torque limits come from that policy's config.json;
# do NOT pass --ckpt for WUJI Hand 1 (--gen 1), or it will raise an error)
pixi run -e reorient-deploy home -- --gen 2 --hand right --ckpt release-assets/reorient/checkpoints/hand2/policy.onnx

# offline preflight: deps, SDKs, policy IO; WUJI Hand 2 also checks the three gain fields
# (--ckpt is required — it validates the exact ONNX you'll deploy; check never connects to the hand)
pixi run -e reorient-deploy check -- --gen 2 --hand right --ckpt release-assets/reorient/checkpoints/hand2/policy.onnx
```

Additional tools under `tools/`: `camera_calibrate.py` /
`view_release_cube.py` (camera intrinsics calibration and printable-cube mesh
preview; both need a display, and `camera_calibrate.py` additionally needs
the MVS SDK and a connected camera).

## Policies (not tracked in git)

For checkpoint export, see [Export ONNX](train.md#export-onnx).

For WUJI Hand 2, the `config.json` must also carry the three gain fields
`kp_nm_per_rad`, `kd_nm_s_per_rad` and `torque_limit_nm` (see
[Start policy control](#2-start-policy-control)); `play-real`, `home` and
`check` reject a Hand 2 policy without them.

`run_policy.py` resolves the default
checkpoint path as `policies/policy_hand{gen}_{hand}.onnx` and reads the config
sidecar from beside it (`<name>.onnx.config.json`, or a plain `config.json` in
the same dir). So either drop the exported `.onnx` + config into
`deploy/reorient/policies/`, or point `--ckpt` at any directory that already
holds both — e.g. a training run's log dir:

```bash
pixi run -e reorient-deploy play-real -- --gen 2 --hand right \
    --ckpt "logs/rsl_rl/wuji_reorient_hand2/<run>/policy.onnx"
```

The bundle includes the WUJI Hand 1 policy with identity metadata already embedded; no stamping step is required. Keep the camera observer running and select the WUJI Hand 1 model:

```bash
pixi run -e reorient-deploy play-real -- --gen 1 --hand right \
    --ckpt release-assets/reorient/checkpoints/hand1/policy.onnx
```

### GRU protocol: carry memory across goals, reset at episode boundaries

Keep the exported configuration beside its ONNX model. MLP configurations
omit `recurrent` and retain their single-input/single-output graph.
Actor-only GRU configurations include this exact dictionary:

```json
{
  "history_len": 1,
  "episode_length_s": 50.0,
  "recurrent": {
    "rnn_type": "gru",
    "hidden_size": 256,
    "num_layers": 1,
    "input_name": "h_in",
    "output_name": "h_out"
  }
}
```

This is the recurrent portion of the sidecar, not a replacement for its
identity and control settings. Positive integer `hidden_size` and
`num_layers` are supported; recurrent types other than GRU are rejected.

| Tensor | Direction | Shape for the configuration above | Type |
|---|---|---|---|
| `obs` | input | `[1, 69]` | float32 |
| `h_in` | input | `[1, 1, 256]` | float32 |
| `actions` | output | `[1, 20]` | float32 |
| `h_out` | output | `[1, 1, 256]` | float32 |

In general, hidden shape is `[num_layers, 1, hidden_size]` and observation
width is `69 * history_len`. The runtime validates every recurrent graph
input/output name, type and shape before controlling the hand. The offline
`check -- --ckpt ...` command reports the configured history, actual graph
IO, recurrent type, layers, size, and `h_in->h_out` mapping; it never connects
to hardware.

Each [ONNXPolicy](../../../../../deploy/reorient/wuji_reorient_deploy/onnx_policy.py)
instance owns a zero-initialized float32 hidden state. Every call feeds the
previous `h_out` as `h_in`. `policy.reset()` clears that state and is a no-op
for MLP policies. Returned actions remain float64 for both policy types.

The [control loop](../../../../../deploy/reorient/scripts/run_policy.py)
applies these boundaries:

| Event | Hidden state | Existing control behavior |
|---|---|---|
| Start after `driver.home()`; manual restart | zero; restart episode step count | Start a new control run |
| Ctrl+C / manual interruption and re-home | zero before re-home | Home, disable and exit |
| Tracking stale beyond `--cube-timeout`, or never received | zero | Stop and disable; no automatic resume |
| Temporary held pose within the age limit | carry and advance every control tick | Continue with the latest accepted pose |
| Goal success, post-goal rest, or ordinary goal switch | carry | Only the goal changes |
| Per-goal timeout | carry | Only the goal changes; no scene reset |
| Training episode duration reached (`episode_length_s`) | zero; restart episode step count | No physical home or goal change |
| Cage-drop counter at/above its threshold | zero and restart episode step count before each inference while above threshold | No new homing, re-grasp, or driver action |
| Fault, exception, or any other exit after policy loading | zero in `finally` | Disable an opened driver |

The cage is a palm-frame axis-aligned box around the current palm and
finger link1–link4 body origins, computed from measured encoders with the
repository's robot model. The tracked cube center is transformed from the
wrist-tag frame into that same palm frame. Bounds use a 0.01 m margin,
except the positive palm-normal bound uses 0.03 m. The counter increases by
1 outside the box and decreases by 0.5 inside it, clamped to zero and a
generation-specific cap. Hand2 uses palm axis Y, threshold 25 and cap 37.5;
Hand1 uses palm axis X, threshold 10 and cap 15. These match the current
[cage computation](../mdp/cage.py),
[body selection](../reorient_terms.py), and
[Hand2 overrides](../config/wuji_hand2/env_cfgs.py); they are not a world-Z
drop heuristic. This detection runs only for recurrent policies. It depends
on calibrated tag poses and the nominal robot kinematics, and does not
automatically recover a dropped cube.

Recurrent control requires a positive finite `episode_length_s` from the
training configuration; a missing/invalid value is rejected. The exported
Hand2 run uses 50.0 s. The runner counts control ticks and resets hidden
before the next inference after `ceil(episode_length_s / ctrl_dt)` steps.
This timer is independent of per-goal timeouts and restarts on home or
cage-drop resets.

Training clears recurrent state on episode termination, not on successful
goal changes. Deployment's per-goal timeout only changes the goal, whereas
the existing simulation evaluation timeout resets the scene and therefore
clears hidden state. An external caller that resets an episode/scene must
also call `policy.reset()`; a goal-only change must not.

For hardware assembly and calibration, see [Setup](setup.md). For the WUJI Hand 1 end-to-end checks, continue with the [smoke test below](#end-to-end-smoke-test-wuji-hand-1).

## End-to-end smoke test (WUJI Hand 1)

You now have a calibrated rig. Walk these five checkpoints in order; if
any fails, jump back to the indicated section before continuing.

WUJI Hand 1 reads its model from the `wuji-description` submodule, which is not
fetched by default. Run
`git submodule update --init src/wuji_mjlab/assets/robots/wuji-description`
once before starting.

### 1. Home the hand

`pixi run -e reorient-deploy home -- --gen 1 --hand right` — smooth ramp. It
prints `[home_check] gen=1 hand=right effort=0.5A — homing to default pose…`,
then `[home_check] holding at default pose. Ctrl+C to disable & exit.` The
script holds the default pose until Ctrl+C; visually confirm all 20 joints
are within ±2° of home. Finger stutter or hard stop → unplug and re-plug
the Hand's USB cable, then re-try.

### 2. Start the cube observer

`pixi run -e reorient-deploy vision`. Expected: OpenCV preview appears; yellow
"World Sampling: N/100" bar fills as the wrist tag stays in view; label
flips to green "WORLD FIXED" once 100 samples averaged; cube axes
overlay holds steady on a static cube.

### 3. Verify ZMQ pose stream

In a second terminal (with `vision` running), confirm cube poses are
publishing on port **5555** (`control.yaml::zmq.cube_port`):

```bash
pixi run -e reorient-deploy python - <<'EOF'
import json, zmq
sock = zmq.Context().socket(zmq.SUB)
sock.connect("tcp://localhost:5555")
sock.subscribe(b"")
sock.setsockopt(zmq.RCVTIMEO, 5000)  # fail after 5s instead of blocking forever
try:
    for _ in range(3):
        msg = json.loads(sock.recv_string())
        p = msg["cube1"]["position"]
        print(f"frame={msg['frame']:5d}  pos=({p['x']:+.3f},{p['y']:+.3f},{p['z']:+.3f})")
except zmq.Again:
    print("no pose received in 5s — is `vision` running and publishing on port 5555?")
EOF
```

You should see three fresh frame numbers and stable positions.

### 4. Visual cube-pose check

With `vision` still running:

```bash
pixi run -e reorient-deploy python deploy/reorient/scripts/render_viewer.py --gen 1 --hand right
```

Opens a MuJoCo passive viewer of the digital twin, subscribing to the
`vision` cube-pose stream (ZMQ:5555) and, if `play-real` is also
running, the live joint stream (ZMQ:5557); otherwise the hand sits at
its default pose. The cube renders at the observer's pose estimate; you
can move the physical cube freely and watch the rendered cube follow.

What this catches that the [ZMQ pose-stream check](#3-verify-zmq-pose-stream) doesn't:

- **Axis mismatches** — rotate the physical cube around one face axis
  and confirm the rendered cube rotates around the same axis (pass
  `--no-hq-render` if you want the debug coordinate axes shown). A
  mirrored or 90°-off rotation means `cube_tags.json::face_rotations`
  is wrong, or a tag was glued in the wrong orientation.
- **Position offset** — place the cube centered on the palm; the
  rendered cube should sit on the palm geom. A > 2 cm offset usually
  means [hand mounting](setup.md#51-hand-mounting) or
  [camera intrinsics](setup.md#6-camera-intrinsics-calibration) are off.
- **Pose lag or jitter** beyond what the
  [pose-estimation filter settings](setup.md#7-pose-estimation-troubleshooting) explain.

Press Ctrl+C or close the viewer to exit.

### 5. Run the closed-loop policy

The bundled WUJI Hand 1 model already contains identity metadata. Run it with its companion configuration:

```bash
pixi run -e reorient-deploy play-real -- --gen 1 --hand right \
    --ckpt release-assets/reorient/checkpoints/hand1/policy.onnx
```

Expected: the ONNX policy loads and prints its sidecar config; the hand
homes via `driver.home()`. On real hardware (without `--mock`), press
ENTER at the safety prompt before the policy takes control. The optional
mirror viewer is the separate `render_viewer.py` process from the
[visual cube-pose check](#4-visual-cube-pose-check); `play-real` does not open a viewer.

If the policy diverges immediately, see the [troubleshooting matrix](#troubleshooting-matrix).

### Troubleshooting matrix

| Symptom | Likely cause | Fix |
|---|---|---|
| Camera fails to open | MVS SDK not installed / `MVS_PYTHON_PATH` unset | Re-do [SDK installation](setup.md#22-hikvision-mvs-sdk); rerun the import smoke test |
| Wrist AprilTag never detected | Lighting / wrong tag family / wrong ID / wrong size | Confirm AprilTag36h11, ID 0, and tag size 50.4 mm; raise lighting |
| `World Sampling` bar never fills | Wrist tag small/blurry | Re-position so the wrist tag is ≥ 80 px wide; refocus |
| Cube observer drops cube frequently | Reprojection-error gate firing | Re-do [intrinsics calibration](setup.md#6-camera-intrinsics-calibration); verify `cube_tags.json` face mapping with the [visual cube-pose check](#4-visual-cube-pose-check) |
| Policy diverges on first step | Tag orientation mismatch found by the [visual cube-pose check](#4-visual-cube-pose-check) | Fix `cube_tags.json::face_rotations` or re-stick the offending face tag |
| Hand judders during rollout | Control-path tuning | `ctrl_dt` comes only from the ONNX sidecar; verify it and `control.yaml::control.servo_hz` independently. For gen1, the low-pass cutoff is `hand1.py`'s `lowpass_cutoff` default (3.0 Hz), with no YAML/CLI setting; gen2 runs in `wuji_sdk` MIT_V2 and has no such low-pass. |
| Hand stays at the default pose in `render_viewer`; status shows `joints=NO` | No process is publishing joint states on ZMQ:5557 | Start `play-real`; the configured port is `control.yaml::zmq.joint_port` |
| WUJI Hand 2 stops at connect with a firmware error | Firmware older than 3.1.0 | Upgrade with the [WUJI Hand Upgrader guide](https://docs.wuji.tech/docs/en/wuji-hand-upgrader/latest/upgrade) |
| WUJI Hand 2 policy rejected for lacking gain fields | The policy's `config.json` has no `kp_nm_per_rad` / `kd_nm_s_per_rad` / `torque_limit_nm` | Use a policy from this release's asset bundle, or train and export your own with this release's code |

---
