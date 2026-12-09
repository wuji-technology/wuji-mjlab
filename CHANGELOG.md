# Changelog

All notable changes to this project will be documented here.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project uses calendar versioning (YYYY.M.D).

## [Unreleased]

## [2026.12.8]

### Breaking

- WUJI Hand 2 deployment needs firmware 3.1.0 or later. Update the hand, then
  use the policies in this release's asset bundle; policy packages from earlier
  releases no longer load.
- Deployment takes the joint gains and torque limits from the policy package,
  so `--kp`/`--kd`, `--gains` and `check_setup.py --connect` are removed
  ([#22](https://github.com/wuji-technology/wuji-mjlab/issues/22)).
- `WujiHand2_Reorient` is now the 50 Hz task (formerly
  `WujiHand2_Reorient_50Hz`); the 20 Hz task is removed.
- WUJI Hand 2 checkpoints trained with earlier releases no longer export, and
  earlier `WujiHand2_PenSpin` checkpoints do not match the new simulation;
  retrain them with this release.
- WUJI Hand 1 users fetch its model once with `git submodule update --init`.
- The `reorient-deploy` environment no longer includes the training stack;
  run training and export scripts in the default environment.

### Added

- New WUJI Hand 2 Reorient and PenSpin policies in the asset bundle, both
  trained on the glove model.
- `WujiHand2_Reorient` trains a GRU policy by default and logs to TensorBoard;
  export, deployment and evaluation support it.
- Exported WUJI Hand 2 policies carry the gains and torque limits they were
  trained with, so the real hand runs the same servo as the simulation.
- Deployment refuses a policy the hand cannot run safely or as trained: torque
  limits above the firmware's, or a PenSpin reference clip recorded at a
  different control rate.

### Changed

- WUJI Hand 2 models come from the PyPI package `wuji-hand2-2-description`.
- `WujiHand2_PenSpin` trains on the glove model and, like deployment, observes
  estimated joint velocity.
- PenSpin deployment reads its control settings from the policy package, so
  there is no separate policy config to keep in sync.
- Several exported policies can share a directory: an ONNX not named
  `policy.onnx` gets its own `<name>.onnx.config.json`.

### Removed

- Development scripts: `scripts/record_video.py`, `smoke_offline.py`,
  `stamp_policy_metadata.py`, `visualize_frames_viewer.py`,
  `gen_pen_tags_1x2.py` and `cage_bounds_check.py`.

### Fixed

- PenSpin training no longer goes unstable when disturbances spin the pen
  about its shaft.
- The cube and pen observers and `camera_calibrate.py` showed red and blue
  swapped, and the cube observer named the wrong face color.

## [2026.10.22]

### Changed

- WUJI Hand 2: replace the vendored Beta 2 model with `hand2/hand2_2`
  (v2026.10.12) from the `wuji-description` submodule at
  `src/wuji_mjlab/assets/robots/wuji-description`. Fingertips move about 5 mm
  in the palm frame, the thumb distal link is about 48% lighter and most link
  inertias change; actuator gains, force limits and joint limits stay the same.
  Released Hand 2 Reorient checkpoints were trained on Beta 2. The loader keeps
  the palm as the root body with the upstream mount as its child (collision
  disabled in both tasks), and drops the wrist IMU sensors. Clone with
  `--recurse-submodules` or run `git submodule update --init`. PenSpin
  fingertip bump `force_scale` becomes 2.8 (thumb) / 1.6.
- WUJI Hand 1: load `hand/body-with-soft/mjcf/right_simplified.xml` from the
  same submodule and apply the task edits in code; the compiled model is
  unchanged.
- PenSpin actuators: kp/kv/forcerange, joint damping and frictionloss come
  from the hardware identification, and joint armature is the vendor
  per-joint rotor inertia, with armature DR widened to 0.5-2x (log-uniform).
  The pen-spin deploy gains are updated with them. Reorient actuators and
  deploy gains are unchanged. Existing PenSpin checkpoints were trained with
  the old actuators.
- PenSpin setup guide: the pen tag patterns are printed in two colors from
  `pen_heads.3mf`, so no stickers are needed; the tag textures and
  `texture_faces.csv` apply only to single-color prints with stickers
  ([#19](https://github.com/wuji-technology/wuji-mjlab/issues/19)).
- README and task guides: download links, `gh release download` commands and
  extracted paths point to the v2026.10.22 release assets.

### Fixed

- `deploy/reorient/tools/view_release_cube.py`: default `--cube` to
  `release-assets/reorient/hardware/cube.obj`, where the cube mesh sits in the
  current release asset layout; the previous default no longer existed.
- Hardware guide: the cube files are under `reorient/hardware/` and the hand
  jigs under `hardware/hand1/` and `hardware/hand2/` in the release assets; the
  guide still described an older asset layout.

## [2026.9.27]

### Added

- `deploy/reorient/scripts/run_policy.py`: require an operator to press
  Enter after homing before the ONNX policy takes control of the real
  hand (skipped in `--mock` mode).
- sim2real setup: dimensioned hand-jig assembly drawing (`assembly.pdf`)
  shipped in the release bundle and referenced from §5.1.

### Changed

- Require explicit `WANDB_PROJECT` and `WANDB_API_KEY` for W&B logging;
  TensorBoard and local checkpoint playback/video recording remain usable
  without W&B credentials.
- Align release documentation with five PenSpin checkpoint sets, motion clips
  and 3MF production files.
- Reorient: bind fingertip slip/contact terms by finger, aggregate palm contacts,
  measure saturation against actuator force ranges, restore initial/reset action
  targets, isolate per-world command resets, and disable play-time observation injection.
- Reorient disturbance ramp: use the active runner's training budget. The default
  50 Hz run reaches full amplitude at iteration 4000 instead of 1600; both 20 Hz
  schedules remain unchanged.
- Reorient standalone viewers and dummy-policy play: set the disturbance budget
  from the selected agent configuration before stepping training-mode environments.
- Reorient Viser: accept the viewer's command-GUI callbacks and honor the cage
  debug-visualization toggle.
- Reorient eval: place companion CSV/results beside `--json-output`, creating
  its parent directory when needed. Without that option, outputs remain beside
  the ONNX model.
- sim2real setup §5.1: actual assembly-drawing specs (overall height, 10° back-tilt, M6 hole
  grid, base counterbore pattern, general tolerances).
- upgrade the simulation stack from `mjlab` 1.3.0 to 1.6.0, `mujoco`
  and `mujoco-warp` 3.8.1 to 3.11.0, and `warp-lang` 1.12.1 to
  1.17.0.
- replace the vendored rsl-rl fork with official `rsl-rl-lib==5.4.2`.
- wrap the `scripts/record_video.py` rollout in `torch.inference_mode()`,
  fixing the mjlab 1.6.0 crash.

## [2026.5.29]

### Added

- Released the initial public version with the `WujiHand_Reorient` task, a
  pretrained checkpoint, and the sim-to-real deployment bridge.

[Unreleased]: https://github.com/wuji-technology/wuji-mjlab/compare/v2026.12.8...HEAD
[2026.12.8]: https://github.com/wuji-technology/wuji-mjlab/releases/tag/v2026.12.8
[2026.10.22]: https://github.com/wuji-technology/wuji-mjlab/releases/tag/v2026.10.22
[2026.9.27]: https://github.com/wuji-technology/wuji-mjlab/releases/tag/v2026.9.27
[2026.5.29]: https://github.com/wuji-technology/wuji-mjlab/releases/tag/v2026.5.29
