# Changelog

All notable changes to this project will be documented here.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project uses calendar versioning (YYYY.M.D).

## [Unreleased]

## [2026.12.25]

### Breaking

- WUJI Hand 2 checkpoints and policy packages from `v2026.12.8` or earlier are
  incompatible with this release's `2026.12.21` hand model and SDK; use the
  `v2026.12.25` asset bundle (or retrain with this release) and upgrade hand
  firmware to `3.3.1` (`3.3.0+` recommended; `3.1.0+` minimum).
- `train` and `play` now default `--task` (and the `reorient` alias) to
  `WujiHand2_Reorient` instead of `WujiHand_Reorient`, and `pen-policy`
  defaults `--jmode` to `default` (10-degree pitched jig mount) instead of
  `neg90`.

### Added

- Retrained WUJI Hand 2 Reorient and PenSpin policies in the `v2026.12.25`
  asset bundle.
- Studio rendering on deployment mirror viewers (`render`, `pen-policy`,
  `pen-sim`), enabled by default with collision shells and debug axes hidden
  (pass `--no-hq-render` for the raw low-load debug view).
- `--mock-cube` on `reorient-deploy` `play-real` (with `--mock`) for
  camera-free and hardware-free pipeline smoke checks.
- `CITATION.cff` software citation metadata at the repository root.

### Changed

- Upgrade `wuji-hand2-2-description` and `wuji_sdk` to `2026.12.21`: WUJI
  Hand 2 tasks use the upstream joint dynamics, firmware torque limits, and
  shared calibration-jig collisions directly.
- `WujiHand2_Reorient` runs 200 Hz physics (50 Hz control) with smoother action
  regularization.
- Default all tasks to TensorBoard logging; W&B logging also accepts
  `--agent.wandb-project` and honors local `wandb login` or
  `WANDB_MODE=offline`.
- `pixi run export-onnx` auto-detects Reorient checkpoints and records `sim_dt`
  in sidecar `config.json`; Reorient evaluation infers hand and timing settings
  from that sidecar and adds deterministic `--seed`.
- README and task guides point to the `v2026.12.25` release assets with
  login-free `curl` downloads and offline simulation quickstarts.

### Removed

- `timing.jv_lowpass_cutoff_hz` in `deploy/pen_spin/config/control.yaml`;
  `pen-spin-deploy` now reads joint velocity directly from `wuji_sdk`.
- Development script
  `src/wuji_mjlab/tasks/reorient/tooling/validate_recurrent_onnx.py`; evaluate
  exported ONNX policies with `eval_success_rate.py`.

### Fixed

- Resumed training runs apply the resumed iteration to step-scaled curricula
  from the first step, and `play_rsl_rl.py --config` forwards YAML overrides
  consistently with `train_rsl_rl.py`.
- Reorient CPU evaluation aligns its physics integrator, contact solver, and
  timestep with training so WUJI Hand 2 rollouts stay stable.
- Left-hand WUJI Hand 2 palm/overlay collision masks no longer self-collide
  with finger covers, and installed package data includes all jig and object
  assets.
- `reorient-deploy` treats `wuji_sdk` `Info` joint diagnostics as non-fatal
  during fast finger motion, and `cube_world_observer.py --help` runs without
  the Hikvision MVS SDK installed.
- `pen_world_observer.py --source synthetic` initializes a synthetic world
  frame immediately without a camera.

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

[Unreleased]: https://github.com/wuji-technology/wuji-mjlab/compare/v2026.12.25...HEAD
[2026.12.25]: https://github.com/wuji-technology/wuji-mjlab/releases/tag/v2026.12.25
[2026.12.8]: https://github.com/wuji-technology/wuji-mjlab/releases/tag/v2026.12.8
[2026.10.22]: https://github.com/wuji-technology/wuji-mjlab/releases/tag/v2026.10.22
[2026.9.27]: https://github.com/wuji-technology/wuji-mjlab/releases/tag/v2026.9.27
[2026.5.29]: https://github.com/wuji-technology/wuji-mjlab/releases/tag/v2026.5.29
