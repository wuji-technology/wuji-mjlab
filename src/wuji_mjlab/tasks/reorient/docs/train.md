# Cube Reorientation · Train

[中文版](train_zh.md) · [Task home](../README.md) · [Setup](setup.md) · [Train](train.md) · [Deploy](deploy.md)

## Environment and task selection

Complete [environment installation](../../../../../README.md#installation) first. Run all commands below from the **repository root**.

| Task ID | Hand / control rate |
|---|---|
| `WujiHand_Reorient` | WUJI Hand 1, right, 20 Hz |
| `WujiHand2_Reorient` | WUJI Hand 2 (published glove), right, 50 Hz |

Hand 2 uses the published glove MJCF `mjcf/right_with_glove.xml` from the
PyPI package [wuji-hand2-2-description](https://pypi.org/project/wuji-hand2-2-description/2026.12.21/),
as PenSpin does. The upstream mount is the
entity root; the rig attaches the jig and wrist tag to it. The `palm_rot_6d`
observation reads the palm body, not that root. See [asset loading](../../../assets/README.md).

## Train

The default `WujiHand2_Reorient` configuration uses 8,192 environments,
200 Hz physics (`sim_dt=0.005`, `decimation=4`, 50 Hz control),
50 steps per environment, four PPO epochs,
32 mini-batches, fixed learning rate `1.5e-4`, disturbance ramp-up `0.6`,
4,000 iterations, a 256x1 GRU actor with an MLP head, an MLP critic, policy
history length 1, and EMA alpha `0.3`. Both `WujiHand2_Reorient` and
`WujiHand_Reorient` log to TensorBoard by default.

For W&B logging, pass `--agent.logger wandb` and provide a project via
`WANDB_PROJECT` (takes precedence) or `--agent.wandb-project`, together with
`WANDB_API_KEY`, a local `wandb login`, or `WANDB_MODE=offline`:

```bash
export WANDB_PROJECT=your-wandb-project
# Or pass --agent.wandb-project your-wandb-project
# Authenticate via WANDB_API_KEY, local `wandb login`, or WANDB_MODE=offline
read -rsp "W&B API key: " WANDB_API_KEY
export WANDB_API_KEY
pixi run train --task WujiHand2_Reorient --agent.logger wandb --agent.upload-model False
```

`--agent.upload-model False` keeps checkpoints local-only. Drop it to also push
the final-iteration checkpoint to W&B as a model artifact. Local `.pt` files
are written periodically either way. Checkpoints and logs land under
`logs/rsl_rl/<experiment_name>/<timestamp>_<run_name>/`.

Change `--task` to an ID in the table above to train another hand configuration. Override defaults with dotted arguments, for example:

```bash
pixi run train --task WujiHand2_Reorient \
  env.scene.num_envs=<num_envs> agent.max_iterations=<iterations>
```

Use `--config your.yaml` to reuse a task and overrides; see `wuji_mjlab.utils.train_config_utils` for the schema.

## Playback

Use the same task ID as training. The examples below use WUJI Hand 2 at 50 Hz:

Replace angle-bracket paths below with actual local files. Keep `params/agent.yaml` and `params/env.yaml` in the checkpoint run directory.

```bash
pixi run play --task WujiHand2_Reorient --checkpoint-file "<path-to-ckpt.pt>"
```

## Export ONNX

For Hand 2, export requires a checkpoint trained with the glove task
`WujiHand2_Reorient`.

```bash
# Unified export entrypoint: automatically detects Reorient runs and writes
# policy.onnx (with wuji_policy_identity metadata) and matching config.json
pixi run export-onnx "<path-to-ckpt.pt>"
```

Use `--filename` to choose a relative ONNX filename. The configuration is written beside the ONNX: `config.json` when the filename is `policy.onnx`, otherwise `<filename>.config.json` (for example `policy_hand2_right.onnx.config.json`), so several policies can share one directory. Keep the configuration exported with the policy.

WUJI Hand 2 exports also write three gain fields into `config.json`, which the
deployment writes to the hand in MIT_V2 mode:

| Key | Unit |
|---|---|
| `kp_nm_per_rad` | N·m/rad |
| `kd_nm_s_per_rad` | N·m·s/rad |
| `torque_limit_nm` | N·m |

Each is a list of 20 numbers in the same order as the `joint_order` in that file.
They are not computed from the code: training records the gains of its simulation
model in `params/actuator_gains.yaml`, and the export copies them from there, so a
later change to the code's gains does not change an exported policy. The record's
`joint_order` must equal the policy's, and the export stops if it does not or if the
record is malformed. A run without the record, such as a checkpoint trained before
this release, cannot be exported: use a policy from this release's asset
bundle, or retrain with this version's code. Keep `params/` with the checkpoint.
Deployment rejects a WUJI Hand 2 policy without gains; use a policy from this
release's asset bundle, or train and export your own with this release's code.

The standalone exporters support MLP policies and modern `RNNModel` GRU actor
checkpoints without constructing a training environment. GRU export requires the
run's `params/agent.yaml` for the actor architecture, observation normalization,
and output distribution; the complete actor state is loaded strictly. Keep
`params/env.yaml` as well: it supplies `history_len`, control settings, and the
Hand 2 policy identity embedded in the ONNX metadata. The unified
`pixi run export-onnx` (`wuji_mjlab.rl.onnx_export`) entrypoint automatically
detects Reorient runs and delegates to the Reorient exporter, writing
`wuji_policy_identity` and Hand 2 actuator gains.

For the actor-only Hand 2 GRU runs, the graph has float32 inputs `obs [1,69]` and
`h_in [1,1,256]`, and outputs `actions [1,20]` and `h_out [1,1,256]`. Their
`config.json` records `history_len: 1` from the environment and adds:

```json
"recurrent": {
  "rnn_type": "gru",
  "hidden_size": 256,
  "num_layers": 1,
  "input_name": "h_in",
  "output_name": "h_out"
}
```

GRU configs also include top-level `episode_length_s`, copied from
`params/env.yaml` (`50.0` for these runs). It must be a positive finite number;
missing or invalid values are rejected before exporting the graph.

Other positive GRU hidden sizes and layer counts use
`[num_layers,1,hidden_size]`. Callers must feed `h_out` into the next tick's
`h_in`; initialize it to zero on episode reset, manual restart, or the training
timeout defined by `episode_length_s`. A successful goal switch or per-goal
timeout does not reset hidden state; the per-goal timeout is not the episode
timeout. The export verification supplies both inputs and prints every graph
input/output plus the action vector. MLP exports retain their single `obs`
input and omit both `recurrent` and `episode_length_s`. LSTM and legacy
`memory_a`/`memory_s` checkpoints are rejected rather than exported as MLP.

## Evaluation

On headless servers without a display, pass `--no-viewer` (see the headless command below). When `--hand`, `--success-hold-steps`, or `--goal-switch-delay` are omitted, they are inferred from the sidecar `config.json` (`--hand hand2`, `13`, `50` for WUJI Hand 2; `--hand hand1`, `5`, `20` for WUJI Hand 1). `--seed` defaults to `0` for reproducible goal sequences (pass `--seed none` for non-deterministic sampling).

```bash
# Interactive evaluation (auto-infers hand2 / hold=13 / delay=50 from config.json)
pixi run python -m wuji_mjlab.tasks.reorient.scripts.eval_success_rate "<path-to-policy.onnx>"

# Headless evaluation with explicit Hand 2 settings and JSON results
pixi run python -m wuji_mjlab.tasks.reorient.scripts.eval_success_rate "<path-to-policy.onnx>" \
  --hand hand2 --success-hold-steps 13 --goal-switch-delay 50 --seed 0 \
  --num-trials 100 --no-viewer --json-output "artifacts/eval/<run>/result.json"
```

Replace `<run>` with a name for this evaluation run. `--json-output` selects the structured JSON path; `cube_motion_log.csv` and `eval_results.json` are written in the same parent directory, which is created automatically. Without `--json-output`, companion files are written to a run-specific directory under the system temporary directory (`<tempdir>/wuji-reorient-eval/...`) so the model directory is never polluted. Use separate directories for separate evaluation runs.

## Developer reference

The target orientation uses the wrist AprilTag frame; see the `*_wrist_tag` site in `mdp/observations.py`.

```bash
pixi run list-envs
pixi run python -m wuji_mjlab.tasks.reorient.scripts.view_task WujiHand2_Reorient
```

### Layout

- `mdp/` — task terms.
  - `cage.py` — palm-relative cage geometry.
  - `command_visualization.py` — goal visualization.
  - `commands.py` — SO(3) goal commands.
  - `event_impl/` — event implementations.
  - `_env_utils.py` — environment ID helpers.
  - `runtime_state.py` — per-environment state.
  - `actions.py` / `observations.py` / `rewards.py` / `terminations.py`
    / `curriculums.py` / `metrics.py` — mjlab task terms.
  - `events.py` — event exports.
  - `types.py` — curriculum report types.
- `reorient_terms.py` — task term builders.
- `reorient_env_cfg.py` — environment configuration.
- `reorient_constants.py` — task pose constants.
- `config/wuji_hand/` — WUJI Hand 1 configuration.
  - `env_cfgs.py` — environment configuration.
  - `rsl_rl/ppo.py` — PPO runner configuration.
  - `__init__.py` — task registration.
- `config/wuji_hand2/` — WUJI Hand 2 configuration.
  - `env_cfgs.py` — environment and play configuration.
  - `hand2_constants.py` — link1–link3 collision capsule table, actuator gain and force-limit tables, and robot/cube initial-pose constants.
  - `hand2_overrides.py` — rig injection, physics parameters, actuator gains and force limits, soft-cover collision overlay and palm cover hull.
  - `rsl_rl/ppo.py` — PPO runner configuration.
  - `__init__.py` — task registration.
- `tooling/` — evaluation and export tools.
  - `cage_pose_check.py` — cage-pose check.
  - `eval_core.py` — programmatic policy evaluation.
  - `eval_display.py` — evaluation display.
  - `scene_builder.py` — evaluation scene construction.
  - `onnx_export_core.py` — ONNX policy export.
  - `validate_obs_vs_sim.py` — simulation/deployment comparison.
  - `capsule_overlay_check.py` — interactive collision capsule and mesh convex-hull check.
  - `hand2_check_scene.py` — interactive scene helpers.
- `scripts/` — command-line entry points.

### Public entrypoints

**Env config**:
- `make_reorient_env_cfg()` → `ManagerBasedRlEnvCfg` (robot-agnostic baseline)
- `wuji_hand_reorient_env_cfg(play: bool = False)` → WUJI Hand hardware overlay
- `wuji_hand2_reorient_env_cfg()` → WUJI Hand 2 hardware overlay

**RL config**:
- `wuji_hand_reorient_ppo_runner_cfg()` → RSL-RL PPO runner cfg
- `wuji_hand2_reorient_ppo_runner_cfg()` → RSL-RL PPO runner cfg

When constructing a training-mode environment outside the runner, set `env.max_common_steps = agent_cfg.max_iterations * agent_cfg.num_steps_per_env` before the first step. The standard training entrypoint, `view_task`, and `play_runner` already handle the configuration they need.

**Eval (programmatic)**:
- `from wuji_mjlab.tasks.reorient.tooling.eval_core import EvalConfig, EvalResult, run_eval`
- Pass a populated `EvalConfig` to `run_eval()` and read back a structured
  `EvalResult` (success_rate, drop_rate, per-trial outcomes, etc.)
- `run_eval()` returns an `EvalResult`; to write a separate structured JSON file, the caller must save `result.to_json()`.

**Registered task IDs** (see `config/wuji_hand/__init__.py` and
`config/wuji_hand2/__init__.py`):
- `WujiHand_Reorient` — WUJI Hand 1, right hand, 20 Hz
- `WujiHand2_Reorient` — WUJI Hand 2 (published glove), right hand, 200 Hz
  physics / 50 Hz control deployment recipe (`decimation=4`)

**Programmatic eval** (no CLI, useful for batch evaluation):

```python
from pathlib import Path
from wuji_mjlab.tasks.reorient.tooling.eval_core import EvalConfig, run_eval

result = run_eval(
  EvalConfig(
    onnx_path=Path("logs/rsl_rl/wuji_reorient_hand2/<run>/policy.onnx"),
    hand="hand2",
    success_hold_steps=13,
    goal_switch_delay=50,
    seed=0,
    num_trials=50,
    no_viewer=True,
  )
)
print(f"success_rate = {result.success_rate:.2%}")
print(f"mean min ori error = {result.mean_min_ori_error_rad:.3f} rad")

# Per-trial data for custom analysis
for trial in result.trials:
  if trial.status == "success":
    print(f"trial {trial.trial_idx}: t_first_succ={trial.time_to_first_success_s:.2f}s")
```

Next: use [Deploy](deploy.md) to select a policy and run it on the physical hand.
