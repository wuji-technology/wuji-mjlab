# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
"""Importable core for the reorient ONNX success-rate CLI."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from collections import deque
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import mujoco
import mujoco.viewer
import numpy as np
import onnxruntime as ort

from wuji_mjlab.tasks.reorient.tooling.eval_display import EvalDisplay
from wuji_mjlab.tasks.reorient.tooling.onnx_export_core import infer_hand_side
from wuji_mjlab.tasks.reorient.tooling.scene_builder import (
  HoldState,
  SceneMetadata,
  apply_action,
  build_reorient_scene,
  check_hold,
  compute_cube_ori_error_6d,
  compute_cube_pos_in_tag,
  compute_joint_pos_normalized,
  compute_joint_pos_target_error,
  get_contact_info,
  load_config,
  quat_error_magnitude,
  random_quat_uniform,
  reset_scene,
  set_goal_mocap,
)

__all__ = [
  "EvalConfig",
  "EvalResult",
  "TrialOutcome",
  "EvalDisplay",
  "ObsBuilder",
  "resolve_onnx_path",
  "run_eval",
  "main",
]

_TOOLING_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _TOOLING_DIR.parents[4]


def resolve_onnx_path(onnx_input: str) -> Path:
  """Resolve ONNX path from input string."""
  onnx_path = Path(onnx_input)
  if onnx_path.exists():
    return onnx_path

  logs_dir = _PROJECT_ROOT / "logs"
  if logs_dir.exists():
    candidate = logs_dir / onnx_input / "policy.onnx"
    if candidate.exists():
      return candidate
    for task_dir in sorted(logs_dir.iterdir()):
      if not task_dir.is_dir():
        continue
      candidate = task_dir / onnx_input / "policy.onnx"
      if candidate.exists():
        return candidate
      for exp_dir in sorted(task_dir.iterdir(), reverse=True):
        if onnx_input in exp_dir.name:
          candidate = exp_dir / "policy.onnx"
          if candidate.exists():
            return candidate

  print(f"ERROR: ONNX file not found: {onnx_input}")
  sys.exit(1)


class ObsBuilder:
  """Build observation vector with per-term history buffers."""

  _TERM_DIMS = {
    "joint_angles": 20,
    "qpos_error": 20,
    "cube_pos_in_tag": 3,
    "cube_ori_error": 6,
    "action_history": 20,
  }

  def __init__(self, history_length: int = 1):
    self.TERM_SPECS = {
      name: (dim, history_length) for name, dim in self._TERM_DIMS.items()
    }
    self._buffers: dict[str, deque] = {}
    self._init_buffers()

  def _init_buffers(self) -> None:
    for name, (_dim, H) in self.TERM_SPECS.items():
      self._buffers[name] = deque(maxlen=H)

  def reset(self) -> None:
    """Clear all buffers."""
    self._init_buffers()

  def _append_with_backfill(self, name: str, value: np.ndarray) -> None:
    value = np.asarray(value, dtype=np.float32)
    buf = self._buffers[name]
    history_len = self.TERM_SPECS[name][1]
    if len(buf) == 0:
      buf.extend(value.copy() for _ in range(history_len))
    else:
      buf.append(value.copy())

  @property
  def obs_size(self) -> int:
    return sum(dim * H for dim, H in self.TERM_SPECS.values())

  def build(
    self,
    scene: SceneMetadata,
    prev_target: np.ndarray,
    goal_quat: np.ndarray,
    last_action: np.ndarray,
  ) -> np.ndarray:
    """Compute current obs terms, push into history, return flattened obs.

    Args:
      last_action: Raw action from the previous policy step.
    """
    joint_angles = compute_joint_pos_normalized(scene)
    qpos_error = compute_joint_pos_target_error(scene, prev_target)
    cube_pos_in_tag = compute_cube_pos_in_tag(scene)
    cube_ori_error = compute_cube_ori_error_6d(scene, goal_quat)
    action_obs = last_action.astype(np.float32)

    self._append_with_backfill("joint_angles", joint_angles)
    self._append_with_backfill("qpos_error", qpos_error)
    self._append_with_backfill("cube_pos_in_tag", cube_pos_in_tag)
    self._append_with_backfill("cube_ori_error", cube_ori_error)
    self._append_with_backfill("action_history", action_obs)

    parts = []
    for name in self.TERM_SPECS:
      buf = self._buffers[name]
      for obs_t in buf:
        parts.append(obs_t)

    return np.concatenate(parts).astype(np.float32)


@dataclass(frozen=True)
class EvalConfig:
  """All inputs needed to evaluate a reorient ONNX policy."""

  onnx_path: Path
  num_trials: int = 100
  trial_timeout: float = 14.0
  success_threshold: float = 0.2
  success_hold_steps: int | None = None
  goal_switch_delay: int | None = None
  drop_height: float = -0.15
  no_viewer: bool = False
  action_scale: float | None = None
  ema_alpha: float | None = None
  cube_edge_m: float | None = None
  json_output: Path | None = None
  warmup_time_s: float = 0.4
  hand: str | None = None
  hand_side: str = "right"
  history_len: int | None = None
  seed: int | None = 0


@dataclass(frozen=True)
class TrialOutcome:
  trial_idx: int
  status: Literal["success", "drop", "timeout"]
  time_to_first_success_s: float | None
  goal_reaches: int
  final_ori_error_rad: float
  min_ori_error_rad: float


@dataclass(frozen=True)
class EvalResult:
  config: EvalConfig
  onnx_path_resolved: Path
  success_rate: float
  drop_rate: float
  timeout_rate: float
  mean_goal_reaches: float
  mean_time_to_first_success_s: float | None
  mean_min_ori_error_rad: float
  trials: list[TrialOutcome] = field(default_factory=list)
  train_config: dict[str, Any] = field(default_factory=dict)
  output_dir: Path | None = None

  def to_json(self) -> dict[str, Any]:
    """JSON-serializable dict; paths rendered as strings."""
    cfg = self.config
    return {
      "config": {
        "onnx_path": str(cfg.onnx_path),
        "num_trials": cfg.num_trials,
        "trial_timeout": cfg.trial_timeout,
        "success_threshold": cfg.success_threshold,
        "success_hold_steps": cfg.success_hold_steps,
        "goal_switch_delay": cfg.goal_switch_delay,
        "drop_height": cfg.drop_height,
        "no_viewer": cfg.no_viewer,
        "action_scale": cfg.action_scale,
        "ema_alpha": cfg.ema_alpha,
        "cube_edge_m": cfg.cube_edge_m,
        "json_output": str(cfg.json_output) if cfg.json_output is not None else None,
        "warmup_time_s": cfg.warmup_time_s,
        "hand": cfg.hand,
        "hand_side": cfg.hand_side,
        "history_len": cfg.history_len,
        "seed": cfg.seed,
      },
      "onnx_path_resolved": str(self.onnx_path_resolved),
      "output_dir": str(self.output_dir) if self.output_dir is not None else None,
      "success_rate": self.success_rate,
      "drop_rate": self.drop_rate,
      "timeout_rate": self.timeout_rate,
      "mean_goal_reaches": self.mean_goal_reaches,
      "mean_time_to_first_success_s": self.mean_time_to_first_success_s,
      "mean_min_ori_error_rad": self.mean_min_ori_error_rad,
      "trials": [
        {
          "trial_idx": t.trial_idx,
          "status": t.status,
          "time_to_first_success_s": t.time_to_first_success_s,
          "goal_reaches": t.goal_reaches,
          "final_ori_error_rad": t.final_ori_error_rad,
          "min_ori_error_rad": t.min_ori_error_rad,
        }
        for t in self.trials
      ],
      "train_config": dict(self.train_config),
    }


def _output_dir(config: EvalConfig, onnx_path: Path) -> Path:
  return (
    config.json_output.parent if config.json_output is not None else onnx_path.parent
  )


def _allocate_output_dir(config: EvalConfig, onnx_path: Path) -> Path:
  if config.json_output is not None:
    output_dir = config.json_output.parent
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir
  base = Path(tempfile.gettempdir()) / "wuji-reorient-eval"
  base.mkdir(parents=True, exist_ok=True)
  return Path(
    tempfile.mkdtemp(
      prefix=f"{onnx_path.stem}-{datetime.now():%Y%m%d-%H%M%S}-",
      dir=base,
    )
  )


def _infer_hand_from_metadata(
  train_config: dict[str, Any],
  session: ort.InferenceSession,
) -> str | None:
  raw = train_config.get("hand_gen")
  if raw is None:
    meta_map = session.get_modelmeta().custom_metadata_map
    identity_raw = meta_map.get("wuji_policy_identity")
    if identity_raw:
      try:
        identity = json.loads(identity_raw)
      except json.JSONDecodeError:
        identity = None
      if isinstance(identity, dict):
        raw = identity.get("hand_gen")
  if raw is None:
    return None
  if type(raw) is not int or raw not in (1, 2):
    raise ValueError(f"Unsupported hand_gen {raw!r}; expected 1 or 2")
  return "hand1" if raw == 1 else "hand2"


def run_eval(config: EvalConfig) -> EvalResult:
  """Pure programmatic eval entry."""
  onnx_path = resolve_onnx_path(str(config.onnx_path))
  train_config = load_config(onnx_path)

  policy_side = infer_hand_side(train_config)
  if policy_side is not None and policy_side != config.hand_side:
    raise ValueError(
      "Policy hand-side mismatch: "
      f"sidecar records {policy_side!r}, but eval requested {config.hand_side!r}"
    )

  print(f"Loading ONNX model: {onnx_path}")
  session_options = ort.SessionOptions()
  session_options.intra_op_num_threads = 2
  session_options.inter_op_num_threads = 1
  session = ort.InferenceSession(
    str(onnx_path), sess_options=session_options, providers=["CPUExecutionProvider"]
  )

  inferred_hand = _infer_hand_from_metadata(train_config, session)
  if (
    config.hand is not None
    and inferred_hand is not None
    and config.hand != inferred_hand
  ):
    raise ValueError(
      "Policy hand-generation mismatch: "
      f"sidecar records {inferred_hand!r}, but eval requested {config.hand!r}"
    )
  hand = config.hand or inferred_hand or "hand1"
  default_hold, default_delay = (13, 50) if hand == "hand2" else (5, 20)
  success_hold_steps = (
    config.success_hold_steps if config.success_hold_steps is not None else default_hold
  )
  goal_switch_delay = (
    config.goal_switch_delay if config.goal_switch_delay is not None else default_delay
  )
  config = replace(
    config,
    hand=hand,
    success_hold_steps=success_hold_steps,
    goal_switch_delay=goal_switch_delay,
  )

  cube_edge_m = (
    config.cube_edge_m
    if config.cube_edge_m is not None
    else train_config.get("cube_edge_m")
  )

  sim_dt = train_config.get("sim_dt", 0.01)
  ctrl_dt = train_config.get("ctrl_dt", 0.05)
  scene = build_reorient_scene(
    sim_dt=sim_dt,
    ctrl_dt=ctrl_dt,
    cube_edge_m=cube_edge_m,
    hand=hand,
    hand_side=config.hand_side,
  )

  inputs = session.get_inputs()
  outputs = session.get_outputs()
  input_name = inputs[0].name
  output_names = [o.name for o in outputs]
  onnx_obs_size = inputs[0].shape[1]
  hidden_state = None
  hidden_input_name = None
  recurrent = train_config.get("recurrent")
  if recurrent is None:
    if len(inputs) != 1:
      raise ValueError("Multiple ONNX inputs require a recurrent policy specification")
  else:
    if not isinstance(recurrent, dict) or recurrent.get("rnn_type") != "gru":
      raise ValueError("Only recurrent rnn_type='gru' is supported")
    hidden_size = recurrent.get("hidden_size")
    num_layers = recurrent.get("num_layers")
    if any(type(value) is not int or value < 1 for value in (hidden_size, num_layers)):
      raise ValueError("recurrent hidden_size and num_layers must be positive integers")
    hidden_input_name = recurrent.get("input_name")
    hidden_output_name = recurrent.get("output_name")
    if (
      not isinstance(hidden_input_name, str)
      or not isinstance(hidden_output_name, str)
      or hidden_input_name == "obs"
      or hidden_output_name == "actions"
    ):
      raise ValueError("Invalid recurrent hidden input/output names")
    input_nodes = {node.name: node for node in inputs}
    output_nodes = {node.name: node for node in outputs}
    if set(input_nodes) != {"obs", hidden_input_name} or set(output_nodes) != {
      "actions",
      hidden_output_name,
    }:
      raise ValueError("ONNX IO names do not match the recurrent specification")
    hidden_shape = [num_layers, 1, hidden_size]
    for node in (input_nodes[hidden_input_name], output_nodes[hidden_output_name]):
      if node.type != "tensor(float)" or node.shape != hidden_shape:
        raise ValueError(
          f"Invalid recurrent state IO: {node.name} {node.type} {node.shape}"
        )
    if input_nodes["obs"].shape != [1, onnx_obs_size]:
      raise ValueError("Recurrent ONNX observations must have batch size 1")
    input_name = "obs"
    output_names = ["actions", hidden_output_name]
    hidden_state = np.zeros(hidden_shape, dtype=np.float32)

  hidden_timeout_steps = None
  if hidden_state is not None:
    episode_length = train_config.get("episode_length_s")
    if (
      type(episode_length) not in (int, float)
      or not np.isfinite(episode_length)
      or episode_length <= 0
    ):
      raise ValueError("Recurrent policies require positive finite episode_length_s")
    hidden_timeout_steps = int(np.ceil(episode_length / ctrl_dt))

  action_scale = config.action_scale or train_config.get("action_scale", 0.5)
  ema_alpha = config.ema_alpha or train_config.get("ema_alpha", 0.5)
  history_len = (
    config.history_len
    if config.history_len is not None
    else train_config.get("history_len", 1)
  )

  obs_builder = ObsBuilder(history_length=history_len)
  expected_obs = obs_builder.obs_size
  if expected_obs != onnx_obs_size:
    print(f"ERROR: Expected obs size {expected_obs} but ONNX expects {onnx_obs_size}.")
    sys.exit(1)

  num_trials = config.num_trials
  trial_timeout = config.trial_timeout
  success_threshold = config.success_threshold
  success_hold_steps = config.success_hold_steps
  goal_switch_delay = config.goal_switch_delay
  warmup_time_s = config.warmup_time_s

  # drop_height is relative to the resting cube z, not an absolute world z.
  drop_z_threshold = scene.default_cube_pos[2] + config.drop_height

  print(f"\n{'=' * 60}")
  print("Automated Success Rate Evaluation (mjlab)")
  print(f"{'=' * 60}")
  print(f"ONNX:      {onnx_path}")
  print(f"Trials:    {num_trials}")
  print(f"Timeout:   {trial_timeout}s per trial")
  print(
    f"Threshold: {success_threshold:.2f} rad ({np.degrees(success_threshold):.1f} deg)"
  )
  print(f"Drop h:    {config.drop_height}m (abs z threshold: {drop_z_threshold:.2f}m)")
  cube_edge_desc = (
    f"{cube_edge_m * 1000:.1f} mm"
    if cube_edge_m is not None
    else "54.0 mm (baseline default)"
  )
  print(f"Cube:      {cube_edge_desc}")
  print(
    f"Control:   absolute (history={history_len}, scale={action_scale}, ema={ema_alpha})"
  )
  print(
    f"Hold:      {success_hold_steps} control steps ({success_hold_steps * ctrl_dt:.1f}s), switch delay={goal_switch_delay}"
  )
  print(f"Obs size:  {obs_builder.obs_size}")
  if recurrent is not None:
    print(f"Recurrent: {json.dumps(recurrent, sort_keys=True)}")
  print(f"Scene:     nq={scene.model.nq}, nu={scene.model.nu}")
  print(f"Viewer:    {'disabled' if config.no_viewer else 'enabled'}")
  print(f"{'=' * 60}\n")

  time.sleep(0.5)

  successes = 0
  drops = 0
  timeouts_count = 0
  trial_outcomes: list[TrialOutcome] = []
  last_result_str = ""

  display = EvalDisplay()
  rng = np.random.default_rng(config.seed)

  output_dir = _allocate_output_dir(config, onnx_path)
  motion_log_path = output_dir / "cube_motion_log.csv"
  motion_log = open(motion_log_path, "w")
  motion_log.write("time,trial,linvel,linacc,angvel,angacc\n")
  gravity = scene.model.opt.gravity
  print(f"Cube motion log: {motion_log_path}")

  def run_policy_step(
    goal_quat: np.ndarray,
    prev_target: np.ndarray,
    last_action: np.ndarray,
    episode_step: int,
  ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One control step: build obs → infer → apply action."""
    obs = obs_builder.build(scene, prev_target, goal_quat, last_action)
    onnx_input = {input_name: obs.reshape(1, -1)}
    if hidden_state is not None:
      onnx_input[hidden_input_name] = hidden_state
    result = session.run(output_names, onnx_input)
    action = result[0][0]
    if hidden_state is not None:
      hidden_state[:] = result[1]
    new_target = apply_action(
      scene,
      action,
      prev_target,
      episode_step,
      action_scale=action_scale,
      ema_alpha=ema_alpha,
      warmup_time_s=warmup_time_s,
    )
    return action, new_target, obs

  def run_eval_loop(viewer=None):
    nonlocal successes, drops, timeouts_count, last_result_str

    need_reset = True
    prev_target = scene.default_joint_pos.copy()
    last_action = np.zeros(20, dtype=np.float32)
    episode_step = 0
    hidden_steps = 0

    for trial in range(num_trials):
      if viewer is not None and not viewer.is_running():
        print("\nViewer closed. Stopping evaluation.")
        break

      if need_reset:
        reset_scene(scene)
        obs_builder.reset()
        if hidden_state is not None:
          hidden_state.fill(0)
          hidden_steps = 0
        prev_target = scene.default_joint_pos.copy()
        last_action = np.zeros(20, dtype=np.float32)
        episode_step = 0

      current_cube_quat = scene.cube_quat
      goal_q = random_quat_uniform(rng)
      for _ in range(1000):
        goal_q = random_quat_uniform(rng)
        if quat_error_magnitude(goal_q, current_cube_quat) >= np.pi / 2:
          break
      set_goal_mocap(scene, goal_q)
      mujoco.mj_forward(scene.model, scene.data)

      trial_start_sim = scene.data.time
      trial_start_wall = time.time()
      result = "timeout"
      min_ori_error = np.pi
      current_ori_error = np.pi
      hold_state = HoldState()
      time_to_first_success_s: float | None = None
      goal_reaches = 0
      was_above_threshold = True

      while True:
        if viewer is not None and not viewer.is_running():
          break

        sim_elapsed = scene.data.time - trial_start_sim

        if sim_elapsed >= trial_timeout:
          result = "timeout"
          break

        if hidden_timeout_steps is not None and hidden_steps >= hidden_timeout_steps:
          hidden_state.fill(0)
          hidden_steps = 0

        action, prev_target, obs = run_policy_step(
          goal_q,
          prev_target,
          last_action,
          episode_step,
        )
        last_action = action.copy()
        episode_step += 1
        hidden_steps += 1

        for _ in range(scene.n_substeps):
          mujoco.mj_step(scene.model, scene.data)

        set_goal_mocap(scene, goal_q)

        cube_z = scene.cube_pos[2]
        if cube_z < drop_z_threshold:
          result = "drop"
          break

        current_ori_error = quat_error_magnitude(scene.cube_quat, goal_q)
        min_ori_error = min(min_ori_error, current_ori_error)
        hold_state, hold_events = check_hold(
          current_ori_error,
          hold_state,
          threshold=success_threshold,
          success_hold_steps=success_hold_steps,
          goal_switch_delay=goal_switch_delay,
        )
        if current_ori_error < success_threshold:
          if was_above_threshold:
            goal_reaches += 1
            if time_to_first_success_s is None:
              time_to_first_success_s = scene.data.time - trial_start_sim
          was_above_threshold = False
        else:
          was_above_threshold = True
        if hold_events.success_achieved:
          result = "success"
          break

        cvel = scene.data.cvel[scene.cube_body_id]
        cacc = scene.data.cacc[scene.cube_body_id]
        lv = np.linalg.norm(cvel[3:])
        la = np.linalg.norm(cacc[3:] - gravity)
        av = np.linalg.norm(cvel[:3])
        aa = np.linalg.norm(cacc[:3])
        motion_log.write(
          f"{scene.data.time:.4f},{trial + 1},{lv:.6f},{la:.4f},{av:.6f},{aa:.4f}\n"
        )

        contacts = get_contact_info(scene.model, scene.data)
        display.update(
          trial=trial,
          num_trials=num_trials,
          sim_elapsed=sim_elapsed,
          trial_timeout=trial_timeout,
          ori_error=current_ori_error,
          success_threshold=success_threshold,
          successes=successes,
          drops=drops,
          timeouts=timeouts_count,
          result=last_result_str,
          hold_counter=hold_state.hold_counter,
          hold_steps=success_hold_steps,
          contact_info=contacts,
          actuator_force=scene.data.actuator_force,
          cube_cvel=scene.data.cvel[scene.cube_body_id],
          cube_cacc=(
            scene.data.cacc[scene.cube_body_id] - np.array([0, 0, 0, *gravity])
          ),
        )

        if viewer is not None:
          target_wall = trial_start_wall + (scene.data.time - trial_start_sim)
          sleep_time = target_wall - time.time()
          if sleep_time > 0.001:
            time.sleep(sleep_time)
          viewer.sync()

      if viewer is not None and not viewer.is_running() and result == "timeout":
        break

      if result == "success":
        successes += 1
        need_reset = False
      elif result == "drop":
        drops += 1
        need_reset = True
      else:
        timeouts_count += 1
        need_reset = True

      last_result_str = result
      trial_outcomes.append(
        TrialOutcome(
          trial_idx=trial,
          status=result,  # type: ignore[arg-type]
          time_to_first_success_s=time_to_first_success_s,
          goal_reaches=goal_reaches,
          final_ori_error_rad=float(current_ori_error),
          min_ori_error_rad=float(min_ori_error),
        )
      )

      display.update(
        trial=trial,
        num_trials=num_trials,
        sim_elapsed=scene.data.time - trial_start_sim,
        trial_timeout=trial_timeout,
        ori_error=current_ori_error,
        success_threshold=success_threshold,
        successes=successes,
        drops=drops,
        timeouts=timeouts_count,
        result=result,
        force=True,
        hold_counter=hold_state.hold_counter,
        hold_steps=success_hold_steps,
        contact_info=get_contact_info(scene.model, scene.data),
        actuator_force=scene.data.actuator_force,
        cube_cvel=scene.data.cvel[scene.cube_body_id],
        cube_cacc=(scene.data.cacc[scene.cube_body_id] - np.array([0, 0, 0, *gravity])),
      )
      if viewer is not None and viewer.is_running():
        viewer.sync()

  if config.no_viewer:
    run_eval_loop(viewer=None)
  else:
    with mujoco.viewer.launch_passive(scene.model, scene.data) as viewer:
      run_eval_loop(viewer=viewer)

  motion_log.close()
  print(f"\nCube motion log saved to: {motion_log_path}")

  completed = max(len(trial_outcomes), 1)
  success_rate = successes / completed
  drop_rate = drops / completed
  timeout_rate = timeouts_count / completed
  mean_goal_reaches = (
    float(np.mean([t.goal_reaches for t in trial_outcomes])) if trial_outcomes else 0.0
  )
  first_successes = [
    t.time_to_first_success_s
    for t in trial_outcomes
    if t.time_to_first_success_s is not None
  ]
  mean_time_to_first_success_s = (
    float(np.mean(first_successes)) if first_successes else None
  )
  mean_min_ori_error_rad = (
    float(np.mean([t.min_ori_error_rad for t in trial_outcomes]))
    if trial_outcomes
    else 0.0
  )

  legacy_results_path = output_dir / "eval_results.json"
  legacy_payload = {
    "onnx_path": str(onnx_path),
    "num_trials": num_trials,
    "completed": len(trial_outcomes),
    "success_threshold_rad": success_threshold,
    "success_hold_steps": success_hold_steps,
    "goal_switch_delay": goal_switch_delay,
    "trial_timeout_s": trial_timeout,
    "successes": successes,
    "drops": drops,
    "timeouts": timeouts_count,
    "success_rate": success_rate,
    "trials": [
      {
        "trial": t.trial_idx + 1,
        "result": t.status,
        "min_ori_error_deg": float(np.degrees(t.min_ori_error_rad)),
        "goal_reaches": t.goal_reaches,
        "time_to_first_success_s": t.time_to_first_success_s,
      }
      for t in trial_outcomes
    ],
  }
  try:
    with open(legacy_results_path, "w") as f:
      json.dump(legacy_payload, f, indent=2)
    print(f"\n  Results saved to: {legacy_results_path}")
  except Exception as e:
    print(f"\n  Warning: Could not save results: {e}")

  return EvalResult(
    config=config,
    onnx_path_resolved=onnx_path,
    success_rate=success_rate,
    drop_rate=drop_rate,
    timeout_rate=timeout_rate,
    mean_goal_reaches=mean_goal_reaches,
    mean_time_to_first_success_s=mean_time_to_first_success_s,
    mean_min_ori_error_rad=mean_min_ori_error_rad,
    trials=trial_outcomes,
    train_config=train_config,
    output_dir=output_dir,
  )


def _parse_seed(value: str) -> int | None:
  if value.strip().lower() == "none":
    return None
  try:
    return int(value)
  except ValueError:
    raise argparse.ArgumentTypeError(
      f"Invalid seed {value!r}; expected an integer or 'none'"
    ) from None


def _parse_cli_args(argv: list[str] | None = None) -> argparse.Namespace:
  parser = argparse.ArgumentParser(
    description="Evaluate reorient policy success rate in MuJoCo (mjlab)."
  )
  parser.add_argument("onnx_path", help="Path to ONNX model (or experiment name)")
  parser.add_argument(
    "--num-trials", type=int, default=100, help="Number of test trials"
  )
  parser.add_argument(
    "--trial-timeout", type=float, default=14.0, help="Trial timeout (seconds)"
  )
  parser.add_argument(
    "--success-threshold", type=float, default=0.2, help="Success angle threshold (rad)"
  )
  parser.add_argument(
    "--success-hold-steps",
    type=int,
    default=None,
    help=(
      "Consecutive steps at goal to confirm success "
      "(default: inferred from hand — 13 for hand2, 5 for hand1)"
    ),
  )
  parser.add_argument(
    "--goal-switch-delay",
    type=int,
    default=None,
    help=(
      "Steps in SUCCESS_WINDOW before goal switches "
      "(default: inferred from hand — 50 for hand2, 20 for hand1)"
    ),
  )
  parser.add_argument(
    "--drop-height", type=float, default=-0.15, help="Drop detection height (m)"
  )
  parser.add_argument(
    "--no-viewer", action="store_true", help="Disable viewer (headless)"
  )
  parser.add_argument(
    "--action-scale", type=float, default=None, help="Override action scale"
  )
  parser.add_argument(
    "--ema-alpha", type=float, default=None, help="Override EMA alpha"
  )
  parser.add_argument(
    "--cube-edge-m",
    type=float,
    default=None,
    help=(
      "Override cube edge length in metres (e.g. 0.0405 for 40.5 mm). "
      "When unset, falls back to train_config['cube_edge_m'] if present, "
      "else the scene default (54 mm)."
    ),
  )
  parser.add_argument(
    "--json-output",
    type=Path,
    default=None,
    help=(
      "Write structured JSON here and companion CSV/results in the same directory. "
      "Without this option, companion files are written to a temporary directory "
      "under the system temp directory."
    ),
  )
  parser.add_argument(
    "--hand",
    choices=["hand1", "hand2"],
    default=None,
    help=(
      "Which hand to build the eval scene for "
      "(default: inferred from sidecar/ONNX metadata, else hand1)."
    ),
  )
  parser.add_argument(
    "--hand-side",
    choices=["right", "left"],
    default="right",
    help="Which side of the hand; left requires --hand hand2.",
  )
  parser.add_argument(
    "--history-len",
    type=int,
    default=None,
    help=(
      "Obs history length. Must match the trained policy (hand1 = 3 → obs 207, "
      "hand2 = 1 → obs 69). "
      "When unset, falls back to train_config['history_len'] then 1. A wrong "
      "value fails loudly at the ONNX obs-size check."
    ),
  )
  parser.add_argument(
    "--seed",
    type=_parse_seed,
    default=0,
    help="Random seed for goal sampling (integer or 'none'; default: 0).",
  )
  args = parser.parse_args(argv)
  if args.json_output is not None and args.json_output.name in {
    "eval_results.json",
    "cube_motion_log.csv",
  }:
    parser.error(
      f"--json-output filename {args.json_output.name!r} is reserved for "
      "companion evaluation output; choose a different filename"
    )
  return args


def _config_from_args(args: argparse.Namespace) -> EvalConfig:
  return EvalConfig(
    onnx_path=Path(args.onnx_path),
    num_trials=args.num_trials,
    trial_timeout=args.trial_timeout,
    success_threshold=args.success_threshold,
    success_hold_steps=args.success_hold_steps,
    goal_switch_delay=args.goal_switch_delay,
    drop_height=args.drop_height,
    no_viewer=args.no_viewer,
    action_scale=args.action_scale,
    ema_alpha=args.ema_alpha,
    cube_edge_m=args.cube_edge_m,
    json_output=args.json_output,
    hand=args.hand,
    hand_side=args.hand_side,
    history_len=args.history_len,
    seed=args.seed,
  )


def _print_terminal_summary(result: EvalResult) -> None:
  cfg = result.config
  ctrl_dt = result.train_config.get("ctrl_dt", 0.05)
  completed = len(result.trials)
  successes = sum(1 for t in result.trials if t.status == "success")
  drops = sum(1 for t in result.trials if t.status == "drop")
  timeouts_count = sum(1 for t in result.trials if t.status == "timeout")

  if sys.stdout.isatty():
    sys.stdout.write("\033[2J\033[H")
    sys.stdout.flush()

  print(f"\n{'=' * 60}")
  print("  EVALUATION COMPLETE")
  print(f"{'=' * 60}")
  print(f"  Model:     {result.onnx_path_resolved.name}")
  print(f"  Trials:    {completed} / {cfg.num_trials}")
  print(
    f"  Threshold: {cfg.success_threshold:.2f} rad "
    f"({np.degrees(cfg.success_threshold):.1f} deg)"
  )
  print(
    f"  Hold:      {cfg.success_hold_steps} steps "
    f"({cfg.success_hold_steps * ctrl_dt:.1f}s), "
    f"switch delay={cfg.goal_switch_delay}"
  )
  print(f"{'=' * 60}")
  print(f"  Successes: {successes:4d}  ({successes / max(completed, 1) * 100:5.1f}%)")
  print(f"  Drops:     {drops:4d}  ({drops / max(completed, 1) * 100:5.1f}%)")
  print(
    f"  Timeouts:  {timeouts_count:4d}  ({timeouts_count / max(completed, 1) * 100:5.1f}%)"
  )
  print(f"{'=' * 60}")

  if result.trials:
    errors = [float(np.degrees(t.min_ori_error_rad)) for t in result.trials]
    print(f"  Avg min orientation error:    {np.mean(errors):6.1f} deg")
    print(f"  Median min orientation error: {np.median(errors):6.1f} deg")
    print(f"  Mean goal reaches / trial:    {result.mean_goal_reaches:6.2f}")
    if result.mean_time_to_first_success_s is not None:
      print(
        f"  Mean time-to-first-success:   {result.mean_time_to_first_success_s:6.2f} s"
      )

  print(f"{'=' * 60}")

  motion_log_path = (
    result.output_dir or _output_dir(cfg, result.onnx_path_resolved)
  ) / "cube_motion_log.csv"
  try:
    import csv

    with open(motion_log_path) as f:
      reader = csv.DictReader(f)
      rows = list(reader)
    if rows:
      lv_mag = np.array([float(r["linvel"]) for r in rows])
      la_mag = np.array([float(r["linacc"]) for r in rows])
      av_mag = np.array([float(r["angvel"]) for r in rows])
      aa_mag = np.array([float(r["angacc"]) for r in rows])

      print(f"\n{'=' * 60}")
      print(f"  Cube Motion Statistics ({len(rows)} samples)")
      print(f"{'=' * 60}")
      hdr = (
        f"  {'':16s}  {'mean':>8s}  {'p50':>8s}  {'p95':>8s}  {'p99':>8s}  {'max':>8s}"
      )
      print(hdr)
      for label, arr in [
        ("Lin Vel (m/s)", lv_mag),
        ("Lin Acc (m/s2)", la_mag),
        ("Ang Vel (rad/s)", av_mag),
        ("Ang Acc (rad/s2)", aa_mag),
      ]:
        fmt = ".3f" if "Vel" in label else ".1f"
        print(
          f"  {label:16s}  {np.mean(arr):>8{fmt}}  {np.median(arr):>8{fmt}}  "
          f"{np.percentile(arr, 95):>8{fmt}}  {np.percentile(arr, 99):>8{fmt}}  "
          f"{np.max(arr):>8{fmt}}"
        )
      print(f"{'=' * 60}")
  except Exception as e:
    print(f"  Warning: Could not parse motion log: {e}")

  print()


def main() -> None:
  args = _parse_cli_args()
  config = _config_from_args(args)
  result = run_eval(config)
  if config.json_output is not None:
    config.json_output.write_text(json.dumps(result.to_json(), indent=2))
    print(f"  Structured result written to: {config.json_output}")
  _print_terminal_summary(result)
