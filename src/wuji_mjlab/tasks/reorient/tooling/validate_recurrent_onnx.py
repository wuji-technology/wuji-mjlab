# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
"""Compare deterministic torch/ONNX recurrent inference on a native MuJoCo rollout."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
import onnxruntime as ort
import torch
from tensordict import TensorDict

from wuji_mjlab.rl.onnx_export import (
  _build_recurrent_actor,
  _load_yaml,
  _resolve_export_state_dict,
)
from wuji_mjlab.tasks.reorient.tooling.eval_core import ObsBuilder
from wuji_mjlab.tasks.reorient.tooling.onnx_export_core import infer_hand_side
from wuji_mjlab.tasks.reorient.tooling.scene_builder import (
  apply_action,
  build_reorient_scene,
  load_config,
  random_quat_uniform,
  reset_scene,
  set_goal_mocap,
)


def validate_rollout(
  checkpoint_path: Path,
  onnx_path: Path,
  *,
  steps: int = 256,
  reset_step: int = 128,
  seed: int = 0,
) -> tuple[dict, dict[str, np.ndarray]]:
  if steps < 200 or not 0 < reset_step < steps:
    raise ValueError(
      "Require at least 200 steps and a reset strictly inside the rollout"
    )
  np.random.seed(seed)
  torch.manual_seed(seed)
  agent_cfg = _load_yaml(str(checkpoint_path.parent / "params" / "agent.yaml"))
  checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
  actor = _build_recurrent_actor(agent_cfg, _resolve_export_state_dict(checkpoint))
  if actor is None:
    raise ValueError("The parity gate requires a recurrent actor checkpoint")
  config = load_config(onnx_path)

  hand_side = infer_hand_side(config, require=True)
  spec = config["recurrent"]
  options = ort.SessionOptions()
  options.intra_op_num_threads = 2
  options.inter_op_num_threads = 1
  session = ort.InferenceSession(
    str(onnx_path), sess_options=options, providers=["CPUExecutionProvider"]
  )
  hidden = np.zeros((spec["num_layers"], 1, spec["hidden_size"]), dtype=np.float32)
  zeros = np.zeros_like(hidden)
  scene = build_reorient_scene(
    sim_dt=config.get("sim_dt", 0.01),
    ctrl_dt=config.get("ctrl_dt", 0.02),
    cube_edge_m=config.get("cube_edge_m"),
    hand="hand2",
    hand_side=hand_side,
  )
  builder = ObsBuilder(history_length=config["history_len"])
  target = scene.default_joint_pos.copy()
  last_action = np.zeros(20, dtype=np.float32)
  goal = random_quat_uniform()
  actor.reset()
  episode_step = 0
  records = {
    key: []
    for key in (
      "obs",
      "torch_actions",
      "onnx_actions",
      "zero_hidden_actions",
      "torch_hidden",
      "onnx_hidden",
      "cube_position",
      "body_position",
      "cube_quaternion",
      "goal_quaternion",
    )
  }
  with torch.inference_mode():
    for step in range(steps):
      if step == reset_step:
        actor.reset(dones=torch.ones(1, dtype=torch.bool))
        hidden.fill(0)
        reset_scene(scene)
        builder.reset()
        target = scene.default_joint_pos.copy()
        last_action.fill(0)
        episode_step = 0
        goal = random_quat_uniform()
      elif step in {steps // 4, 3 * steps // 4}:
        goal = random_quat_uniform()
      set_goal_mocap(scene, goal)
      obs = builder.build(scene, target, goal, last_action).reshape(1, -1)
      torch_obs = TensorDict(
        {actor.obs_groups[0]: torch.from_numpy(obs)}, batch_size=[1]
      )
      torch_action = actor(torch_obs).numpy()
      torch_hidden = actor.get_hidden_state().numpy().copy()
      onnx_action, next_hidden = session.run(
        ["actions", spec["output_name"]], {"obs": obs, spec["input_name"]: hidden}
      )
      zero_action = session.run(["actions"], {"obs": obs, spec["input_name"]: zeros})[0]
      hidden[:] = next_hidden
      for key, value in (
        ("obs", obs),
        ("torch_actions", torch_action),
        ("onnx_actions", onnx_action),
        ("zero_hidden_actions", zero_action),
        ("torch_hidden", torch_hidden),
        ("onnx_hidden", hidden),
        ("cube_position", scene.cube_pos),
        ("body_position", scene.data.xpos),
        ("cube_quaternion", scene.cube_quat),
        ("goal_quaternion", goal),
      ):
        records[key].append(value.copy())
      target = apply_action(
        scene,
        torch_action[0],
        target,
        episode_step,
        action_scale=config.get("action_scale", 0.5),
        ema_alpha=config.get("ema_alpha", 0.5),
        warmup_time_s=config.get("warmup_time_s", 0.4),
      )
      last_action = torch_action[0].copy()
      episode_step += 1
      for _ in range(scene.n_substeps):
        mujoco.mj_step(scene.model, scene.data)
  arrays = {key: np.asarray(value) for key, value in records.items()}
  arrays["body_parent_id"] = scene.model.body_parentid.copy()
  arrays["body_names"] = np.asarray(
    [
      mujoco.mj_id2name(scene.model, mujoco.mjtObj.mjOBJ_BODY, index) or ""
      for index in range(scene.model.nbody)
    ]
  )
  action_error = float(np.max(np.abs(arrays["torch_actions"] - arrays["onnx_actions"])))
  hidden_error = float(np.max(np.abs(arrays["torch_hidden"] - arrays["onnx_hidden"])))
  ablation_error = float(
    np.max(np.abs(arrays["onnx_actions"] - arrays["zero_hidden_actions"]))
  )
  summary = {
    "checkpoint": str(checkpoint_path.resolve()),
    "onnx": str(onnx_path.resolve()),
    "seed": seed,
    "steps": steps,
    "reset_step": reset_step,
    "goal_switch_steps": [steps // 4, 3 * steps // 4],
    "ctrl_dt": scene.ctrl_dt,
    "max_abs_action_error": action_error,
    "max_abs_hidden_error": hidden_error,
    "max_abs_zero_hidden_action_difference": ablation_error,
    "tolerance": 1e-5,
    "passed": bool(
      action_error <= 1e-5 and hidden_error <= 1e-5 and ablation_error > 1e-5
    ),
  }
  return summary, arrays


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("checkpoint", type=Path)
  parser.add_argument("onnx", type=Path)
  parser.add_argument("--steps", type=int, default=256)
  parser.add_argument("--reset-step", type=int, default=128)
  parser.add_argument("--seed", type=int, default=0)
  parser.add_argument("--json-output", type=Path, required=True)
  args = parser.parse_args()
  summary, arrays = validate_rollout(
    args.checkpoint,
    args.onnx,
    steps=args.steps,
    reset_step=args.reset_step,
    seed=args.seed,
  )
  args.json_output.parent.mkdir(parents=True, exist_ok=True)
  args.json_output.write_text(json.dumps(summary, indent=2) + "\n")
  np.savez_compressed(args.json_output.with_suffix(".npz"), **arrays)
  print(json.dumps(summary, indent=2))
  raise SystemExit(0 if summary["passed"] else 1)


if __name__ == "__main__":
  main()
