# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
"""Export an rsl_rl policy checkpoint to a single-file ONNX policy.

Rebuilds the actor network and observation normalizer from a checkpoint
``state_dict`` without task registration or environment instantiation, then
writes a single-file ONNX policy and derived ``config.json`` (named
``<name>.onnx.config.json`` when the ONNX file is not ``policy.onnx``).

A pen-spin run's ``config.json`` also carries the actuator gains; they are copied
from the run's ``params/actuator_gains.yaml``, and a run without that file cannot
be exported.

Usage:
    python -m wuji_mjlab.rl.onnx_export path/to/model_10000.pt
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import re
import sys
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import yaml
from rsl_rl.models import RNNModel
from rsl_rl.modules import (
  MLP,
  EmpiricalNormalization,
  HeteroscedasticGaussianDistribution,
)
from rsl_rl.utils import resolve_callable
from tensordict import TensorDict

from wuji_mjlab.rl.actuator_gains import recorded_gain_record

_ONNX_OPSET_VERSION = 13

# resolve_callable imports and calls whatever params/agent.yaml names, so only
# the distributions the tasks train with are accepted.
_TRUSTED_DISTRIBUTION_CLASSES = (
  "rsl_rl.modules:GaussianDistribution",
  "rsl_rl.modules:HeteroscedasticGaussianDistribution",
  "wuji_mjlab.tasks.pen_spin.config.wuji_hand2.rsl_rl.distribution:SoftplusGaussianDistribution",
)


class _StandaloneExporter(nn.Module):
  """Wraps normalizer + actor MLP for ONNX export.

  No output activation — matches act_inference() in actor_critic.py which
  returns raw actor output directly. Action clamping / rescaling is done
  downstream in each task's action processing.
  """

  def __init__(self, normalizer: nn.Module, actor: nn.Module):
    super().__init__()
    self.normalizer = normalizer
    self.actor = actor

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return self.actor(self.normalizer(x))


def _load_yaml(path: str) -> dict[str, Any] | None:
  """Load YAML; strip python tags so untrusted run dirs cannot trigger
  arbitrary object construction via yaml.unsafe_load."""
  if not os.path.exists(path):
    return None
  with open(path) as f:
    text = f.read()
  sanitized = re.sub(r"!!python/[^\s]+", "", text)
  try:
    data = yaml.safe_load(sanitized)
  except yaml.YAMLError:
    return None
  return data if isinstance(data, dict) else None


def _infer_architecture_from_state_dict(state_dict: dict[str, Any]) -> dict[str, Any]:
  """Infer minimal actor shape information from checkpoint weights."""
  actor_weights: dict[int, torch.Size] = {}
  for key, value in state_dict.items():
    if not key.endswith(".weight"):
      continue
    if key.startswith("mlp."):
      parts = key.split(".")
      if len(parts) >= 3 and parts[1].isdigit():
        actor_weights[int(parts[1])] = value.shape
      continue
    if key.startswith("actor.mlp."):
      parts = key.split(".")
      if len(parts) >= 4 and parts[2].isdigit():
        actor_weights[int(parts[2])] = value.shape
      continue
    if key.startswith("actor."):
      parts = key.split(".")
      if len(parts) >= 3 and parts[1].isdigit():
        actor_weights[int(parts[1])] = value.shape

  if not actor_weights:
    raise ValueError("No actor weights found in checkpoint state_dict.")

  sorted_indices = sorted(actor_weights)
  last_weight = actor_weights[sorted_indices[-1]]
  return {
    "num_actor_obs": actor_weights[sorted_indices[0]][1],
    "hidden_dims": [actor_weights[idx][0] for idx in sorted_indices[:-1]],
    "actor_output_dim": last_weight[0],
  }


def _trusted_distribution_name(distribution_cfg: Any) -> str:
  """Return ``class_name`` of an agent.yaml ``distribution_cfg`` if it is trusted."""
  name = (
    distribution_cfg.get("class_name") if isinstance(distribution_cfg, dict) else None
  )
  if name not in _TRUSTED_DISTRIBUTION_CLASSES:
    raise ValueError(
      f"Unsupported distribution class: {name!r}. "
      f"Supported: {', '.join(_TRUSTED_DISTRIBUTION_CLASSES)}."
    )
  return name


def _build_architecture(
  agent_cfg: dict[str, Any] | None, state_dict: dict[str, Any]
) -> dict[str, Any]:
  """Build actor architecture from agent.yaml with state_dict fallback."""
  inferred = _infer_architecture_from_state_dict(state_dict)
  policy_cfg: dict[str, Any] = {}
  if isinstance(agent_cfg, dict):
    if isinstance(agent_cfg.get("policy"), dict):
      policy_cfg = agent_cfg["policy"]
    elif isinstance(agent_cfg.get("actor"), dict):
      actor_cfg = agent_cfg["actor"]
      policy_cfg = {
        "actor_hidden_dims": actor_cfg.get("hidden_dims"),
        "activation": actor_cfg.get("activation"),
      }
      dist_cfg = actor_cfg.get("distribution_cfg")
      if isinstance(dist_cfg, dict):
        class_name = _trusted_distribution_name(dist_cfg)
        if (
          "HeteroscedasticGaussianDistribution" in class_name
          or "SoftplusGaussianDistribution" in class_name
        ):
          policy_cfg["state_dependent_std"] = True

  state_dependent_std = bool(policy_cfg.get("state_dependent_std", False))
  actor_output_dim = inferred["actor_output_dim"]
  if state_dependent_std:
    if actor_output_dim % 2 != 0:
      raise ValueError(
        "state_dependent_std=True but actor output dim is odd: "
        f"{actor_output_dim}. Expected 2 * num_actions."
      )
    num_actions = actor_output_dim // 2
    output_dim: int | list[int] = [2, num_actions]
  else:
    num_actions = actor_output_dim
    output_dim = num_actions

  hidden_dims = policy_cfg.get("actor_hidden_dims", inferred["hidden_dims"])
  if not isinstance(hidden_dims, (list, tuple)) or not hidden_dims:
    raise ValueError(f"Invalid actor_hidden_dims in agent config: {hidden_dims!r}.")

  num_actor_obs = inferred["num_actor_obs"]
  if "actor_obs_normalizer._mean" in state_dict:
    num_actor_obs = int(state_dict["actor_obs_normalizer._mean"].numel())
  elif "obs_normalizer._mean" in state_dict:
    num_actor_obs = int(state_dict["obs_normalizer._mean"].numel())

  return {
    "num_actor_obs": num_actor_obs,
    "hidden_dims": list(hidden_dims),
    "num_actions": num_actions,
    "actor_output_dim": output_dim,
    "activation": policy_cfg.get("activation", "elu"),
    "state_dependent_std": state_dependent_std,
  }


def _build_recurrent_actor(
  agent_cfg: dict[str, Any] | None, state_dict: dict[str, Any]
) -> RNNModel | None:
  """Strictly reconstruct a modern GRU actor without creating a training env."""
  if any("memory_a.rnn" in key or "memory_s.rnn" in key for key in state_dict):
    raise ValueError(
      "Unsupported legacy recurrent checkpoint (memory_a/memory_s). "
      "Standalone GRU export requires a modern RNNModel actor_state_dict."
    )

  actor_cfg = agent_cfg.get("actor", {}) if isinstance(agent_cfg, dict) else {}
  if not isinstance(actor_cfg, dict):
    actor_cfg = {}
  class_name = actor_cfg.get("class_name", "RNNModel")
  recurrent_classes = {
    "RNNModel",
    "rsl_rl.models:RNNModel",
    "rsl_rl.models.rnn_model:RNNModel",
  }
  has_recurrent_state = any(
    key.removeprefix("actor.").startswith("rnn.") for key in state_dict
  )
  if not (
    has_recurrent_state
    or actor_cfg.get("rnn_type") is not None
    or actor_cfg.get("class_name") in recurrent_classes
  ):
    return None
  if not actor_cfg:
    raise ValueError(
      "Modern recurrent export requires actor config in params/agent.yaml."
    )
  if class_name not in recurrent_classes:
    raise ValueError(f"Unsupported recurrent actor class: {class_name!r}.")
  rnn_type = str(actor_cfg.get("rnn_type", "")).lower()
  if rnn_type != "gru":
    raise ValueError(f"Only GRU recurrent export is supported, got {rnn_type!r}.")
  for key, default in (("rnn_hidden_dim", 256), ("rnn_num_layers", 1)):
    value = actor_cfg.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
      raise ValueError(f"{key} must be a positive integer, got {value!r}.")

  if any(key.startswith("actor.rnn.") for key in state_dict):
    actor_state = {
      key.removeprefix("actor."): value
      for key, value in state_dict.items()
      if key.startswith("actor.")
    }
  else:
    actor_state = state_dict
  input_weight = actor_state.get("rnn.rnn.weight_ih_l0")
  if not isinstance(input_weight, torch.Tensor) or input_weight.ndim != 2:
    raise ValueError("Modern GRU checkpoint is missing rnn.rnn.weight_ih_l0.")
  num_actor_obs = input_weight.shape[1]
  head_output_dim = _infer_architecture_from_state_dict(actor_state)["actor_output_dim"]

  kwargs = copy.deepcopy(actor_cfg)
  kwargs.pop("class_name", None)
  if kwargs.get("cnn_cfg") is None:
    kwargs.pop("cnn_cfg", None)
  kwargs["rnn_type"] = rnn_type
  distribution_cfg = kwargs.get("distribution_cfg")
  outputs_per_action = 1
  if distribution_cfg is not None:
    dist_name = _trusted_distribution_name(distribution_cfg)
    dist_kwargs = copy.deepcopy(distribution_cfg)
    del dist_kwargs["class_name"]
    dist_class = resolve_callable(dist_name)
    distribution = dist_class(1, **dist_kwargs)
    input_dim = distribution.input_dim
    outputs_per_action = (
      input_dim if isinstance(input_dim, int) else math.prod(input_dim)
    )
  if head_output_dim % outputs_per_action:
    raise ValueError(
      f"Actor head width {head_output_dim} is incompatible with its distribution "
      f"({outputs_per_action} outputs per action)."
    )

  obs_groups = agent_cfg.get("obs_groups", {"actor": ["policy"]})
  actor_groups = obs_groups.get("actor") if isinstance(obs_groups, dict) else None
  if (
    not isinstance(actor_groups, (list, tuple))
    or len(actor_groups) != 1
    or not isinstance(actor_groups[0], str)
  ):
    raise ValueError(
      "Standalone recurrent export requires exactly one actor observation group "
      "in params/agent.yaml."
    )
  obs = TensorDict(
    {actor_groups[0]: torch.zeros(1, num_actor_obs, dtype=torch.float32)},
    batch_size=[1],
  )
  actor = RNNModel(
    obs=obs,
    obs_groups={"actor": list(actor_groups)},
    obs_set="actor",
    output_dim=head_output_dim // outputs_per_action,
    **kwargs,
  )
  actor.load_state_dict(actor_state, strict=True)
  return actor.float().eval()


def _recurrent_config(actor: RNNModel) -> dict[str, Any]:
  return {
    "rnn_type": "gru",
    "hidden_size": actor.rnn.rnn.hidden_size,
    "num_layers": actor.rnn.rnn.num_layers,
    "input_name": "h_in",
    "output_name": "h_out",
  }


def _recurrent_episode_length_s(env_cfg: dict[str, Any] | None) -> float:
  value = env_cfg.get("episode_length_s") if isinstance(env_cfg, dict) else None
  if (
    isinstance(value, bool)
    or not isinstance(value, (int, float))
    or not math.isfinite(value)
    or value <= 0
  ):
    raise ValueError(
      "GRU export requires a positive finite episode_length_s in params/env.yaml."
    )
  return float(value)


def _verify_export(onnx_path: str) -> None:
  print("\nVerification:")
  session = ort.InferenceSession(onnx_path)
  inputs = session.get_inputs()
  for node in inputs:
    print(f"  input:  {node.name} {node.shape} {node.type}")
  for node in session.get_outputs():
    print(f"  output: {node.name} {node.shape} {node.type}")
  feeds = {node.name: np.zeros(node.shape, dtype=np.float32) for node in inputs}
  actions = session.run(None, feeds)[0]
  print(f"  zero-input actions: {actions.tolist()}")
  print(f"  zero-input max|output|: {np.max(np.abs(actions)):.6f}")


def _check_unsupported(
  state_dict: dict[str, Any], arch: dict[str, Any], agent_cfg: dict[str, Any] | None
) -> None:
  """Check for unsupported checkpoint configurations."""
  rnn_keys = [k for k in state_dict if "memory_a.rnn" in k or "memory_s.rnn" in k]
  if rnn_keys:
    raise ValueError(
      "Unsupported legacy recurrent checkpoint (memory_a/memory_s). "
      "Use a modern RNNModel actor_state_dict for standalone GRU export."
    )

  policy_cfg = agent_cfg.get("policy", {}) if isinstance(agent_cfg, dict) else {}
  class_name = policy_cfg.get("class_name")
  if class_name not in (None, "ActorCritic"):
    raise ValueError(f"Unsupported policy class for standalone export: {class_name!r}.")


def _resolve_export_state_dict(checkpoint: dict[str, Any]) -> dict[str, Any]:
  """Resolve the actor state_dict from a supported checkpoint layout."""
  if not isinstance(checkpoint, dict):
    raise TypeError(f"Unsupported checkpoint type: {type(checkpoint)!r}")
  if isinstance(checkpoint.get("model_state_dict"), dict):
    return checkpoint["model_state_dict"]
  if isinstance(checkpoint.get("actor_state_dict"), dict):
    return checkpoint["actor_state_dict"]
  if any(
    k.startswith(("actor.", "mlp.", "rnn.", "memory_a.", "memory_s."))
    for k in checkpoint
  ):
    return checkpoint
  raise KeyError(
    "Could not resolve actor state_dict from checkpoint. "
    f"Available top-level keys: {list(checkpoint.keys())[:20]}"
  )


def _extract_normalizer_state_dict(state_dict: dict[str, Any]) -> dict[str, Any]:
  if any(k.startswith("actor_obs_normalizer.") for k in state_dict):
    return {
      k.removeprefix("actor_obs_normalizer."): v
      for k, v in state_dict.items()
      if k.startswith("actor_obs_normalizer.")
    }
  if any(k.startswith("obs_normalizer.") for k in state_dict):
    return {
      k.removeprefix("obs_normalizer."): v
      for k, v in state_dict.items()
      if k.startswith("obs_normalizer.")
    }
  return {}


def _extract_actor_mlp_state_dict(state_dict: dict[str, Any]) -> dict[str, Any]:
  actor_state: dict[str, Any] = {}
  for key, value in state_dict.items():
    k = key
    if k.startswith("actor."):
      k = k.removeprefix("actor.")
    if k.startswith("mlp."):
      k = k.removeprefix("mlp.")
    if k.startswith("obs_normalizer.") or k.startswith("distribution."):
      continue
    if re.match(r"^\d+\.(weight|bias)$", k):
      actor_state[k] = value
  return actor_state


def _get_policy_history_length(policy_obs_cfg: dict[str, Any]) -> int | None:
  group_history = policy_obs_cfg.get("history_length")
  if group_history is not None:
    return int(group_history)

  terms = policy_obs_cfg.get("terms", {})
  if not isinstance(terms, dict) or not terms:
    return None

  term_histories = []
  for term_cfg in terms.values():
    if isinstance(term_cfg, dict):
      term_histories.append(int(term_cfg.get("history_length", 0) or 0))
  return max(term_histories, default=None)


def _infer_control_config(env_cfg: dict[str, Any]) -> dict[str, Any]:
  config: dict[str, Any] = {}

  actions = env_cfg.get("actions", {})
  joint_action_cfg = None
  if isinstance(actions, dict):
    for term_cfg in actions.values():
      if isinstance(term_cfg, dict):
        joint_action_cfg = term_cfg
        break

  if isinstance(joint_action_cfg, dict):
    if all(
      key in joint_action_cfg for key in ("command_name", "residual_clip", "alpha")
    ):
      # Reference-relative actions use different fields from reorient actions.
      return {
        "control_mode": "reference_residual",
        "action_scale": joint_action_cfg["scale"],
        "action_residual_clip": joint_action_cfg["residual_clip"],
        "action_ema_alpha": joint_action_cfg["alpha"],
      }
    action_scale = joint_action_cfg.get("action_scale")
    ema_alpha = joint_action_cfg.get("ema_alpha")
    warmup_time_s = joint_action_cfg.get("warmup_time_s")

    if action_scale is not None:
      config["action_scale"] = action_scale
    if ema_alpha is not None:
      config["ema_alpha"] = ema_alpha
    if warmup_time_s is not None:
      config["warmup_time_s"] = warmup_time_s

    if ema_alpha is not None:
      config["control_mode"] = "absolute"
    elif action_scale is not None:
      config["control_mode"] = "absolute"
    else:
      config["control_mode"] = "joint_limits"
  else:
    config["control_mode"] = "unknown"

  return config


def _is_reorient_env_cfg(env_cfg: dict[str, Any] | None) -> bool:
  if not isinstance(env_cfg, dict):
    return False
  commands = env_cfg.get("commands")
  if isinstance(commands, dict) and "reorient_command" in commands:
    return True
  observations = env_cfg.get("observations")
  if isinstance(observations, dict):
    policy_obs = observations.get("policy")
    if isinstance(policy_obs, dict):
      terms = policy_obs.get("terms")
      if isinstance(terms, dict) and "cube_ori_error" in terms:
        return True
  return False


def _build_config(run_dir: str, env_cfg: dict[str, Any] | None) -> dict[str, Any]:
  """Build task-aware config.json from params/env.yaml and the gain record."""
  if not isinstance(env_cfg, dict):
    raise ValueError(
      f"Cannot build config.json for {run_dir}: "
      "params/env.yaml is missing or could not be parsed"
    )

  config: dict[str, Any] = {}
  config.update(_infer_control_config(env_cfg))

  decimation = int(env_cfg.get("decimation", 5))
  sim_cfg = env_cfg.get("sim", {})
  timestep = 0.01
  if isinstance(sim_cfg, dict):
    mujoco_cfg = sim_cfg.get("mujoco", {})
    if isinstance(mujoco_cfg, dict) and "timestep" in mujoco_cfg:
      timestep = float(mujoco_cfg["timestep"])
    else:
      timestep = float(sim_cfg.get("timestep", 0.01))
  config["sim_dt"] = timestep
  config["ctrl_dt"] = decimation * timestep

  observations = env_cfg.get("observations", {})
  if isinstance(observations, dict):
    policy_obs = observations.get("policy", {})
    if isinstance(policy_obs, dict):
      history_len = _get_policy_history_length(policy_obs)
      if history_len is not None:
        config["history_len"] = history_len

  if config.get("control_mode") == "reference_residual":
    expected_joints: list[str] | None = None
    actions = env_cfg.get("actions")
    commands = env_cfg.get("commands")
    if isinstance(actions, dict) and isinstance(commands, dict):
      for term_cfg in actions.values():
        if isinstance(term_cfg, dict):
          command_name = term_cfg.get("command_name")
          if isinstance(command_name, str):
            cmd_cfg = commands.get(command_name)
            if isinstance(cmd_cfg, dict):
              joint_names = cmd_cfg.get("joint_names")
              if (
                isinstance(joint_names, (list, tuple))
                and joint_names
                and all(isinstance(name, str) for name in joint_names)
              ):
                expected_joints = list(joint_names)
          break
    joint_order, gains = recorded_gain_record(run_dir, expected_joints)
    config["joint_order"] = joint_order
    config.update(gains)

  return config


def _config_path_for(onnx_path: str) -> str:
  if os.path.basename(onnx_path) == "policy.onnx":
    return os.path.join(os.path.dirname(onnx_path), "config.json")
  return onnx_path + ".config.json"


def main(argv: list[str] | None = None) -> None:
  parser = argparse.ArgumentParser(description="Export policy checkpoint to ONNX")
  parser.add_argument("checkpoint", help="Path to model_*.pt checkpoint file")
  parser.add_argument("--filename", default="policy.onnx", help="Output ONNX filename")
  args = parser.parse_args(argv)

  checkpoint_path = args.checkpoint
  if not os.path.exists(checkpoint_path):
    print(f"Error: checkpoint not found: {checkpoint_path}")
    sys.exit(1)

  run_dir = os.path.dirname(checkpoint_path)
  env_cfg = _load_yaml(os.path.join(run_dir, "params", "env.yaml"))
  if _is_reorient_env_cfg(env_cfg):
    from wuji_mjlab.tasks.reorient.tooling import onnx_export_core

    onnx_export_core.main(argv)
    return

  agent_cfg = _load_yaml(os.path.join(run_dir, "params", "agent.yaml"))
  config = _build_config(run_dir, env_cfg)

  print(f"Loading checkpoint: {checkpoint_path}")
  ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
  state_dict = _resolve_export_state_dict(ckpt)

  recurrent_actor = _build_recurrent_actor(agent_cfg, state_dict)
  if recurrent_actor is not None:
    episode_length_s = _recurrent_episode_length_s(env_cfg)
    exporter = recurrent_actor.as_onnx().eval()
    dummy_input = exporter.get_dummy_inputs()
    input_names = exporter.input_names
    output_names = exporter.output_names
    print(f"Recurrent architecture: {_recurrent_config(recurrent_actor)}")
  else:
    arch = _build_architecture(agent_cfg, state_dict)
    print("Inferred architecture:")
    print(f"  num_actor_obs: {arch['num_actor_obs']}")
    print(f"  hidden_dims:   {arch['hidden_dims']}")
    print(f"  num_actions:   {arch['num_actions']}")
    print(f"  activation:    {arch['activation']}")

    _check_unsupported(state_dict, arch, agent_cfg)

    norm_state = _extract_normalizer_state_dict(state_dict)
    has_normalizer = bool(norm_state)
    if has_normalizer:
      normalizer = EmpiricalNormalization(arch["num_actor_obs"])
      normalizer.load_state_dict(norm_state)
      normalizer.eval()
      print("  normalizer:    EmpiricalNormalization (loaded)")
    else:
      normalizer = nn.Identity()
      print("  normalizer:    Identity (none in checkpoint)")

    actor = MLP(
      input_dim=arch["num_actor_obs"],
      output_dim=arch["actor_output_dim"],
      hidden_dims=arch["hidden_dims"],
      activation=arch["activation"],
    )
    actor_state = _extract_actor_mlp_state_dict(state_dict)
    actor.load_state_dict(actor_state)
    actor.eval()

    if arch["state_dependent_std"]:
      actor = nn.Sequential(
        actor,
        HeteroscedasticGaussianDistribution(
          arch["actor_output_dim"][1]
        ).as_deterministic_output_module(),
      )
    exporter = _StandaloneExporter(normalizer, actor)
    exporter.eval()
    dummy_input = torch.zeros(1, arch["num_actor_obs"])
    input_names = ["obs"]
    output_names = ["actions"]

  onnx_path = os.path.join(run_dir, args.filename)
  print(f"\nExporting to: {onnx_path}")
  torch.onnx.export(
    exporter,
    dummy_input,
    onnx_path,
    export_params=True,
    opset_version=_ONNX_OPSET_VERSION,
    input_names=input_names,
    output_names=output_names,
    dynamic_axes={},
    dynamo=False,
  )

  data_path = onnx_path + ".data"
  if os.path.exists(data_path):
    model = onnx.load(onnx_path, load_external_data=True)
    onnx.save(model, onnx_path, save_as_external_data=False)
    os.remove(data_path)
    print("  Merged external data into single file")

  _verify_export(onnx_path)

  if recurrent_actor is not None:
    config["recurrent"] = _recurrent_config(recurrent_actor)
    config["episode_length_s"] = episode_length_s
  config_path = _config_path_for(onnx_path)
  with open(config_path, "w") as f:
    json.dump(config, f, indent=2)
  print(f"\nGenerated config: {config_path}")
  print(f"  {json.dumps(config)}")

  print("\nDone.")


if __name__ == "__main__":
  main()
