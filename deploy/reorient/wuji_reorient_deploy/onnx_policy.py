# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
"""ONNX policy runner with model-intrinsic config and robot identity checks."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import onnxruntime as ort

from .constants import Constants, joint_names, load_constants

POLICY_SCHEMA = 1
POLICY_IDENTITY_KEY = "wuji_policy_identity"
POLICY_IDENTITY_FIELDS = (
  "policy_schema",
  "hand_gen",
  "robot_mjcf",
  "joint_order",
  "default_joint_pos",
  "default_joint_pos_source",
  "obs_term_names",
)

HAND2_GAIN_FIELDS = ("kp_nm_per_rad", "kd_nm_s_per_rad", "torque_limit_nm")


@dataclass(frozen=True, eq=False)
class Hand2Gains:
  """Per-joint MIT_V2 gains and torque limits of a WUJI Hand 2 policy, in joint order."""

  kp: np.ndarray  # N*m/rad
  kd: np.ndarray  # N*m*s/rad
  torque_limit: np.ndarray  # N*m

  def summary(self) -> str:
    """Min-max range of each quantity with its unit, for startup logs."""
    return (
      f"kp[{self.kp.min():.3f}-{self.kp.max():.3f}] N*m/rad, "
      f"kd[{self.kd.min():.4f}-{self.kd.max():.4f}] N*m*s/rad, "
      f"torque_limit[{self.torque_limit.min():.3f}-{self.torque_limit.max():.3f}] N*m"
    )


class ONNXPolicy:
  """Run a deployed ONNX policy with its model-specific configuration."""

  def __init__(
    self,
    onnx_path: str,
    constants: Constants,
    config_path: str | None = None,
    *,
    hand_side: str = "right",
  ):
    """Load and validate an ONNX policy and its deployment configuration."""
    self.onnx_path = str(onnx_path)
    self.config_path, self.config = self._load_config(config_path)
    history_length = self.config.get("history_len", constants.history_length)
    if type(history_length) is not int or history_length < 1:
      raise ValueError(f"history_len must be a positive integer, got {history_length!r}")
    constants = replace(
      constants,
      history_length=history_length,
      obs_dim=history_length * sum(dim for _, dim in constants.obs_terms),
    )
    self.constants = constants
    self.hand_side = hand_side
    self.recurrent = self._load_recurrent()
    session_options = ort.SessionOptions()
    session_options.intra_op_num_threads = 2
    session_options.inter_op_num_threads = 1
    self.session = ort.InferenceSession(
      self.onnx_path, sess_options=session_options, providers=["CPUExecutionProvider"]
    )
    self._hidden: np.ndarray | None = None
    self._validate_model_io()

    self.identity = self._load_identity()
    self._validate_policy_identity(self.identity)

    if self.config.get("control_mode", "absolute") != "absolute":
      raise ValueError("Only control_mode='absolute' is supported")

  def _load_recurrent(self) -> dict[str, Any] | None:
    if "recurrent" not in self.config:
      return None
    spec = self.config["recurrent"]
    fields = {"rnn_type", "hidden_size", "num_layers", "input_name", "output_name"}
    if not isinstance(spec, dict) or set(spec) != fields:
      raise ValueError(f"recurrent must be an object with exactly {sorted(fields)}")
    if spec["rnn_type"] != "gru":
      raise ValueError(f"Unsupported recurrent rnn_type: {spec['rnn_type']!r}; expected 'gru'")
    for field in ("hidden_size", "num_layers"):
      if type(spec[field]) is not int or spec[field] < 1:
        raise ValueError(f"recurrent {field} must be a positive integer, got {spec[field]!r}")
    if spec["input_name"] != "h_in" or spec["output_name"] != "h_out":
      raise ValueError("recurrent input_name/output_name must be 'h_in'/'h_out'")
    return dict(spec)

  def _validate_model_io(self) -> None:
    inputs, outputs = self.session.get_inputs(), self.session.get_outputs()
    if self.recurrent is None:
      if len(inputs) != 1 or len(outputs) != 1:
        raise ValueError("ONNX without a recurrent config must have one input and one output")
      self._in, self._out = inputs[0].name, outputs[0].name
      in_dim, out_dim = inputs[0].shape[-1], outputs[0].shape[-1]
      if in_dim != self.constants.obs_dim or out_dim != self.constants.action_dim:
        raise ValueError(
          f"ONNX IO ({in_dim}->{out_dim}) != expected "
          f"({self.constants.obs_dim}->{self.constants.action_dim})"
        )
      return

    hidden_shape = [self.recurrent["num_layers"], 1, self.recurrent["hidden_size"]]
    expected_inputs = {
      "obs": [1, self.constants.obs_dim],
      self.recurrent["input_name"]: hidden_shape,
    }
    expected_outputs = {
      "actions": [1, self.constants.action_dim],
      self.recurrent["output_name"]: hidden_shape,
    }
    for label, actual, expected in (
      ("inputs", inputs, expected_inputs), ("outputs", outputs, expected_outputs),
    ):
      names = [value.name for value in actual]
      if len(names) != len(expected) or set(names) != set(expected):
        raise ValueError(f"ONNX {label} {names} != recurrent contract {list(expected)}")
      for value in actual:
        if value.type != "tensor(float)" or value.shape != expected[value.name]:
          raise ValueError(
            f"ONNX {label} {value.name!r}: {value.type} {value.shape} != "
            f"tensor(float) {expected[value.name]}"
          )
    self._in, self._out = "obs", "actions"
    self._hidden = np.zeros(hidden_shape, dtype=np.float32)

  def _load_config(self, config_path: str | None) -> tuple[str, dict[str, Any]]:
    for cand in (
      config_path,
      self.onnx_path + ".config.json",
      os.path.join(os.path.dirname(self.onnx_path), "config.json"),
    ):
      if cand and os.path.exists(cand):
        with open(cand) as f:
          return cand, json.load(f)
    raise FileNotFoundError(
      f"No config sidecar for {self.onnx_path}: expected "
      f"{self.onnx_path}.config.json or config.json beside it. "
      "The exporter writes this; without it control params "
      "(action_scale, ctrl_dt, ema_alpha, ...) are unknown."
    )

  def _load_identity(self) -> dict[str, Any]:
    metadata_map = self.session.get_modelmeta().custom_metadata_map
    metadata_identity: dict[str, Any] | None = None
    if POLICY_IDENTITY_KEY in metadata_map:
      raw_identity = metadata_map[POLICY_IDENTITY_KEY]
      try:
        decoded_identity = json.loads(raw_identity)
      except (TypeError, json.JSONDecodeError) as exc:
        raise ValueError(
          f"Invalid {POLICY_IDENTITY_KEY!r} JSON in ONNX metadata"
        ) from exc
      if not isinstance(decoded_identity, dict):
        raise ValueError(
          f"Invalid {POLICY_IDENTITY_KEY!r} in ONNX metadata: expected an object"
        )
      metadata_identity = self._identity_from_mapping(
        decoded_identity, "ONNX metadata"
      )
      if metadata_identity is None:
        raise self._missing_identity_error("ONNX identity metadata is empty")

    sidecar_identity = self._identity_from_mapping(self.config, "config.json")
    if (
      metadata_identity is not None
      and sidecar_identity is not None
      and metadata_identity != sidecar_identity
    ):
      raise ValueError(
        "Policy identity disagreement: ONNX metadata and config.json contain "
        "different signatures; the sidecar may have been replaced"
      )

    identity = metadata_identity or sidecar_identity
    if identity is None:
      raise self._missing_identity_error(
        "Policy identity is absent from ONNX metadata and config.json"
      )
    return identity

  def _identity_from_mapping(
    self, mapping: dict[str, Any], source: str
  ) -> dict[str, Any] | None:
    present = [field for field in POLICY_IDENTITY_FIELDS if field in mapping]
    if not present:
      return None
    missing = [field for field in POLICY_IDENTITY_FIELDS if field not in mapping]
    if missing:
      raise self._missing_identity_error(
        f"{source} has an incomplete policy identity; missing {missing}"
      )
    identity = {field: mapping[field] for field in POLICY_IDENTITY_FIELDS}
    self._validate_identity_shape(identity, source)
    return identity

  def _validate_identity_shape(
    self, identity: dict[str, Any], source: str
  ) -> None:
    if (
      type(identity["policy_schema"]) is not int
      or identity["policy_schema"] != POLICY_SCHEMA
    ):
      raise ValueError(
        f"Unsupported policy_schema in {source}: "
        f"{identity['policy_schema']!r}; expected {POLICY_SCHEMA}"
      )
    if type(identity["hand_gen"]) is not int or identity["hand_gen"] not in (1, 2):
      raise ValueError(f"Invalid diagnostic hand_gen in {source}: {identity['hand_gen']!r}")
    if not isinstance(identity["robot_mjcf"], str) or not identity["robot_mjcf"]:
      raise ValueError(f"Invalid robot_mjcf in {source}: expected a non-empty string")

    recorded_order = identity["joint_order"]
    if (
      not isinstance(recorded_order, list)
      or len(recorded_order) != self.constants.num_joints
      or not all(isinstance(name, str) for name in recorded_order)
    ):
      raise ValueError(
        f"Invalid joint_order in {source}: expected "
        f"{self.constants.num_joints} joint names"
      )

    recorded_default = identity["default_joint_pos"]
    try:
      default_values = np.asarray(recorded_default, dtype=np.float64)
    except (TypeError, ValueError) as exc:
      raise ValueError(
        f"Invalid default_joint_pos in {source}: expected numeric values"
      ) from exc
    if (
      not isinstance(recorded_default, list)
      or default_values.shape != (self.constants.num_joints,)
      or not np.all(np.isfinite(default_values))
    ):
      raise ValueError(
        f"Invalid default_joint_pos in {source}: expected "
        f"{self.constants.num_joints} finite values"
      )

    if (
      not isinstance(identity["default_joint_pos_source"], str)
      or not identity["default_joint_pos_source"]
    ):
      raise ValueError(
        f"Invalid default_joint_pos_source in {source}: "
        "expected a non-empty string"
      )

    recorded_obs = identity["obs_term_names"]
    if (
      not isinstance(recorded_obs, list)
      or not recorded_obs
      or not all(isinstance(name, str) for name in recorded_obs)
    ):
      raise ValueError(f"Invalid obs_term_names in {source}: expected named terms")

  def _missing_identity_error(self, detail: str) -> ValueError:
    return ValueError(
      f"{detail}. This policy is unsafe to load without a semantic identity. "
      "Use a policy from this release's asset bundle, "
      "or train and export your own with this release's code."
    )

  def _constants_generation(self) -> int | None:
    for generation in (1, 2):
      try:
        candidate = load_constants(generation, self.hand_side)
      except ValueError:
        continue
      if (
        candidate.num_joints == self.constants.num_joints
        and candidate.action_dim == self.constants.action_dim
        and list(candidate.obs_terms) == list(self.constants.obs_terms)
        and np.allclose(
          candidate.default_joint_pos,
          self.constants.default_joint_pos,
          rtol=0,
          atol=1e-6,
        )
      ):
        return generation
    return None

  def _identity_matches(
    self, identity: dict[str, Any], constants: Constants
  ) -> bool:
    return (
      identity["joint_order"] == joint_names(self.hand_side)
      and np.allclose(
        np.asarray(identity["default_joint_pos"], dtype=np.float64),
        constants.default_joint_pos,
        rtol=0,
        atol=1e-6,
      )
      and identity["obs_term_names"] == [name for name, _ in constants.obs_terms]
    )

  def _validate_policy_identity(self, identity: dict[str, Any]) -> None:
    if self._identity_matches(identity, self.constants):
      return

    other_side = "left" if self.hand_side == "right" else "right"
    if identity["joint_order"] == joint_names(other_side):
      raise ValueError(
        f"Policy hand-side mismatch: recorded {other_side} policy, but deployment "
        f"uses --hand {self.hand_side}; use --hand {other_side}"
      )

    expected_generation = self._constants_generation()
    matching_generations = []
    for generation in (1, 2):
      try:
        candidate = load_constants(generation, self.hand_side)
      except ValueError:
        continue
      if self._identity_matches(identity, candidate):
        matching_generations.append(generation)
    if (
      expected_generation is not None
      and matching_generations
      and matching_generations[0] != expected_generation
    ):
      recorded_generation = matching_generations[0]
      raise ValueError(
        "Policy generation mismatch: this is semantically a "
        f"gen{recorded_generation} policy, but it was loaded with "
        f"gen{expected_generation} constants. The wrong policy file was "
        "selected; change --gen or use the matching model"
      )

    differences = self._identity_differences(identity)
    raise ValueError(
      "Policy constant drift: the recorded signature matches neither gen1 nor "
      "gen2 constants in this checkout. The training-side configuration "
      "changed; deployment constants must be synchronized. "
      f"Differences: {differences}"
    )

  def _identity_differences(self, identity: dict[str, Any]) -> str:
    differences: list[str] = []
    expected_order = joint_names(self.hand_side)
    recorded_order = identity["joint_order"]
    if recorded_order != expected_order:
      order_differences = [
        f"[{index}] recorded={recorded!r}, deploy={expected!r}"
        for index, (recorded, expected) in enumerate(
          zip(recorded_order, expected_order, strict=True)
        )
        if recorded != expected
      ]
      differences.append("joint_order " + ", ".join(order_differences[:4]))

    recorded_default = np.asarray(identity["default_joint_pos"], dtype=np.float64)
    expected_default = np.asarray(self.constants.default_joint_pos, dtype=np.float64)
    mismatch_indices = np.flatnonzero(
      ~np.isclose(recorded_default, expected_default, rtol=0, atol=1e-6)
    )
    if mismatch_indices.size:
      joint_differences = [
        f"{expected_order[index]}: recorded={recorded_default[index]:.9g}, "
        f"deploy={expected_default[index]:.9g}"
        for index in mismatch_indices[:4]
      ]
      differences.append("default_joint_pos " + ", ".join(joint_differences))

    expected_obs = [name for name, _ in self.constants.obs_terms]
    if identity["obs_term_names"] != expected_obs:
      differences.append(
        f"obs_term_names recorded={identity['obs_term_names']!r}, "
        f"deploy={expected_obs!r}"
      )
    return "; ".join(differences) or "semantic signature differs"

  def hand2_gains(self) -> Hand2Gains:
    """WUJI Hand 2 MIT_V2 gains and torque limits recorded in the policy config."""
    missing = [key for key in HAND2_GAIN_FIELDS if key not in self.config]
    if missing:
      raise ValueError(
        f"policy package lacks the kp/kd gain fields ({', '.join(HAND2_GAIN_FIELDS)}); "
        "it predates MIT_V2 deployment. Use a policy from this release's asset bundle, "
        "or train and export your own with this release's code "
        f"(config: {self.config_path}; missing: {', '.join(missing)})"
      )
    kp, kd, torque_limit = (self._gain_vector(key) for key in HAND2_GAIN_FIELDS)
    return Hand2Gains(kp=kp, kd=kd, torque_limit=torque_limit)

  def _gain_vector(self, key: str) -> np.ndarray:
    count = self.constants.num_joints
    value = self.config[key]
    where = f"{self.config_path}: {key}"
    if not isinstance(value, list) or len(value) != count:
      got = f"a list of {len(value)}" if isinstance(value, list) else f"a {type(value).__name__}"
      raise ValueError(f"{where} must be a list of {count} numbers, got {got}")
    if not all(type(item) in (int, float) for item in value):
      raise ValueError(f"{where} must contain only numbers")
    vector = np.array(value, dtype=np.float64)
    bad = np.flatnonzero(~(np.isfinite(vector) & (vector > 0)))
    if bad.size:
      names = joint_names(self.hand_side)
      shown = ", ".join(f"{names[i]}={value[i]!r}" for i in bad[:4])
      more = f" (+{bad.size - 4} more)" if bad.size > 4 else ""
      raise ValueError(f"{where} must be finite and > 0, got {shown}{more}")
    vector.flags.writeable = False
    return vector

  def reset(self) -> None:
    """Clear episode memory; stateless policies have nothing to reset."""
    if self._hidden is not None:
      self._hidden.fill(0)

  def __call__(self, obs: np.ndarray) -> np.ndarray:
    """Run the policy on one observation vector."""
    x = np.asarray(obs, dtype=np.float32).reshape(1, self.constants.obs_dim)
    if self.recurrent is None:
      out = self.session.run([self._out], {self._in: x})[0]
    else:
      out, self._hidden = self.session.run(
        [self._out, self.recurrent["output_name"]],
        {self._in: x, self.recurrent["input_name"]: self._hidden},
      )
    return np.asarray(out, dtype=np.float64).reshape(self.constants.action_dim)
