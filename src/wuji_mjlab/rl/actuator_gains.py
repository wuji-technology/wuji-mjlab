# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
"""Actuator gains of a trained policy: recorded at training, exported from the record.

``params/env.yaml`` names a run's actuator structure but not its gain values, and
the current code may define other gains than the ones the run trained with.
Training therefore records the gains of the simulation model it uses in
``params/actuator_gains.yaml``, and the exporters write exactly those gains into
``config.json``; a run without the record cannot be exported.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import mujoco
import yaml

if TYPE_CHECKING:
  from mjlab.scene import Scene

GAIN_CONFIG_KEYS = ("kp_nm_per_rad", "kd_nm_s_per_rad", "torque_limit_nm")

ROBOT_ENTITY = "robot"
GAIN_RECORD_FILENAME = "actuator_gains.yaml"


def actuator_gain_config(
  model: mujoco.MjModel, joint_order: Sequence[str]
) -> dict[str, list[float]]:
  """Read per-joint position-servo gains and torque limits in physical units.

  Every joint in ``joint_order`` must be driven by exactly one fixed-gain
  affine-bias (position) joint actuator with a symmetric force range, so that
  ``kp``/``kd`` are N*m/rad and N*m*s/rad and the limit is in N*m.
  """
  actuator_by_joint: dict[int, list[int]] = {}
  for a in range(model.nu):
    if model.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_JOINT:
      actuator_by_joint.setdefault(int(model.actuator_trnid[a, 0]), []).append(a)

  kp: list[float] = []
  kd: list[float] = []
  torque_limit: list[float] = []
  for name in joint_order:
    joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
    if joint_id < 0:
      raise ValueError(f"Joint {name!r} is not in the model")
    actuators = actuator_by_joint.get(joint_id, [])
    if len(actuators) != 1:
      raise ValueError(
        f"Joint {name!r} must have exactly one joint actuator, found {len(actuators)}"
      )
    a = actuators[0]
    label = f"Joint {name!r} actuator {model.actuator(a).name!r}"

    if model.actuator_gaintype[a] != mujoco.mjtGain.mjGAIN_FIXED:
      raise ValueError(f"{label}: gaintype must be fixed")
    if model.actuator_biastype[a] != mujoco.mjtBias.mjBIAS_AFFINE:
      raise ValueError(f"{label}: biastype must be affine (position servo)")
    gain = float(model.actuator_gainprm[a, 0])
    bias_pos = float(model.actuator_biasprm[a, 1])
    bias_vel = float(model.actuator_biasprm[a, 2])
    if bias_pos != -gain:
      raise ValueError(
        f"{label}: biasprm[1]={bias_pos!r} must equal -gainprm[0]={-gain!r}"
      )
    if not gain > 0:
      raise ValueError(f"{label}: gainprm[0]={gain!r} must be positive")
    if not -bias_vel > 0:
      raise ValueError(f"{label}: biasprm[2]={bias_vel!r} must be negative")
    if not model.actuator_forcelimited[a]:
      raise ValueError(f"{label}: force limit is not enabled")
    low, high = (float(v) for v in model.actuator_forcerange[a])
    if low != -high or not high > 0:
      raise ValueError(
        f"{label}: force range ({low!r}, {high!r}) must be symmetric and non-empty"
      )

    limit = high
    if model.jnt_actfrclimited[joint_id]:
      # MuJoCo clamps the actuator force and then the joint's actuator force;
      # the firmware has a single limit, so export the one that takes effect.
      limit = min(limit, float(model.jnt_actfrcrange[joint_id, 1]))
    kp.append(gain)
    kd.append(-bias_vel)
    torque_limit.append(limit)

  return {
    GAIN_CONFIG_KEYS[0]: kp,
    GAIN_CONFIG_KEYS[1]: kd,
    GAIN_CONFIG_KEYS[2]: torque_limit,
  }


def gain_record_path(run_dir: str | Path) -> Path:
  return Path(run_dir) / "params" / GAIN_RECORD_FILENAME


def write_gain_record(
  scene: Scene,
  model: mujoco.MjModel,
  run_dir: str | Path,
  entity_name: str = ROBOT_ENTITY,
) -> Path:
  """Record the gains of ``entity_name``'s actuated joints in the simulation model.

  ``model`` is the compiled scene model before domain randomization, so the
  record holds nominal gains. Joints are named as the entity names them (without
  the scene's ``<entity_name>/`` prefix), in the entity's joint order.
  """
  _, joint_names = scene[entity_name].find_joints_by_actuator_names((".*",))
  if not joint_names:
    raise ValueError(f"Entity {entity_name!r} has no actuated joints")
  gains = actuator_gain_config(model, [f"{entity_name}/{name}" for name in joint_names])
  path = gain_record_path(run_dir)
  path.parent.mkdir(parents=True, exist_ok=True)
  path.write_text(
    "# Gains of the simulation model this run trained with, before domain\n"
    "# randomization. Exports write these gains into config.json.\n"
    + yaml.safe_dump({"joint_order": joint_names, **gains}, sort_keys=False)
  )
  return path


def recorded_gain_record(
  run_dir: str | Path,
  expected_joint_order: Sequence[str] | None = None,
) -> tuple[list[str], dict[str, list[float]]]:
  """Return the recorded ``(joint_order, gains)`` from ``params/actuator_gains.yaml``.

  Raises if the run has no record, the record is malformed, or
  ``expected_joint_order`` is provided and does not match the recorded order.
  """
  path = gain_record_path(run_dir)
  if not path.is_file():
    raise FileNotFoundError(
      f"This run has no gain record ({path}): checkpoints trained before this "
      "release have none and cannot be exported. Use a policy from this "
      "release's asset bundle, or retrain with this version's code."
    )
  try:
    with open(path) as f:
      record = yaml.safe_load(f)
  except yaml.YAMLError as exc:
    raise ValueError(f"{path}: not valid YAML: {exc}") from exc
  if not isinstance(record, dict):
    raise ValueError(
      f"{path}: expected a mapping with joint_order and {', '.join(GAIN_CONFIG_KEYS)}"
    )

  joints = record.get("joint_order")
  if not (
    isinstance(joints, list) and joints and all(isinstance(j, str) for j in joints)
  ):
    raise ValueError(f"{path}: joint_order must be a non-empty list of joint names")
  gains: dict[str, list[float]] = {}
  for key in GAIN_CONFIG_KEYS:
    values = record.get(key)
    if not (
      isinstance(values, list)
      and len(values) == len(joints)
      and all(
        isinstance(v, (int, float))
        and not isinstance(v, bool)
        and math.isfinite(v)
        and v > 0
        for v in values
      )
    ):
      raise ValueError(
        f"{path}: {key} must hold one finite positive number per joint in joint_order"
      )
    gains[key] = [float(v) for v in values]
  if expected_joint_order is not None and joints != list(expected_joint_order):
    raise ValueError(
      f"{path}: recorded joint_order {joints} differs from the policy's "
      f"joint_order {list(expected_joint_order)}"
    )
  return list(joints), gains


def recorded_gain_config(
  run_dir: str | Path, joint_order: Sequence[str]
) -> dict[str, list[float]]:
  """Return the gains the run recorded, as the ``config.json`` gain fields.

  Raises if the run has no record, the record is malformed, or its joint order
  is not ``joint_order``, the order of the policy's action vector.
  """
  return recorded_gain_record(run_dir, joint_order)[1]
