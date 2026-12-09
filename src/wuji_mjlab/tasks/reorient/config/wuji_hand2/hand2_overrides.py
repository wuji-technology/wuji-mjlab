# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
"""Reorient task-layer overrides of the WUJI Hand 2 glove model.

The asset layer (``description.load_hand2_spec``) only renames and strips the
vendor MJCF; everything reorient-specific -- calibration rig, capsule collision
overlay, palm hull, physics defaults, gains and force limits -- is applied here by
``get_hand2_reorient_spec``.
"""

from __future__ import annotations

import mujoco

from wuji_mjlab.assets.objects.wuji_hand2_jig import WUJI_HAND2_JIG_MESH_DIR
from wuji_mjlab.assets.robots.wuji_hand2.palm_hull import merge_hand2_palm_cover_hull
from wuji_mjlab.tasks.reorient.config.wuji_hand2.hand2_constants import (
  HAND2_REORIENT_GEOM_DEFAULTS,
  hand2_jig_pose_in_mount,
  hand2_reorient_actuator_gains,
  hand2_reorient_capsules,
  hand2_reorient_force_limits,
  hand2_tag_pose_in_mount,
)


def apply_hand2_reorient_actuator_gains(
  spec: mujoco.MjSpec, hand_side: str = "right"
) -> mujoco.MjSpec:
  """Apply the WUJI Hand 2 gains measured for the reorient task."""
  gains = hand2_reorient_actuator_gains(hand_side)
  actuators = {actuator.name: actuator for actuator in spec.actuators}
  for joint_name, (kp, kv) in gains.items():
    actuator_name = f"{joint_name}_actuator"
    try:
      actuator = actuators[actuator_name]
    except KeyError as exc:
      raise ValueError(f"missing WUJI Hand 2 actuator {actuator_name!r}") from exc
    actuator.set_to_position(kp=kp, kv=kv)
  return spec


def apply_hand2_reorient_force_limits(
  spec: mujoco.MjSpec, hand_side: str = "right"
) -> mujoco.MjSpec:
  """Joint actuator force limits must match actuator limits or they can clip the requested torque before the actuator limit is reached."""
  force_limits = hand2_reorient_force_limits(hand_side)
  actuators = {actuator.name: actuator for actuator in spec.actuators}
  for joint_name, limit in force_limits.items():
    actuator_name = f"{joint_name}_actuator"
    try:
      actuator = actuators[actuator_name]
    except KeyError as exc:
      raise ValueError(f"missing WUJI Hand 2 actuator {actuator_name!r}") from exc
    actuator.forcerange = [-limit, limit]
    actuator.forcelimited = mujoco.mjtLimited.mjLIMITED_TRUE
    joint = spec.joint(joint_name)
    joint.actfrcrange = [-limit, limit]
    joint.actfrclimited = mujoco.mjtLimited.mjLIMITED_TRUE
  return spec


def add_frame_axes(
  body,
  *,
  half_length: float = 0.03,
  half_width: float = 0.0015,
  origin_radius: float = 0.0035,
) -> None:
  """Add visual-only XYZ axes to a body frame."""
  body.add_geom(
    type=mujoco.mjtGeom.mjGEOM_SPHERE,
    size=(origin_radius, 0.0, 0.0),
    rgba=(1.0, 1.0, 0.0, 1.0),
    contype=0,
    conaffinity=0,
    group=1,
    density=0,
  )
  for axis, rgba in (
    (0, (1.0, 0.0, 0.0, 1.0)),
    (1, (0.0, 1.0, 0.0, 1.0)),
    (2, (0.0, 0.0, 1.0, 1.0)),
  ):
    size = [half_width, half_width, half_width]
    size[axis] = half_length
    pos = [0.0, 0.0, 0.0]
    pos[axis] = half_length
    body.add_geom(
      type=mujoco.mjtGeom.mjGEOM_BOX,
      size=size,
      pos=pos,
      rgba=rgba,
      contype=0,
      conaffinity=0,
      group=1,
      density=0,
    )


def inject_hand2_reorient_rig(
  spec: mujoco.MjSpec, hand_side: str = "right"
) -> mujoco.MjSpec:
  """Attach the jig table and wrist tag to the mount."""
  filename = "jig_table.STL"
  spec.add_mesh(name="jig_table", content_type="model/stl", file=filename)
  asset_key = f"{spec.meshdir}/{filename}" if spec.meshdir else filename
  spec.assets = dict(spec.assets) | {
    asset_key: (WUJI_HAND2_JIG_MESH_DIR / filename).read_bytes()
  }
  mount = spec.body(f"{hand_side}_mount")
  jig_pos, jig_rot = hand2_jig_pose_in_mount(hand_side)
  mount.add_geom(
    name="jig_table_visual",
    type=mujoco.mjtGeom.mjGEOM_MESH,
    meshname="jig_table",
    pos=jig_pos,
    quat=jig_rot,
    contype=0,
    conaffinity=0,
    group=1,
    density=0,
    rgba=(0.35, 0.55, 0.9, 0.55),
  )

  tag_pos, tag_rot = hand2_tag_pose_in_mount(hand_side)
  tag = mount.add_body(
    name=f"{hand_side}_wrist_tag_frame",
    pos=tag_pos,
    quat=tag_rot,
  )
  tag.add_site(
    name=f"{hand_side}_wrist_tag",
    type=mujoco.mjtGeom.mjGEOM_BOX,
    size=(0.0252, 0.0252, 0.0006),
    rgba=(1.0, 0.9, 0.0, 0.5),
    group=1,
  )
  add_frame_axes(tag)
  return spec


def apply_hand2_reorient_physics(
  spec: mujoco.MjSpec, hand_side: str = "right"
) -> mujoco.MjSpec:
  defaults = spec.default.geom
  for geom in spec.geoms:
    if geom.group == defaults.group:
      geom.group = HAND2_REORIENT_GEOM_DEFAULTS["group"]
    if (geom.friction == defaults.friction).all():
      geom.friction = HAND2_REORIENT_GEOM_DEFAULTS["friction"]
    if (geom.solref == defaults.solref).all():
      geom.solref = HAND2_REORIENT_GEOM_DEFAULTS["solref"]
    if (geom.solimp == defaults.solimp).all():
      geom.solimp = HAND2_REORIENT_GEOM_DEFAULTS["solimp"]
    if geom.priority == defaults.priority:
      geom.priority = HAND2_REORIENT_GEOM_DEFAULTS["priority"]
  for finger in range(1, 6):
    spec.site(f"{hand_side}_finger{finger}_tip").group = 4
  spec.option.timestep = 0.01
  spec.option.integrator = mujoco.mjtIntegrator.mjINT_EULER
  spec.option.iterations = 5
  spec.option.ls_iterations = 8
  spec.option.jacobian = mujoco.mjtJacobian.mjJAC_AUTO
  spec.option.tolerance = 1e-8
  spec.option.disableflags = int(mujoco.mjtDisableBit.mjDSBL_EULERDAMP)
  return spec


def apply_hand2_reorient_collision_overlay(
  spec: mujoco.MjSpec, hand_side: str = "right"
) -> mujoco.MjSpec:
  collision_meshes = {geom.name: geom for geom in spec.geoms}
  for body_name, (fromto, radius) in hand2_reorient_capsules(hand_side).items():
    geom_name = f"{body_name}_col"
    try:
      collision_mesh = collision_meshes[geom_name]
    except KeyError as exc:
      raise ValueError(f"missing hand2 cover collision mesh {geom_name!r}") from exc
    collision_mesh.name = f"{geom_name}_mesh_disabled"
    collision_mesh.contype = 0
    collision_mesh.conaffinity = 0
    spec.body(body_name).add_geom(
      name=geom_name,
      type=mujoco.mjtGeom.mjGEOM_CAPSULE,
      fromto=fromto,
      size=(radius, 0.0, 0.0),
      contype=1,
      conaffinity=1,
      group=3,
      density=0,
    )
  return spec


def get_hand2_reorient_spec(base_spec_fn, hand_side: str = "right"):
  spec = inject_hand2_reorient_rig(base_spec_fn(), hand_side)
  spec = apply_hand2_reorient_collision_overlay(spec, hand_side)
  spec = merge_hand2_palm_cover_hull(spec, hand_side)
  spec = apply_hand2_reorient_physics(spec, hand_side)
  spec = apply_hand2_reorient_actuator_gains(spec, hand_side)
  return apply_hand2_reorient_force_limits(spec, hand_side)
