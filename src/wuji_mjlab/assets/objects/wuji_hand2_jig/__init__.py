# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
"""Shared calibration jig table asset and collision approximation for WUJI Hand 2."""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

from wuji_mjlab.assets.robots.wuji_hand2.description import (
  HAND2_HARDWARE_CONTYPE,
  check_hand_side,
  hand2_hardware_conaffinity,
)

WUJI_HAND2_JIG_MESH_DIR = Path(__file__).resolve().parent / "meshes"
_JIG_MESH_FILENAME = "jig_table.STL"

# Matches tasks/reorient/config/wuji_hand2/hand2_constants.py.
HAND2_JIG_POS_RIGHT = (0.0, -0.1062088, 0.0178309)
HAND2_JIG_ROT_RIGHT = (0.541668573, -0.454527399, 0.454527399, 0.541668573)
_LEFT_MOUNT_FLIP = (0.0, 0.0, 0.0, 1.0)

# Box colliders in jig_table local frame (name, pos, quat_wxyz, half_size); avoids single convex-hull waist bulge.
HAND2_JIG_COLLISION_BOXES: tuple[
  tuple[
    str,
    tuple[float, float, float],
    tuple[float, float, float, float],
    tuple[float, float, float],
  ],
  ...,
] = (
  (
    "jig_table_col_base",
    (0.000110, 0.0, 0.010020),
    (1.0, 0.0, 0.0, 0.0),
    (0.037000, 0.045000, 0.010000),
  ),
  (
    "jig_table_col_neck_lower",
    (-0.001431, 0.0, 0.022875),
    (0.9850793, 0.0, -0.1721010, 0.0),
    (0.028410, 0.030000, 0.013275),
  ),
  (
    "jig_table_col_neck_upper",
    (-0.007276, 0.0, 0.056116),
    (0.9961947, 0.0, 0.0871557, 0.0),
    (0.030000, 0.030000, 0.014000),
  ),
  (
    "jig_table_col_upper_core",
    (0.001701, 0.0, 0.107026),
    (0.9961947, 0.0, 0.0871557, 0.0),
    (0.030000, 0.034000, 0.037915),
  ),
  (
    "jig_table_col_upper_front",
    (0.036222, 0.0, 0.101248),
    (0.9961947, 0.0, 0.0871557, 0.0),
    (0.005000, 0.030000, 0.030000),
  ),
)


def _mul_pose(pos_a, quat_a, pos_b, quat_b):
  pos = np.zeros(3)
  quat = np.zeros(4)
  mujoco.mju_mulPose(
    pos,
    quat,
    np.asarray(pos_a, dtype=np.float64),
    np.asarray(quat_a, dtype=np.float64),
    np.asarray(pos_b, dtype=np.float64),
    np.asarray(quat_b, dtype=np.float64),
  )
  return tuple(float(v) for v in pos), tuple(float(v) for v in quat)


def hand2_jig_pose_in_mount(
  hand_side: str = "right",
) -> tuple[tuple[float, float, float], tuple[float, float, float, float]]:
  """Return the jig table pose expressed in ``{hand_side}_mount``."""
  check_hand_side(hand_side)
  if hand_side == "right":
    return HAND2_JIG_POS_RIGHT, HAND2_JIG_ROT_RIGHT
  flip_inv_pos = np.zeros(3)
  flip_inv_quat = np.zeros(4)
  mujoco.mju_negPose(
    flip_inv_pos,
    flip_inv_quat,
    np.zeros(3),
    np.asarray(_LEFT_MOUNT_FLIP, dtype=np.float64),
  )
  return _mul_pose(
    flip_inv_pos, flip_inv_quat, HAND2_JIG_POS_RIGHT, HAND2_JIG_ROT_RIGHT
  )


def attach_hand2_jig_table(
  spec: mujoco.MjSpec,
  hand_side: str = "right",
  *,
  enable_collision: bool = False,
) -> mujoco.MjSpec:
  """Attach the jig table visual mesh and optional fitted box colliders to ``{hand_side}_mount``."""
  check_hand_side(hand_side)
  spec.add_mesh(name="jig_table", content_type="model/stl", file=_JIG_MESH_FILENAME)
  asset_key = (
    f"{spec.meshdir.rstrip('/')}/{_JIG_MESH_FILENAME}"
    if spec.meshdir
    else _JIG_MESH_FILENAME
  )
  spec.assets = dict(spec.assets) | {
    asset_key: (WUJI_HAND2_JIG_MESH_DIR / _JIG_MESH_FILENAME).read_bytes()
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
  if enable_collision:
    for name, box_pos, box_quat, box_half in HAND2_JIG_COLLISION_BOXES:
      pos, quat = _mul_pose(jig_pos, jig_rot, box_pos, box_quat)
      mount.add_geom(
        name=name,
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=box_half,
        pos=pos,
        quat=quat,
        contype=HAND2_HARDWARE_CONTYPE,
        conaffinity=hand2_hardware_conaffinity(hand_side),
        group=3,
        density=0,
      )
  return spec
