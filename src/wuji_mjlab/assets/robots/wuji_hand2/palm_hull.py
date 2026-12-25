# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
"""Merge the WUJI Hand 2 palm cover collision meshes into one convex hull."""

from __future__ import annotations

import mujoco
import numpy as np

from wuji_mjlab.assets.robots.wuji_hand2.description import (
  HAND2_HARDWARE_CONTYPE,
  hand2_hardware_conaffinity,
  hand2_palm_cover_bodies,
)


def _world_vertices(model, data, geom_id: int) -> np.ndarray:
  mesh_id = int(model.geom_dataid[geom_id])
  start = int(model.mesh_vertadr[mesh_id])
  count = int(model.mesh_vertnum[mesh_id])
  vertices = model.mesh_vert[start : start + count]
  rotation = data.geom_xmat[geom_id].reshape(3, 3)
  return vertices @ rotation.T + data.geom_xpos[geom_id]


def merge_hand2_palm_cover_hull(
  spec: mujoco.MjSpec, hand_side: str = "right"
) -> mujoco.MjSpec:
  model = spec.compile()
  data = mujoco.MjData(model)
  mujoco.mj_forward(model, data)
  palm_body_id = model.body(f"{hand_side}_palm_link").id
  palm_pos = data.xpos[palm_body_id]
  palm_rotation = data.xmat[palm_body_id].reshape(3, 3)
  points = []
  for body_name in hand2_palm_cover_bodies(hand_side):
    geom_id = model.geom(f"{body_name}_col").id
    points.append((_world_vertices(model, data, geom_id) - palm_pos) @ palm_rotation)
    geom = spec.geom(f"{body_name}_col")
    geom.contype = 0
    geom.conaffinity = 0
  mesh = spec.add_mesh(
    name=f"{hand_side[0]}_palm_cover_hull",
    uservert=np.concatenate(points).astype(np.float64, copy=False).ravel(),
    smoothnormal=False,
  )
  spec.body(f"{hand_side}_palm_link").add_geom(
    name=f"{hand_side}_palm_cover_hull_col",
    type=mujoco.mjtGeom.mjGEOM_MESH,
    meshname=mesh.name,
    contype=HAND2_HARDWARE_CONTYPE,
    conaffinity=hand2_hardware_conaffinity(hand_side),
    group=3,
    density=0,
  )
  return spec
