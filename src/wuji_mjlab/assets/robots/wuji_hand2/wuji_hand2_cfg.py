# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
"""WUJI Hand 2 robot config; the model comes from ``description.load_hand2_spec``."""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING

from wuji_mjlab.assets.robots.wuji_hand2.description import (
  glove_xml_path,
  load_hand2_spec,
)

if TYPE_CHECKING:
  from mjlab.entity import EntityCfg


def get_wuji_hand2_cfg(
  hand_side: str = "right",
  root: str = "mount",
  *,
  strip_mount_collision: bool = True,
) -> EntityCfg:
  """Build the WUJI Hand 2 EntityCfg for the requested side and root body."""
  from mjlab.actuator import XmlActuatorCfg
  from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

  return EntityCfg(
    init_state=EntityCfg.InitialStateCfg(
      pos=(0.0, 0.0, 0.5),
      rot=(1.0, 0.0, 0.0, 0.0),
      joint_pos={
        ".*_finger1_joint1": 0.30,
        ".*_finger1_joint2": -0.60,
        ".*_finger1_joint3": 0.50,
        ".*_finger1_joint4": 0.40,
        ".*_finger[2-5]_joint1": 0.50,
        ".*_finger[2-5]_joint2": 0.0,
        ".*_finger[2-5]_joint3": 0.60,
        ".*_finger[2-5]_joint4": 0.30,
      },
      joint_vel={".*": 0.0},
    ),
    spec_fn=partial(
      load_hand2_spec,
      glove_xml_path(hand_side),
      hand_side,
      root,
      strip_mount_collision=strip_mount_collision,
    ),
    articulation=EntityArticulationInfoCfg(
      actuators=(
        XmlActuatorCfg(
          target_names_expr=(".*_finger.*_joint.*",),
        ),
      ),
      soft_joint_pos_limit_factor=0.9,
    ),
  )


__all__ = ["get_wuji_hand2_cfg"]
