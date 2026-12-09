# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.

from typing import Any

import mujoco
import numpy as np
from mjlab.entity import EntityCfg

from wuji_mjlab.assets.robots.wuji_hand2.description import (
  check_hand_side,
  palm_pose_in_mount,
  side_name,
)

REORIENT_HAND2_PALM_NORMAL_AXIS = 1


REORIENT_HAND2_PALM_POS = (-0.0284999, 0.00300004, 0.500250158)
REORIENT_HAND2_PALM_ROT = (0.5, 0.5, 0.5, 0.5)

REORIENT_HAND2_TAG_POS = (0.0, 0.037408, 0.034737)
REORIENT_HAND2_TAG_ROT = (0.5, -0.5, -0.5, -0.5)
REORIENT_HAND2_JIG_POS = (0.0, -0.1062088, 0.0178309)
REORIENT_HAND2_JIG_ROT = (0.541668573, -0.454527399, 0.454527399, 0.541668573)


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
  return tuple(pos.tolist()), tuple(quat.tolist())


def _palm_in_mount_unit(hand_side: str = "right"):
  pos, quat = palm_pose_in_mount(hand_side)
  unit = np.asarray(quat, dtype=np.float64)
  mujoco.mju_normalize4(unit)
  return pos, tuple(unit.tolist())


def _mount_root_pose():
  """World pose of the vendor mount (entity root) that puts the palm at its design pose."""
  palm_pos, palm_quat = _palm_in_mount_unit()
  mount_in_palm_pos = np.zeros(3)
  mount_in_palm_quat = np.zeros(4)
  mujoco.mju_negPose(
    mount_in_palm_pos,
    mount_in_palm_quat,
    np.asarray(palm_pos, dtype=np.float64),
    np.asarray(palm_quat, dtype=np.float64),
  )
  return _mul_pose(
    REORIENT_HAND2_PALM_POS,
    REORIENT_HAND2_PALM_ROT,
    mount_in_palm_pos,
    mount_in_palm_quat,
  )


REORIENT_HAND2_ROOT_POS, REORIENT_HAND2_ROOT_ROT = _mount_root_pose()
_LEFT_MOUNT_FLIP = (0.0, 0.0, 0.0, 1.0)


def _mul_quat(quat_a, quat_b):
  quat = np.zeros(4)
  mujoco.mju_mulQuat(
    quat,
    np.asarray(quat_a, dtype=np.float64),
    np.asarray(quat_b, dtype=np.float64),
  )
  return tuple(quat.tolist())


def _left_mount_frame_pose(pos, quat):
  flip_inv_pos = np.zeros(3)
  flip_inv_quat = np.zeros(4)
  mujoco.mju_negPose(
    flip_inv_pos,
    flip_inv_quat,
    np.zeros(3),
    np.asarray(_LEFT_MOUNT_FLIP, dtype=np.float64),
  )
  return _mul_pose(flip_inv_pos, flip_inv_quat, pos, quat)


def hand2_root_pose(hand_side: str = "right"):
  check_hand_side(hand_side)
  if hand_side == "right":
    return REORIENT_HAND2_ROOT_POS, REORIENT_HAND2_ROOT_ROT
  return REORIENT_HAND2_ROOT_POS, _mul_quat(REORIENT_HAND2_ROOT_ROT, _LEFT_MOUNT_FLIP)


def hand2_tag_pose_in_mount(hand_side: str = "right"):
  check_hand_side(hand_side)
  if hand_side == "right":
    return REORIENT_HAND2_TAG_POS, REORIENT_HAND2_TAG_ROT
  return _left_mount_frame_pose(REORIENT_HAND2_TAG_POS, REORIENT_HAND2_TAG_ROT)


def hand2_jig_pose_in_mount(hand_side: str = "right"):
  check_hand_side(hand_side)
  if hand_side == "right":
    return REORIENT_HAND2_JIG_POS, REORIENT_HAND2_JIG_ROT
  return _left_mount_frame_pose(REORIENT_HAND2_JIG_POS, REORIENT_HAND2_JIG_ROT)


def hand2_palm_pose(hand_side: str = "right"):
  check_hand_side(hand_side)
  if hand_side == "right":
    return REORIENT_HAND2_PALM_POS, REORIENT_HAND2_PALM_ROT
  return _mul_pose(
    *hand2_root_pose(hand_side),
    *_palm_in_mount_unit(hand_side),
  )


def hand2_palm_normal_sign(hand_side: str = "right") -> float:
  check_hand_side(hand_side)
  return 1.0 if hand_side == "right" else -1.0


def _side_keyed(table: dict[str, Any], hand_side: str) -> dict[str, Any]:
  check_hand_side(hand_side)
  if hand_side == "right":
    return table
  return {side_name(name, hand_side): value for name, value in table.items()}


def hand2_reorient_actuator_gains(
  hand_side: str = "right",
) -> dict[str, tuple[float, float]]:
  return _side_keyed(HAND2_REORIENT_ACTUATOR_GAINS, hand_side)


def hand2_reorient_force_limits(hand_side: str = "right") -> dict[str, float]:
  return _side_keyed(HAND2_REORIENT_ACTUATOR_FORCE_LIMITS, hand_side)


def hand2_reorient_capsules(
  hand_side: str = "right",
) -> dict[str, tuple[tuple[float, ...], float]]:
  check_hand_side(hand_side)
  if hand_side == "right":
    return HAND2_REORIENT_CAPSULES
  return {
    side_name(name, hand_side): (
      (
        fromto[0],
        -fromto[1],
        fromto[2],
        fromto[3],
        -fromto[4],
        fromto[5],
      ),
      radius,
    )
    for name, (fromto, radius) in HAND2_REORIENT_CAPSULES.items()
  }


HAND2_REORIENT_GEOM_DEFAULTS = {
  "group": 3,
  "friction": (0.7, 0.005, 0.0001),
  "solref": (0.02, 1.5),
  "solimp": (0.9, 0.95, 0.001, 0.5, 2.0),
  "priority": 1,
}

HAND2_REORIENT_ACTUATOR_GAINS = {
  "right_finger1_joint1": (1.354985, 0.04769),
  "right_finger1_joint2": (2.198821, 0.062838),
  "right_finger1_joint3": (0.886467, 0.027982),
  "right_finger1_joint4": (0.654026, 0.020457),
  "right_finger2_joint1": (1.345207, 0.047402),
  "right_finger2_joint2": (0.88946, 0.027239),
  "right_finger2_joint3": (0.779361, 0.024489),
  "right_finger2_joint4": (0.656424, 0.020508),
  "right_finger3_joint1": (1.299313, 0.045699),
  "right_finger3_joint2": (0.942641, 0.027846),
  "right_finger3_joint3": (0.73725, 0.023408),
  "right_finger3_joint4": (0.710314, 0.022366),
  "right_finger4_joint1": (1.276892, 0.046209),
  "right_finger4_joint2": (1.013334, 0.028704),
  "right_finger4_joint3": (0.859159, 0.027436),
  "right_finger4_joint4": (0.648064, 0.020448),
  "right_finger5_joint1": (1.102915, 0.043816),
  "right_finger5_joint2": (0.910201, 0.026593),
  "right_finger5_joint3": (0.861968, 0.027476),
  "right_finger5_joint4": (0.656704, 0.020611),
}

# Per-joint firmware caps on effort_limit, read back from WUJI Hand 2 firmware 3.1.0;
# requesting more than this is silently clamped down by the hand.
HAND2_REORIENT_ACTUATOR_FORCE_LIMITS = {
  "right_finger1_joint1": 0.8272,
  "right_finger1_joint2": 0.709,
  "right_finger1_joint3": 0.35,
  "right_finger1_joint4": 0.21,
  "right_finger2_joint1": 0.8272,
  "right_finger2_joint2": 0.3346,
  "right_finger2_joint3": 0.31,
  "right_finger2_joint4": 0.30,
  "right_finger3_joint1": 0.8272,
  "right_finger3_joint2": 0.3346,
  "right_finger3_joint3": 0.32,
  "right_finger3_joint4": 0.29,
  "right_finger4_joint1": 0.8272,
  "right_finger4_joint2": 0.3346,
  "right_finger4_joint3": 0.28,
  "right_finger4_joint4": 0.30,
  "right_finger5_joint1": 0.87,
  "right_finger5_joint2": 0.223,
  "right_finger5_joint3": 0.223,
  "right_finger5_joint4": 0.223,
}

HAND2_REORIENT_CAPSULES = {
  "right_finger1_link1": (
    (
      0.0001600994,
      -0.0025818024,
      -0.001025414,
      0.0010229472,
      0.00022010189,
      -0.014007877,
    ),
    0.008326602,
  ),
  "right_finger1_link2": (
    (
      1.549657e-06,
      -3.15346e-06,
      -0.03143319,
      1.556016e-06,
      -3.148208e-06,
      -0.004805587,
    ),
    0.00874906,
  ),
  "right_finger1_link3": (
    (
      -5.1675061e-05,
      -9.0148385e-07,
      -0.034401508,
      -5.1675061e-05,
      -9.0148385e-07,
      -0.00053389498,
    ),
    0.008768497,
  ),
  "right_finger2_link1": (
    (
      2.0003946e-20,
      -0.0012000001,
      -0.00087331082,
      -7.5588199e-19,
      -0.0012000001,
      -0.01354449,
    ),
    0.009388893,
  ),
  "right_finger2_link2": (
    (
      1.43177e-05,
      1.68479e-07,
      -0.003500009,
      -3.205759e-06,
      1.684791e-07,
      -0.03710302,
    ),
    0.007507256,
  ),
  "right_finger2_link3": (
    (
      -1.805026e-18,
      -1.1052597e-34,
      -0.029478312,
      2.1212593e-21,
      1.2988967e-37,
      3.4642794e-05,
    ),
    0.00801817,
  ),
  "right_finger3_link1": (
    (
      2.0003946e-20,
      -0.0012000001,
      -0.00087331082,
      -7.5588199e-19,
      -0.0012000001,
      -0.01354449,
    ),
    0.009388893,
  ),
  "right_finger3_link2": (
    (
      1.43177e-05,
      1.68479e-07,
      -0.003500009,
      -3.205759e-06,
      1.684791e-07,
      -0.03710302,
    ),
    0.007507256,
  ),
  "right_finger3_link3": (
    (
      -1.805026e-18,
      -1.1052597e-34,
      -0.029478312,
      2.1212593e-21,
      1.2988967e-37,
      3.4642794e-05,
    ),
    0.00801817,
  ),
  "right_finger4_link1": (
    (
      2.0003946e-20,
      -0.0012000001,
      -0.00087331082,
      -7.5588199e-19,
      -0.0012000001,
      -0.01354449,
    ),
    0.009388893,
  ),
  "right_finger4_link2": (
    (
      1.43177e-05,
      1.68479e-07,
      -0.003500009,
      -3.205759e-06,
      1.684791e-07,
      -0.03710302,
    ),
    0.007507256,
  ),
  "right_finger4_link3": (
    (
      -1.805026e-18,
      -1.1052597e-34,
      -0.029478312,
      2.1212593e-21,
      1.2988967e-37,
      3.4642794e-05,
    ),
    0.00801817,
  ),
  "right_finger5_link1": (
    (
      2.0003975e-20,
      -0.0012000005,
      -0.00087331082,
      -7.5588196e-19,
      -0.0012000005,
      -0.01354449,
    ),
    0.009407771,
  ),
  "right_finger5_link2": (
    (
      -2.479326e-08,
      9.787299e-07,
      -0.03333651,
      -2.479326e-08,
      9.787299e-07,
      -0.003263492,
    ),
    0.007500022,
  ),
  "right_finger5_link3": (
    (
      -1.6782627e-18,
      -1.0276395e-34,
      -0.02740811,
      -2.177578e-21,
      -1.333382e-37,
      -3.5562547e-05,
    ),
    0.008049908,
  ),
}


# Cage joint pose (finger1=thumb ... finger5=pinky; joint2 = abduction).
REORIENT_HAND2_JOINT_POS: dict[str, float] = {
  ".*_finger1_joint1": 0.8,
  ".*_finger1_joint2": -0.3,
  ".*_finger1_joint3": 0.5,
  ".*_finger1_joint4": 0.4,
  ".*_finger2_joint1": 0.45,
  ".*_finger2_joint2": -0.15,
  ".*_finger2_joint3": 0.8,
  ".*_finger2_joint4": 0.5,
  ".*_finger3_joint1": 0.45,
  ".*_finger3_joint2": 0.0,
  ".*_finger3_joint3": 0.9,
  ".*_finger3_joint4": 0.3,
  ".*_finger4_joint1": 0.6,
  ".*_finger4_joint2": 0.15,
  ".*_finger4_joint3": 1.1,
  ".*_finger4_joint4": 0.2,
  ".*_finger5_joint1": 1.2,
  ".*_finger5_joint2": 0.2,
  ".*_finger5_joint3": 0.8,
  ".*_finger5_joint4": 0.4,
}


def hand2_robot_init_state(hand_side: str = "right") -> EntityCfg.InitialStateCfg:
  check_hand_side(hand_side)
  root_pos, root_rot = hand2_root_pose(hand_side)
  return EntityCfg.InitialStateCfg(
    pos=root_pos,
    rot=root_rot,
    joint_pos=REORIENT_HAND2_JOINT_POS,
    joint_vel={".*": 0.0},
  )


_RIGHT_CUBE_SPAWN = (-0.108, 0.0072, 0.5616)


def _mirrored_cube_spawn(
  right_cube_spawn: tuple[float, float, float],
) -> tuple[float, float, float]:
  right_palm_inv_pos = np.zeros(3)
  right_palm_inv_quat = np.zeros(4)
  mujoco.mju_negPose(
    right_palm_inv_pos,
    right_palm_inv_quat,
    np.asarray(REORIENT_HAND2_PALM_POS, dtype=np.float64),
    np.asarray(REORIENT_HAND2_PALM_ROT, dtype=np.float64),
  )
  right_in_palm_pos, _ = _mul_pose(
    right_palm_inv_pos,
    right_palm_inv_quat,
    right_cube_spawn,
    (1.0, 0.0, 0.0, 0.0),
  )
  mirrored_in_palm = (
    right_in_palm_pos[0],
    -right_in_palm_pos[1],
    right_in_palm_pos[2],
  )
  left_cube_pos, _ = _mul_pose(
    *hand2_palm_pose("left"),
    mirrored_in_palm,
    (1.0, 0.0, 0.0, 0.0),
  )
  return left_cube_pos


REORIENT_HAND2_CUBE_INIT_POS = {
  "right": _RIGHT_CUBE_SPAWN,
  "left": _mirrored_cube_spawn(_RIGHT_CUBE_SPAWN),
}
REORIENT_HAND2_CUBE_INIT_ROT = (1.0, 0.0, 0.0, 0.0)


def hand2_cube_init_state(hand_side: str) -> EntityCfg.InitialStateCfg:
  check_hand_side(hand_side)
  return EntityCfg.InitialStateCfg(
    pos=REORIENT_HAND2_CUBE_INIT_POS[hand_side],
    rot=REORIENT_HAND2_CUBE_INIT_ROT,
  )
