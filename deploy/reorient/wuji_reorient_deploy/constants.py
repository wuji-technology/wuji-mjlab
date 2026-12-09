# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
"""Reorient deploy constants, generation-parametrized (gen1 wuji_hand, gen2 wuji_hand2)."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

# 20 joints, finger-major (finger1=thumb … finger5=pinky), joint1..4 within finger.
# This is the ONNX action/obs order AND the wuji_sdk (5,4) row-major order.
_JOINTS_PER_FINGER = 4
_NUM_FINGERS = 5
NUM_JOINTS = _NUM_FINGERS * _JOINTS_PER_FINGER


def joint_names(hand_side: str) -> list[str]:
  """Build the ordered joint names for a hand."""
  if hand_side not in ("right", "left"):
    raise ValueError(f"hand_side must be 'right' or 'left', got {hand_side!r}")
  return [
    f"{hand_side}_finger{f}_joint{j}"
    for f in range(1, _NUM_FINGERS + 1)
    for j in range(1, _JOINTS_PER_FINGER + 1)
  ]


def check_gen_side(gen: int, hand_side: str) -> None:
  """Reject (gen, hand_side) combinations that have no deploy constants or assets."""
  if gen not in (1, 2):
    raise ValueError(f"gen must be 1 or 2, got {gen!r}")
  if hand_side not in ("right", "left"):
    raise ValueError(f"hand_side must be 'right' or 'left', got {hand_side!r}")
  if gen == 1 and hand_side == "left":
    raise ValueError("generation 1 left hand is unsupported")


HISTORY_LENGTH = 3
# Term order + per-frame dims: the group is term-major, history flattened
# oldest→newest.
OBS_TERMS = (
  ("noisy_joint_angles", NUM_JOINTS),
  ("qpos_error", NUM_JOINTS),
  ("cube_pos_in_tag", 3),
  ("cube_ori_error", 6),
  ("action_history", NUM_JOINTS),
)
OBS_DIM = HISTORY_LENGTH * sum(d for _, d in OBS_TERMS)
ACTION_DIM = NUM_JOINTS

assert OBS_DIM == HISTORY_LENGTH * 69 and ACTION_DIM == 20

_TAG_POSE = {
  (1, "right"): ((0.0262, 0.0, -0.0563), (0.70710678, 0.0, 0.70710678, 0.0)),
  (2, "right"): (
    (-0.00299984071, 0.037408049, 0.0632352809),
    (0.499995915, -0.500004085, -0.499995915, -0.500004085),
  ),
  # Left pose literals come from the training rig mounted 180° about the
  # flange axis; keep them equal to the pose of the left_wrist_tag site in the
  # left_palm_link frame of wuji_hand2_reorient_env_cfg(hand_side="left").
  (2, "left"): (
    (-0.003000051600926542, -0.03740804902091212, 0.0632385084627),
    (-0.49999591539363625, -0.5000040845729959,
     0.49999591539363625, -0.5000040845729959),
  ),
}


@lru_cache(maxsize=3)
def _load_tag_pose(gen: int, hand_side: str) -> tuple[np.ndarray, np.ndarray]:
  pos, quat = _TAG_POSE[(gen, hand_side)]
  return np.array(pos, dtype=np.float64), np.array(quat, dtype=np.float64)


@dataclass
class Constants:
  """Per-generation deploy constants; build one with ``load_constants``."""

  num_joints: int
  default_joint_pos: np.ndarray
  soft_lower: np.ndarray
  soft_upper: np.ndarray
  soft_center: np.ndarray
  soft_half_range: np.ndarray
  root_pos: np.ndarray           # (3,)  viewer-only; policy obs are frame-agnostic
  root_quat: np.ndarray          # (4,)  (w,x,y,z)
  tag_in_palm_pos: np.ndarray    # (3,)  wrist AprilTag pose relative to palm_link
  tag_in_palm_quat: np.ndarray   # (4,)  (w,x,y,z)
  history_length: int
  obs_terms: tuple[tuple[str, int], ...]
  obs_dim: int
  action_dim: int





_GEN2_SOFT_LOWER = np.array([
  -1.0631, -1.3749, -0.91615, -0.91615,
  -0.91615, -0.6282, -0.88995, -0.91615,
  -0.91615, -0.6282, -0.88995, -0.91615,
  -0.91615, -0.6282, -0.88995, -0.91615,
  -0.91615, -0.6282, -0.88995, -0.91615,
], dtype=np.float64)

_GEN2_SOFT_UPPER = np.array([
  1.1671, 0.5889, 1.43915, 1.43915,
  1.43915, 0.6282, 1.93695, 1.43915,
  1.43915, 0.6282, 1.93695, 1.43915,
  1.43915, 0.6282, 1.93695, 1.43915,
  1.43915, 0.6282, 1.93695, 1.43915,
], dtype=np.float64)

_GEN2_DEFAULT_JOINT_POS = np.array([
  0.8, -0.3, 0.5, 0.4,
  0.45, -0.15, 0.8, 0.5,
  0.45, 0.0, 0.9, 0.3,
  0.6, 0.15, 1.1, 0.2,
  1.2, 0.2, 0.8, 0.4,
], dtype=np.float64)


_CAGE_UP_AXIS_SIGN = {
  (1, "right"): (0, 1.0),
  (2, "right"): (1, 1.0),
  (2, "left"): (1, -1.0),
}


def cage_up_axis_sign(gen: int, hand_side: str) -> tuple[int, float]:
  check_gen_side(gen, hand_side)
  return _CAGE_UP_AXIS_SIGN[(gen, hand_side)]


# Palm-up root poses of the WUJI Hand generations in the world frame.
_PALM_ROOT_POSE = {
  # reorient_constants.REORIENT_ROBOT_ROOT_POS/ROT (same palm-up mount as gen2).
  (1, "right"): (
    np.array([0.0, 0.0, 0.5], dtype=np.float64),
    np.array([0.70710678, 0.0, -0.70710678, 0.0], dtype=np.float64),  # R_y(-90°)
  ),
  (2, "right"): (
    np.array([-0.0284999, 0.00300004, 0.500250158], dtype=np.float64),
    np.array([0.5, 0.5, 0.5, 0.5], dtype=np.float64),
  ),
  # Left pose literals come from the training rig mounted 180° about the
  # flange axis; keep them equal to hand2_palm_pose("left") in
  # src/wuji_mjlab/tasks/reorient/config/wuji_hand2/hand2_constants.py.
  (2, "left"): (
    np.array(
      [-0.028503127611499996, -0.0030010746842690254, 0.5002502560483628],
      dtype=np.float64,
    ),
    np.array(
      [-0.49999183075397, 0.500008169112559,
       -0.49999183075397, 0.500008169112559],
      dtype=np.float64,
    ),
  ),
}




_GEN1_SOFT_LOWER = np.array([
  0.12529, -0.085145, -0.362875, -0.368565,
  -0.072555, -0.333, -0.37639, -0.36612,
  -0.0786, -0.333, -0.372645, -0.366255,
  -0.069705, -0.333, -0.37524, -0.375645,
  -0.076545, -0.333, -0.37551, -0.36621,
], dtype=np.float64)

_GEN1_SOFT_UPPER = np.array([
  1.52551, 0.878845, 1.460975, 1.455465,
  1.474455, 0.333, 1.44719, 1.47312,
  1.4658, 0.333, 1.449945, 1.472355,
  1.472805, 0.333, 1.44744, 1.461345,
  1.472445, 0.333, 1.44771, 1.47141,
], dtype=np.float64)

# = REORIENT_JOINT_POS (reorient_constants.py), the gen1 cage home pose.
_GEN1_DEFAULT_JOINT_POS = np.array([
  0.8, -0.0215, 0.285, 0.582,
  0.441, 0.163, 0.822, 0.494,
  0.448, -0.0832, 0.883, 0.305,
  0.594, -0.268, 1.13, 0.18,
  1.2, -0.228, 0.794, 0.407,
], dtype=np.float64)


def load_constants(gen: int, hand_side: str) -> Constants:
  """Build the frozen deploy ``Constants`` for (gen, hand_side)."""
  check_gen_side(gen, hand_side)

  root_pos, root_quat = _PALM_ROOT_POSE[(gen, hand_side)]
  tag_pos, tag_quat = _load_tag_pose(gen, hand_side)
  if gen == 2:
    default = _GEN2_DEFAULT_JOINT_POS
    lower, upper = _GEN2_SOFT_LOWER, _GEN2_SOFT_UPPER
  else:
    default = _GEN1_DEFAULT_JOINT_POS
    lower, upper = _GEN1_SOFT_LOWER, _GEN1_SOFT_UPPER

  return Constants(
    num_joints=NUM_JOINTS,
    default_joint_pos=default.copy(),
    soft_lower=lower.copy(),
    soft_upper=upper.copy(),
    soft_center=0.5 * (lower + upper),
    soft_half_range=0.5 * (upper - lower),
    root_pos=root_pos.copy(),
    root_quat=root_quat.copy(),
    tag_in_palm_pos=tag_pos.copy(),
    tag_in_palm_quat=tag_quat.copy(),
    history_length=HISTORY_LENGTH,
    obs_terms=OBS_TERMS,
    obs_dim=OBS_DIM,
    action_dim=ACTION_DIM,
  )
