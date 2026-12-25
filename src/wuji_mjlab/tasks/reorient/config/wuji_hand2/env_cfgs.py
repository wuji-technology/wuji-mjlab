# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
"""WUJI Hand 2 Reorient environment configurations."""

from functools import partial

from mjlab.entity import EntityCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.reward_manager import RewardTermCfg

from wuji_mjlab.assets.objects.inhand_object.object_cfg import get_inhand_object_cfg
from wuji_mjlab.assets.robots.wuji_hand2.description import check_hand_side
from wuji_mjlab.assets.robots.wuji_hand2.wuji_hand2_cfg import get_wuji_hand2_cfg
from wuji_mjlab.tasks.reorient.config.wuji_hand2.hand2_constants import (
  REORIENT_HAND2_PALM_NORMAL_AXIS,
  hand2_cube_init_state,
  hand2_palm_normal_sign,
  hand2_robot_init_state,
)
from wuji_mjlab.tasks.reorient.config.wuji_hand2.hand2_overrides import (
  get_hand2_reorient_spec,
)
from wuji_mjlab.tasks.reorient.mdp.curriculums import linear_progress_curriculum
from wuji_mjlab.tasks.reorient.mdp.rewards import action_sat_hinge
from wuji_mjlab.tasks.reorient.reorient_env_cfg import (
  UNDESIRED_OBJECT_CONTACT_BODIES,
  make_reorient_env_cfg,
)

HAND2_TIP_COLLISION_GEOMS = (
  ".*_finger[1-5]_link4_col",
  ".*_finger[1-5]_tip_sensor_col",
)

HAND2_TIP_CONTACT_BODY_NAMES = (
  ".*_finger[1-5]_link4",
  ".*_finger[1-5]_tip_sensor",
)

HAND2_DISTAL_FINGER_OBJECT_BODY_NAMES = (
  ".*_finger.*_link3(_cover)?",
  *HAND2_TIP_CONTACT_BODY_NAMES,
)

HAND2_PALM_OBJECT_BODY_NAMES = (".*_palm_link", ".*_finger.*_link[12](_cover)?")

HAND2_UNDESIRED_OBJECT_CONTACT_BODIES = tuple(
  body if body == ".*_palm_link" else f"{body}(_cover)?"
  for body in UNDESIRED_OBJECT_CONTACT_BODIES
)

# The overlay replaces link1-link3 collision meshes with capsules, so primitive size DR applies.
HAND2_CAPSULE_GEOMS = (".*_finger[1-5]_link[1-3]_col",)

HAND2_SOFT_RUBBER_GEOMS = (
  ".*_finger[1-5]_link[1-3]_cover_col",
  ".*_palm_cover_hull_col",
)

HAND2_FINGER_PAD_GEOMS = (".*_finger[1-5]_tip_sensor_col",)

HAND2_FRICTION_DR_GEOMS = (
  ".*_finger[1-5]_link[1-4]_col",
  ".*_palm_collision",
  *HAND2_SOFT_RUBBER_GEOMS,
  *HAND2_FINGER_PAD_GEOMS,
)

HAND2_SURFACE_JITTER_GEOMS = (*HAND2_SOFT_RUBBER_GEOMS, *HAND2_FINGER_PAD_GEOMS)


def get_wuji_hand2_rig_cfg(hand_side: str = "right") -> EntityCfg:
  """Build the hand entity with the task-level calibration rig attached."""
  check_hand_side(hand_side)
  robot_cfg = get_wuji_hand2_cfg(hand_side)
  robot_cfg.spec_fn = partial(get_hand2_reorient_spec, robot_cfg.spec_fn, hand_side)
  return robot_cfg


def _rename_startup_event(cfg: ManagerBasedRlEnvCfg, old: str, new: str) -> None:
  # Startup DR is stripped in play mode, so the term may already be gone.
  if old in cfg.events:
    cfg.events[new] = cfg.events.pop(old)


def wuji_hand2_reorient_env_cfg(
  hand_side: str = "right",
  play: bool = False,
  num_envs: int = 8192,
  history_length: int = 1,
) -> ManagerBasedRlEnvCfg:
  """Create the WUJI Hand 2 Reorient task configuration (50 Hz control).

  Args:
    hand_side: ``"right"`` or ``"left"``; ``"left"`` builds the rig rotated 180°
      about the flange axis.
  """
  check_hand_side(hand_side)
  cfg = make_reorient_env_cfg(
    play=play,
    num_envs=num_envs,
    palm_subtree_body=f"{hand_side}_palm_link",
    soft_pad_geoms=HAND2_SOFT_RUBBER_GEOMS,
    geom_size_dr_geoms=HAND2_CAPSULE_GEOMS,
    tip_collision_geoms=HAND2_TIP_COLLISION_GEOMS,
    tip_contact_body_names=HAND2_TIP_CONTACT_BODY_NAMES,
    distal_finger_object_body_names=HAND2_DISTAL_FINGER_OBJECT_BODY_NAMES,
    finger_contact_param_geoms=HAND2_FINGER_PAD_GEOMS,
    friction_dr_geoms=HAND2_FRICTION_DR_GEOMS,
    undesired_object_contact_bodies=HAND2_UNDESIRED_OBJECT_CONTACT_BODIES,
    palm_object_body_names=HAND2_PALM_OBJECT_BODY_NAMES,
    cage_up_axis=REORIENT_HAND2_PALM_NORMAL_AXIS,
    cage_up_sign=hand2_palm_normal_sign(hand_side),
    robot_tilt_pivot_in_root=(0.0, 0.0, 0.0),
    surface_jitter_geoms=HAND2_SURFACE_JITTER_GEOMS,
  )
  cfg.scene.entities = {
    "robot": get_wuji_hand2_rig_cfg(hand_side),
    "object": get_inhand_object_cfg(),
  }
  cfg.scene.entities["robot"].init_state = hand2_robot_init_state(hand_side)
  cfg.scene.entities["object"].init_state = hand2_cube_init_state(hand_side)
  cfg.viewer.body_name = f"{hand_side}_palm_link"
  _rename_startup_event(cfg, "contact_params_palm_thumb", "contact_params_soft_rubber")
  _rename_startup_event(cfg, "contact_params_fingers", "contact_params_finger_pad")
  # 200 Hz physics / 50 Hz control; keep solver settings synced with hand2_overrides.py and scene_builder.py.
  cfg.sim.mujoco.timestep = 0.005
  cfg.sim.mujoco.cone = "elliptic"
  cfg.sim.mujoco.impratio = 8.0
  cfg.sim.mujoco.iterations = 24
  cfg.sim.mujoco.ls_iterations = 36
  cfg.decimation = 4
  cfg.actions["joint_pos"].ema_alpha = 0.3
  if "object_disturbance_force" in cfg.events:
    cfg.events["object_disturbance_force"].params["rampup_frac"] = 0.6
  cfg.observations["policy"].history_length = history_length
  cfg.rewards["action_rate"].weight = -0.05
  # Ramp smoothness penalties up after warmup so early exploration does not collapse into passive hold.
  if cfg.curriculum:
    cfg.curriculum["damping_ramp"] = CurriculumTermCfg(
      func=linear_progress_curriculum,
      params={"warmup_frac": 0.05, "rampup_frac": 0.25},
    )
  cfg.rewards["action_hf"].weight = -30.0
  cfg.rewards["action_hf"].params = {
    "curriculum_term": "damping_ramp",
    "curriculum_min": 0.20,
  }
  cfg.rewards["target_rate"].weight = -25.0
  cfg.rewards["target_rate"].params = {
    "curriculum_term": "damping_ramp",
    "curriculum_min": 0.20,
  }
  cfg.rewards["action_sat_hinge"] = RewardTermCfg(
    func=action_sat_hinge,
    weight=-6.0,
    params={"threshold": 0.90, "max_excess": 2.0},
  )
  cfg.commands["reorient_command"].success_hold_steps = 13
  cfg.commands["reorient_command"].goal_switch_delay = 50
  cfg.rewards["hold_escalation"].weight = 4.694
  # Curriculum is cleared in play/eval mode, so guard the key.
  if "adaptive_episode" in cfg.curriculum:
    cfg.curriculum["adaptive_episode"].params["target_steps"] = 2000
  cfg.rewards["cage_escape"].params["max_outside_steps"] = 25
  cfg.rewards["cage_escape"].params["max_count"] = 37.5
  cfg.terminations["cage_drop"].params["max_outside_steps"] = 25
  cfg.observations["critic"].terms["cage_counter"].params["max_outside_steps"] = 25
  return cfg
