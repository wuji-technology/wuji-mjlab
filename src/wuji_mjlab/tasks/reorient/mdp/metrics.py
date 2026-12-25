# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING

import torch
from mjlab.managers.manager_base import ManagerTermBase
from mjlab.managers.metrics_manager import MetricsManager, MetricsTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import quat_apply_inverse

from wuji_mjlab.tasks.reorient.mdp.runtime_state import get_fingertip_contact_binding
from wuji_mjlab.tasks.reorient.reorient_constants import REORIENT_PALM_NORMAL_AXIS

if TYPE_CHECKING:
  from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv


_JERK_PREV_DELTA_ATTR = "_metrics_prev_action_delta"
_TARGET_DELTA_PREV_ATTR = "_metrics_prev_processed_action"
_TARGET_DELTA_AGE_ATTR = "_metrics_processed_action_age"


def _get_action_delta(env: ManagerBasedRlEnv) -> torch.Tensor:
  action = env.action_manager.action
  prev_action = env.action_manager.prev_action
  return action - prev_action


def action_delta_rms(env: ManagerBasedRlEnv) -> torch.Tensor:
  delta = _get_action_delta(env)
  return torch.sqrt(torch.mean(delta * delta, dim=-1))


def target_delta_abs_mean(env: ManagerBasedRlEnv) -> torch.Tensor:
  action_term = env.action_manager.get_term("joint_pos")
  c = action_term.processed_action
  prev: torch.Tensor | None = getattr(env, _TARGET_DELTA_PREV_ATTR, None)
  if prev is None or prev.shape != c.shape:
    prev = torch.zeros_like(c)
    age = torch.zeros(c.shape[0], dtype=torch.long, device=c.device)
    setattr(env, _TARGET_DELTA_PREV_ATTR, prev)
    setattr(env, _TARGET_DELTA_AGE_ATTR, age)
  else:
    age = getattr(env, _TARGET_DELTA_AGE_ATTR)

  delta = (c - prev).abs()
  value = torch.mean(delta, dim=-1)
  warmup_steps = getattr(action_term, "_warmup_steps", 0)
  active = (age >= 1) & (env.episode_length_buf > warmup_steps)
  value.masked_fill_(~active, 0.0)

  prev.copy_(c)
  age.add_(1)
  if hasattr(env, "reset_buf"):
    reset_mask = env.reset_buf.bool()
    prev.masked_fill_(reset_mask.unsqueeze(-1), 0.0)
    age.masked_fill_(reset_mask, 0)
  return value


def action_jerk_rms(env: ManagerBasedRlEnv) -> torch.Tensor:
  delta = _get_action_delta(env)

  cached_delta: torch.Tensor | None = getattr(env, _JERK_PREV_DELTA_ATTR, None)
  if cached_delta is None or cached_delta.shape != delta.shape:
    prev_delta: torch.Tensor = torch.zeros_like(delta)
  else:
    prev_delta = cached_delta

  jerk = delta - prev_delta

  # The terminal step keeps its own jerk; the next episode starts from zero.
  if hasattr(env, "reset_buf"):
    delta.masked_fill_(env.reset_buf.bool().unsqueeze(-1), 0.0)
  setattr(env, _JERK_PREV_DELTA_ATTR, delta)

  return torch.sqrt(torch.mean(jerk * jerk, dim=-1))


class MeanActionMetricsWrapper:
  def __init__(self, env, policy):
    self.env = env
    self._policy = policy
    self._metric_env = SimpleNamespace(
      num_envs=env.num_envs,
      device=env.device,
      action_manager=SimpleNamespace(
        action=torch.zeros(env.num_envs, env.num_actions, device=env.device),
        prev_action=torch.zeros(env.num_envs, env.num_actions, device=env.device),
      ),
    )
    self._metrics_manager = MetricsManager(
      {
        "mean_action_delta_rms": MetricsTermCfg(func=action_delta_rms),
        "mean_action_jerk_rms": MetricsTermCfg(func=action_jerk_rms),
      },
      self._metric_env,
    )

  def __getattr__(self, name):
    return getattr(self.env, name)

  @property
  def episode_length_buf(self):
    return self.env.episode_length_buf

  @episode_length_buf.setter
  def episode_length_buf(self, value):
    self.env.episode_length_buf = value

  def step(self, actions):
    history = self._metric_env.action_manager
    history.prev_action.copy_(history.action)
    # rsl-rl 5.4.2 PPO.act has already updated the distribution. A second
    # actor call would advance GRU state and could consume additional randomness.
    history.action.copy_(self._policy.output_mean)
    obs, rewards, dones, extras = self.env.step(actions)
    self._metric_env.reset_buf = dones
    self._metrics_manager.compute()
    reset_ids = dones.nonzero(as_tuple=False).flatten()
    if len(reset_ids):
      extras.setdefault("log", {}).update(self._metrics_manager.reset(reset_ids))
      history.action[reset_ids] = 0.0
    return obs, rewards, dones, extras

  def reset(self):
    obs, extras = self.env.reset()
    extras.setdefault("log", {}).update(self._metrics_manager.reset())
    self._metric_env.action_manager.action.zero_()
    self._metric_env.action_manager.prev_action.zero_()
    cached_delta = getattr(self._metric_env, _JERK_PREV_DELTA_ATTR, None)
    if cached_delta is not None:
      cached_delta.zero_()
    return obs, extras


def cage_escape_frequency(env: "ManagerBasedRlEnv") -> torch.Tensor:
  """1.0 while the shared cage penalty counter is above zero, else 0.0.

  Averaged over episode steps it is a "recently outside" fraction,
  not a strict fraction of steps spent outside.
  """
  counter = getattr(env, "_cage_penalty_counter", None)
  if counter is None:
    return torch.zeros(env.num_envs, device=env.device)
  return (counter > 0).float()


class FingertipContactCount(ManagerTermBase):
  def __init__(self, cfg, env):
    super().__init__(env)
    robot_cfg = cfg.params.get("robot_cfg", SceneEntityCfg("robot"))
    sensor_cfg = cfg.params.get("sensor_cfg", SceneEntityCfg("tip_object_contact"))
    self._sensor = env.scene[sensor_cfg.name]
    self._binding = get_fingertip_contact_binding(env, robot_cfg, sensor_cfg)

  def __call__(self, env, **_params) -> torch.Tensor:
    found = self._sensor.data.found
    if found is None:
      return torch.zeros(env.num_envs, device=env.device)
    return self._binding.contact_mask(found > 0).sum(dim=-1).float()


_DEFAULT_ROBOT_CFG = SceneEntityCfg("robot")


def torque_saturation_ratio(
  env: "ManagerBasedRlEnv",
  asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
  threshold_frac: float = 0.9,
) -> torch.Tensor:
  robot = env.scene[asset_cfg.name]
  torques = robot.data.actuator_force[:, asset_cfg.actuator_ids]
  ctrl_ids = robot.indexing.ctrl_ids[asset_cfg.actuator_ids]
  limits = env.sim.model.actuator_forcerange[:, ctrl_ids, :].abs().amax(dim=-1)
  saturated = (torques.abs() > threshold_frac * limits).float()
  return saturated.mean(dim=-1)


def joint_acceleration_rms(
  env: "ManagerBasedRlEnv",
  asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
  robot = env.scene[asset_cfg.name]
  acc = robot.data.joint_acc[:, asset_cfg.joint_ids]
  return torch.sqrt(torch.mean(acc * acc, dim=-1))


def joint_vel_rms(
  env: "ManagerBasedRlEnv",
  asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
  robot = env.scene[asset_cfg.name]
  vel = robot.data.joint_vel[:, asset_cfg.joint_ids]
  return torch.sqrt(torch.mean(vel * vel, dim=-1))


_DEFAULT_OBJECT_CFG = SceneEntityCfg("object")


def cube_height_above_palm(
  env: "ManagerBasedRlEnv",
  object_cfg: SceneEntityCfg = _DEFAULT_OBJECT_CFG,
  robot_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
  palm_normal_axis: int = REORIENT_PALM_NORMAL_AXIS,
  palm_normal_sign: float = 1.0,
) -> torch.Tensor:
  """Cube displacement along the palm's surface normal, gravity-invariant.

  Positive values indicate displacement away from the palm surface.
  """
  obj = env.scene[object_cfg.name]
  robot = env.scene[robot_cfg.name]
  cube_pos_w = obj.data.root_link_pos_w
  palm_pos_w = robot.data.body_link_pose_w[:, robot_cfg.body_ids[0], :3]
  palm_quat_w = robot.data.body_link_pose_w[:, robot_cfg.body_ids[0], 3:7]
  cube_in_palm = quat_apply_inverse(palm_quat_w, cube_pos_w - palm_pos_w)
  return palm_normal_sign * cube_in_palm[:, palm_normal_axis]


def finger_collision_frequency(
  env: "ManagerBasedRlEnv",
  sensor_cfg: SceneEntityCfg = SceneEntityCfg("finger_collision"),
) -> torch.Tensor:
  sensor = env.scene[sensor_cfg.name]
  if sensor.data.found is None:
    return torch.zeros(env.num_envs, device=env.device)
  return (torch.sum((sensor.data.found > 0).float(), dim=-1) > 0).float()


def palm_detach_frequency(
  env: "ManagerBasedRlEnv",
  sensor_cfg: SceneEntityCfg = SceneEntityCfg("palm_object_found"),
  distal_sensor_cfg: SceneEntityCfg = SceneEntityCfg("distal_finger_object_found"),
) -> torch.Tensor:
  palm_sensor = env.scene[sensor_cfg.name]
  distal_sensor = env.scene[distal_sensor_cfg.name]
  if palm_sensor.data.found is None or distal_sensor.data.found is None:
    return torch.zeros(env.num_envs, device=env.device)
  palm_found = (palm_sensor.data.found > 0).any(dim=-1)
  distal_found = (distal_sensor.data.found > 0).any(dim=-1)
  return (~palm_found & distal_found).float()


def cube_survival_steps(env: "ManagerBasedRlEnv") -> torch.Tensor:
  return env.episode_length_buf.float()


def success_interval_sum(
  env: "ManagerBasedRlEnv",
  command_name: str = "reorient_command",
) -> torch.Tensor:
  command = env.command_manager.get_term(command_name)
  return command.success_interval_sum


def success_interval_count(
  env: "ManagerBasedRlEnv",
  command_name: str = "reorient_command",
) -> torch.Tensor:
  command = env.command_manager.get_term(command_name)
  return command.success_interval_count


def curriculum_progress(
  env: "ManagerBasedRlEnv",
  command_name: str = "reorient_command",
) -> torch.Tensor:
  command = env.command_manager.get_term(command_name)
  return command.goal_reach_count.float()
