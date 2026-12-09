# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
"""Event terms shared by the WUJI hand tasks."""

from __future__ import annotations

import torch
from mjlab.envs.mdp.dr.geom import _recompute_geom_bounds
from mjlab.envs.mdp.events import resolve_env_ids
from mjlab.managers.event_manager import requires_model_fields
from mjlab.managers.scene_entity_config import SceneEntityCfg

_DEFAULT_OBJECT_CFG = SceneEntityCfg("object")


@requires_model_fields("geom_solref", "geom_solimp")
def randomize_contact_params(
  env,
  env_ids,
  robot_cfg: SceneEntityCfg = SceneEntityCfg(
    "robot", geom_names=(".*palm_.*", ".*finger.*_col")
  ),
  solref_timeconst_range: tuple[float, float] = (1.0, 2.0),
  solref_dampratio_range: tuple[float, float] = (0.8, 1.2),
  solimp_width_range: tuple[float, float] = (1.0, 2.0),
  solimp_dmin_range: tuple[float, float] | None = None,
) -> None:
  """Randomize contact solver parameters on hand collision geoms."""
  env_ids = resolve_env_ids(env, env_ids)
  if env_ids.numel() == 0:
    return

  asset = env.scene[robot_cfg.name]
  geom_ids = asset.indexing.geom_ids[robot_cfg.geom_ids].long()

  default_solref = env.sim.get_default_field("geom_solref")[geom_ids]
  default_solimp = env.sim.get_default_field("geom_solimp")[geom_ids]

  env_grid, geom_grid = torch.meshgrid(env_ids.long(), geom_ids, indexing="ij")

  tc_scale = torch.empty(env_ids.numel(), 1, device=env.device).uniform_(
    float(solref_timeconst_range[0]), float(solref_timeconst_range[1])
  )
  env.sim.model.geom_solref[env_grid, geom_grid, 0] = (
    default_solref[:, 0].unsqueeze(0) * tc_scale
  )

  dr_scale = torch.empty(env_ids.numel(), 1, device=env.device).uniform_(
    float(solref_dampratio_range[0]), float(solref_dampratio_range[1])
  )
  env.sim.model.geom_solref[env_grid, geom_grid, 1] = (
    default_solref[:, 1].unsqueeze(0) * dr_scale
  )

  width_scale = torch.empty(env_ids.numel(), 1, device=env.device).uniform_(
    float(solimp_width_range[0]), float(solimp_width_range[1])
  )
  env.sim.model.geom_solimp[env_grid, geom_grid, 2] = (
    default_solimp[:, 2].unsqueeze(0) * width_scale
  )

  if solimp_dmin_range is not None:
    dmin_scale = torch.empty(env_ids.numel(), 1, device=env.device).uniform_(
      float(solimp_dmin_range[0]), float(solimp_dmin_range[1])
    )
    env.sim.model.geom_solimp[env_grid, geom_grid, 0] = (
      default_solimp[:, 0].unsqueeze(0) * dmin_scale
    )


@requires_model_fields("geom_size", "geom_rbound", "geom_aabb")
def randomize_geom_size_uniform(
  env,
  env_ids,
  asset_cfg: SceneEntityCfg = _DEFAULT_OBJECT_CFG,
  scale_range: tuple[float, float] = (0.85, 1.15),
) -> None:
  # mjlab's resolve_env_ids returns int32 for None; meshgrid needs the geom ids' int64.
  env_ids = resolve_env_ids(env, env_ids).long()
  if env_ids.numel() == 0:
    return

  asset = env.scene[asset_cfg.name]
  geom_ids = asset.indexing.geom_ids[asset_cfg.geom_ids].long()
  default_size = env.sim.get_default_field("geom_size")

  scales = torch.empty(len(env_ids), 1, 1, device=env.device).uniform_(
    float(scale_range[0]),
    float(scale_range[1]),
  )

  env_grid, geom_grid = torch.meshgrid(env_ids, geom_ids, indexing="ij")
  env.sim.model.geom_size[env_grid, geom_grid] = (
    default_size[geom_ids].unsqueeze(0) * scales
  )
  _recompute_geom_bounds(env, env_ids.int(), asset_cfg)


@requires_model_fields("geom_pos")
class randomize_geom_pos_uniform:
  """Offset geoms from their default position by per-axis uniform noise.

  Offsets are redrawn from the default model on every call, so they never accumulate.
  This stands in for a rest-offset jitter on mesh geoms: a negative ``geom_margin``
  has no effect on their convex pairs and any non-zero one drops the pair's
  multi-contact manifold in MuJoCo Warp. The offset projected on any contact normal
  has standard deviation ``max_offset / sqrt(3)``, like a uniform jitter of
  half-width ``max_offset`` along the normal.
  """

  def __init__(self, cfg, env):
    asset_cfg = cfg.params["asset_cfg"]
    asset = env.scene[asset_cfg.name]
    self._geom_ids = asset.indexing.geom_ids[asset_cfg.geom_ids].long()
    self._default_pos = env.sim.get_default_field("geom_pos")[self._geom_ids].clone()
    self._noise = torch.empty(
      (env.num_envs, self._geom_ids.numel(), 3), device=env.device
    )

  def __call__(
    self, env, env_ids, asset_cfg: SceneEntityCfg, max_offset: float
  ) -> None:
    del asset_cfg
    geom_pos = env.sim.model.geom_pos
    if env_ids is None:
      self._noise.uniform_(-max_offset, max_offset).add_(self._default_pos)
      geom_pos[:, self._geom_ids] = self._noise
      return
    noise = self._noise[: env_ids.numel()]
    noise.uniform_(-max_offset, max_offset).add_(self._default_pos)
    geom_pos[env_ids[:, None], self._geom_ids] = noise
