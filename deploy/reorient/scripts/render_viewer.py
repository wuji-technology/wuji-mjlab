#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
"""Passive render viewer (process 3 of 3) — visualization only, no policy/hardware."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np
from wuji_reorient_deploy import config_loader, constants
from wuji_reorient_deploy.constants import check_gen_side, load_constants
from wuji_reorient_deploy.math_utils import quat_apply, quat_mul
from wuji_reorient_deploy.repo_assets import REPO_ASSETS_DIR, load_hand_spec
from wuji_reorient_deploy.zmq_bridge import CubeReceiver, GoalReceiver, JointReceiver

_CUBE_HALF = 0.027  # 54 mm cube
_GOAL_OFFSET = np.array([0.0, 0.12, 0.0])

# MuJoCo consumes cube textures in [+X, -X, +Y, -Y, +Z, -Z] order, while the
# filenames encode physical-face labels rather than axis names.
_CUBE_FACES = [
  "RIGHT_purple",
  "LEFT_blue",
  "TOP_red",
  "BOTTOM_cyan",
  "FRONT_green",
  "BACK_black",
]


def _ry(deg: float) -> np.ndarray:
  """Quaternion (w,x,y,z) for a rotation about the world Y axis."""
  a = np.radians(deg) * 0.5
  return np.array([np.cos(a), 0.0, np.sin(a), 0.0], dtype=np.float64)


def _root_quat(const: constants.Constants, tilt_deg: float) -> np.ndarray:
  return quat_mul(_ry(-tilt_deg), const.root_quat)


def _pkg_assets_root() -> Path:
  assets = REPO_ASSETS_DIR
  if not assets.is_dir():
    raise RuntimeError(
      f"expected wuji_mjlab assets at {assets} (repo checkout layout: "
      "deploy/ and src/wuji_mjlab/ live under the same repo root). If this "
      "script was copied out of the wuji-mjlab checkout, put it back or "
      "run it from within the repo."
    )
  return assets


def _cube_tex_dir() -> Path:
  return _pkg_assets_root() / "objects" / "inhand_object" / "textures"


def _place_palm(
  spec: mujoco.MjSpec,
  const: constants.Constants,
  hand_side: str,
  root_quat: np.ndarray,
) -> None:
  # The glove MJCF keeps the mount as the kinematic root with the palm as its
  # child, so the world pose must be applied to that root, not to the palm.
  palm = spec.body(f"{hand_side}_palm_link")
  chain: list[mujoco.MjsBody] = []
  root = palm
  while root.parent.name != "world":
    chain.append(root)
    root = root.parent
  palm_in_root_pos = np.zeros(3)
  palm_in_root_quat = np.array([1.0, 0.0, 0.0, 0.0])
  for body in reversed(chain):
    palm_in_root_pos = palm_in_root_pos + quat_apply(
      palm_in_root_quat, np.asarray(body.pos, dtype=np.float64)
    )
    palm_in_root_quat = quat_mul(
      palm_in_root_quat, np.asarray(body.quat, dtype=np.float64)
    )
  root_body_quat = quat_mul(root_quat, palm_in_root_quat * [1.0, -1.0, -1.0, -1.0])
  root.quat = root_body_quat.tolist()
  root.pos = (const.root_pos - quat_apply(root_body_quat, palm_in_root_pos)).tolist()


_HQ_CAMERA_AZIMUTH = -94.5
_HQ_CAMERA_ELEVATION = -26.0
_HQ_CAMERA_DISTANCE = 0.38

_HQ_CHECKER_RGB1 = (0.960, 0.965, 0.972)
_HQ_CHECKER_RGB2 = (0.875, 0.888, 0.905)
_HQ_CHECKER_MARKRGB = (0.830, 0.845, 0.868)
_HQ_HEADLIGHT_AMBIENT = (0.35, 0.35, 0.36)
_HQ_HEADLIGHT_DIFFUSE = (0.16, 0.16, 0.16)
_HQ_HEADLIGHT_SPECULAR = (0.17, 0.18, 0.19)
_HQ_HEMISPHERE_LIGHTS = (
  (46.0, 148.0, (0.34, 0.34, 0.34), (0.20, 0.21, 0.22), True),
  (38.0, 48.0, (0.06, 0.06, 0.06), (0.15, 0.16, 0.17), False),
  (40.0, -45.0, (0.04, 0.04, 0.04), (0.13, 0.14, 0.15), False),
  (40.0, -135.0, (0.04, 0.04, 0.04), (0.14, 0.15, 0.16), False),
  (80.0, 95.0, (0.05, 0.05, 0.05), (0.20, 0.21, 0.23), False),
  (82.0, 152.0, (0.05, 0.05, 0.05), (0.22, 0.23, 0.25), False),
  (82.0, 26.0, (0.05, 0.05, 0.05), (0.20, 0.21, 0.23), False),
  (78.0, -145.0, (0.04, 0.04, 0.04), (0.17, 0.18, 0.19), False),
  (76.0, -75.0, (0.05, 0.05, 0.05), (0.17, 0.18, 0.19), False),
  (136.0, 138.0, (0.03, 0.03, 0.04), (0.34, 0.36, 0.39), False),
  (134.0, 92.0, (0.03, 0.03, 0.04), (0.30, 0.32, 0.35), False),
  (136.0, 42.0, (0.03, 0.03, 0.04), (0.32, 0.34, 0.37), False),
  (130.0, -155.0, (0.02, 0.02, 0.03), (0.22, 0.23, 0.25), False),
  (130.0, -25.0, (0.02, 0.02, 0.03), (0.22, 0.23, 0.25), False),
)


def _hemisphere_light_dir(
  azimuth_deg: float, elevation_deg: float, theta_deg: float, phi_deg: float
) -> np.ndarray:
  az = np.radians(azimuth_deg)
  el = np.radians(elevation_deg)
  fwd = np.array(
    [np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], dtype=np.float64
  )
  v_to_cam = -fwd
  right = np.array([np.sin(az), -np.cos(az), 0.0], dtype=np.float64)
  up = np.cross(right, fwd)
  up /= max(np.linalg.norm(up), 1e-8)
  th = np.radians(theta_deg)
  ph = np.radians(phi_deg)
  l_vec = np.cos(th) * v_to_cam + np.sin(th) * (np.cos(ph) * right + np.sin(ph) * up)
  l_vec /= max(np.linalg.norm(l_vec), 1e-8)
  return -l_vec


def _lit_floor_horizon(azimuth_deg: float, elevation_deg: float) -> np.ndarray:
  az = np.radians(azimuth_deg)
  el = np.radians(elevation_deg)
  v_to_cam = -np.array(
    [np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], dtype=np.float64
  )
  e_z = np.array(_HQ_HEADLIGHT_AMBIENT, dtype=np.float64) + np.array(
    _HQ_HEADLIGHT_DIFFUSE, dtype=np.float64
  ) * max(0.0, float(v_to_cam[2]))
  for theta, phi, diffuse, _spec, _shadow in _HQ_HEMISPHERE_LIGHTS:
    ldir = _hemisphere_light_dir(azimuth_deg, elevation_deg, theta, phi)
    e_z += np.array(diffuse, dtype=np.float64) * max(0.0, float(-ldir[2]))
  mean_albedo = (
    0.47 * np.array(_HQ_CHECKER_RGB1)
    + 0.47 * np.array(_HQ_CHECKER_RGB2)
    + 0.06 * np.array(_HQ_CHECKER_MARKRGB)
  )
  return np.clip(mean_albedo * e_z, 0.0, 1.0)


def _apply_hq_lights(wb, focus_center: np.ndarray) -> None:
  for theta, phi, diffuse, specular, castshadow in _HQ_HEMISPHERE_LIGHTS:
    ldir = _hemisphere_light_dir(
      _HQ_CAMERA_AZIMUTH, _HQ_CAMERA_ELEVATION, theta, phi
    )
    wb.add_light(
      pos=(focus_center - 1.2 * ldir).tolist(),
      dir=ldir.tolist(),
      type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
      diffuse=list(diffuse),
      specular=list(specular),
      castshadow=castshadow,
    )


def _hide_collision_geoms(spec: mujoco.MjSpec) -> None:
  for body in spec.bodies:
    for geom in body.geoms:
      if geom.contype or geom.conaffinity:
        geom.group = 3


def _build_scene(
  const: constants.Constants,
  gen: int,
  hand_side: str,
  root_quat: np.ndarray,
  *,
  hq_render: bool = False,
) -> mujoco.MjModel:
  spec = load_hand_spec(gen, hand_side)
  if hq_render:
    _hide_collision_geoms(spec)
  elif gen == 2:
    for body in spec.bodies:
      if body.name.endswith("_cover"):
        for geom in body.geoms:
          if not geom.contype and not geom.conaffinity:
            geom.rgba = [0.95, 0.45, 0.08, 1.0]
  spec.visual.global_.offwidth = 1280
  spec.visual.global_.offheight = 960
  lit_horizon = None
  if hq_render:
    lit_horizon = _lit_floor_horizon(_HQ_CAMERA_AZIMUTH, _HQ_CAMERA_ELEVATION)
    spec.visual.quality.shadowsize = 8192
    spec.visual.quality.offsamples = 4
    spec.visual.map.haze = 0.38
    spec.visual.map.shadowclip = 5.0
    spec.visual.map.fogstart = 0.75
    spec.visual.map.fogend = 2.05
    spec.visual.rgba.haze = [*lit_horizon.tolist(), 1.0]
    spec.visual.rgba.fog = [*lit_horizon.tolist(), 1.0]
    spec.visual.headlight.ambient = list(_HQ_HEADLIGHT_AMBIENT)
    spec.visual.headlight.diffuse = list(_HQ_HEADLIGHT_DIFFUSE)
    spec.visual.headlight.specular = list(_HQ_HEADLIGHT_SPECULAR)

  _place_palm(spec, const, hand_side, root_quat)
  palm = spec.body(f"{hand_side}_palm_link")

  ghost_spec = load_hand_spec(gen, hand_side)
  _place_palm(ghost_spec, const, hand_side, root_quat)
  ghost_mat = ghost_spec.add_material(name="hand_ghost")
  ghost_mat.rgba = [0.55, 0.58, 0.62, 0.10] if hq_render else [0.1, 0.8, 1.0, 0.25]
  for body in ghost_spec.bodies:
    for geom in body.geoms:
      is_col = bool(geom.contype or geom.conaffinity)
      geom.material = "hand_ghost"
      geom.rgba = ghost_mat.rgba
      geom.group = 3 if (hq_render and is_col) else 2
      geom.contype = 0
      geom.conaffinity = 0
  spec.attach(ghost_spec, prefix="target/", frame=spec.worldbody.add_frame())

  wb = spec.worldbody

  if hq_render:
    lift = np.array([0.035, 0.035, 0.035])
    spec.add_texture(
      name="sky",
      type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
      builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
      rgb1=np.clip(lit_horizon + lift, 0.0, 1.0).tolist(),
      rgb2=np.clip(lit_horizon - lift, 0.0, 1.0).tolist(),
      width=512,
      height=512,
    )
    spec.add_texture(
      name="grid",
      type=mujoco.mjtTexture.mjTEXTURE_2D,
      builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
      mark=mujoco.mjtMark.mjMARK_EDGE,
      rgb1=list(_HQ_CHECKER_RGB1),
      rgb2=list(_HQ_CHECKER_RGB2),
      markrgb=list(_HQ_CHECKER_MARKRGB),
      width=512,
      height=512,
    )
    gmat = spec.add_material(name="grid")
    gmat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "grid"
    gmat.texuniform = True
    gmat.texrepeat = [14, 14]
    gmat.reflectance = 0.0
    gmat.specular = 0.03
    gmat.shininess = 0.15
  else:
    spec.add_texture(
      name="sky",
      type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
      builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
      rgb1=[0.3, 0.5, 0.7],
      rgb2=[0.0, 0.0, 0.05],
      width=512,
      height=512,
    )
    spec.add_texture(
      name="grid",
      type=mujoco.mjtTexture.mjTEXTURE_2D,
      builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
      rgb1=[0.2, 0.3, 0.4],
      rgb2=[0.1, 0.15, 0.2],
      width=512,
      height=512,
    )
    gmat = spec.add_material(name="grid")
    gmat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "grid"
    gmat.texrepeat = [6, 6]
    gmat.reflectance = 0.1

  cube_tex = _cube_tex_dir()
  ctex = spec.add_texture(name="cube", type=mujoco.mjtTexture.mjTEXTURE_CUBE)
  ctex.cubefiles = [str(cube_tex / f"{f}.png") for f in _CUBE_FACES]
  cmat = spec.add_material(name="cube")
  cmat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "cube"
  gcmat = spec.add_material(name="cube_ghost")
  gcmat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "cube"
  gcmat.rgba = [1.0, 1.0, 1.0, 0.5]

  if hq_render:
    _apply_hq_lights(wb, np.asarray(const.root_pos, dtype=np.float64))
  else:
    wb.add_light(pos=[0, 0, 2.0], dir=[0, 0, -1], diffuse=[0.7, 0.7, 0.7])
    wb.add_light(pos=[0.6, -0.6, 1.5], dir=[-0.4, 0.4, -1], diffuse=[0.4, 0.4, 0.4])
  # WUJI Hand 2 collision geoms inherit group 3, which the viewer hides; visualization
  # geoms must override the inherited group.
  wb.add_geom(
    type=mujoco.mjtGeom.mjGEOM_PLANE,
    pos=[0.0, 0.0, float(const.root_pos[2] - 0.14)] if hq_render else [0.0, 0.0, 0.0],
    size=[0, 0, 0.05] if hq_render else [2, 2, 0.1],
    material="grid",
    group=2,
    contype=0,
    conaffinity=0,
  )

  if not hq_render:
    L = 0.20
    axes = (
      ([1, 0, 0, 1], [L, 0, 0]),
      ([0, 1, 0, 1], [0, L, 0]),
      ([0, 0, 1, 1], [0, 0, L]),
    )
    for rgba, end in axes:
      wb.add_geom(
        type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        fromto=[0, 0, 0, *end],
        size=[0.007, 0, 0],
        rgba=rgba,
        group=2,
        contype=0,
        conaffinity=0,
      )

    # Wrist-tag frame triad — THE frame the cube pose (cube_pos_tag /
    # cube_quat_tag) is expressed in, so the reference to check cube obs against.
    tag_pos = const.root_pos + quat_apply(root_quat, const.tag_in_palm_pos)
    tag_quat = quat_mul(root_quat, const.tag_in_palm_quat)
    tagb = wb.add_body(name="tag_frame", pos=tag_pos.tolist(), quat=tag_quat.tolist())
    Lt = 0.08
    for rgba, end in (
      ([1, 0, 0, 1], [Lt, 0, 0]),
      ([0, 1, 0, 1], [0, Lt, 0]),
      ([0, 0, 1, 1], [0, 0, Lt]),
    ):
      tagb.add_geom(
        type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        fromto=[0, 0, 0, *end],
        size=[0.005, 0, 0],
        rgba=rgba,
        group=2,
        contype=0,
        conaffinity=0,
      )

    Lb = 0.12
    for rgba, end in (
      ([1, 0, 0, 1], [Lb, 0, 0]),
      ([0, 1, 0, 1], [0, Lb, 0]),
      ([0, 0, 1, 1], [0, 0, Lb]),
    ):
      palm.add_geom(
        type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        fromto=[0, 0, 0, *end],
        size=[0.006, 0, 0],
        rgba=rgba,
        group=2,
        contype=0,
        conaffinity=0,
      )

    wrist_pos = next((list(g.pos) for g in palm.geoms if "wrist" in (g.name or "")), None)
    if wrist_pos is None:
      wrist_pos = [0.000250158, 0.00300004, 0.0284999]
    wx, wy, wz = wrist_pos
    Lw = 0.10
    for rgba, end in (
      ([1, 0, 0, 1], [wx + Lw, wy, wz]),
      ([0, 1, 0, 1], [wx, wy + Lw, wz]),
      ([0, 0, 1, 1], [wx, wy, wz + Lw]),
    ):
      palm.add_geom(
        type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        fromto=[wx, wy, wz, *end],
        size=[0.0045, 0, 0],
        rgba=rgba,
        group=2,
        contype=0,
        conaffinity=0,
      )

  # Keep fallback/offscreen framing bounded to the hand workspace rather than
  # the full 2 m floor; the interactive viewer overrides cam below.
  spec.stat.center = [0.0, 0.0, 0.28]
  spec.stat.extent = 0.75

  def _add_body_axes(body, L=0.055, r=0.004):
    if hq_render:
      return
    # L > _CUBE_HALF, so the axes stick out past the cube faces.
    for rgba, end in (
      ([1, 0, 0, 1], [L, 0, 0]),
      ([0, 1, 0, 1], [0, L, 0]),
      ([0, 0, 1, 1], [0, 0, L]),
    ):
      body.add_geom(
        type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        fromto=[0, 0, 0, *end],
        size=[r, 0, 0],
        rgba=rgba,
        group=2,
        contype=0,
        conaffinity=0,
      )

  cube = wb.add_body(name="obs_cube", pos=[0, 0, 0.6])
  cube.add_freejoint()
  cube.add_geom(
    type=mujoco.mjtGeom.mjGEOM_BOX,
    size=[_CUBE_HALF] * 3,
    material="cube",
    group=2,
    contype=0,
    conaffinity=0,
  )
  _add_body_axes(cube)

  goal = wb.add_body(
    name="goal_cube", mocap=True, pos=(const.root_pos + _GOAL_OFFSET).tolist()
  )
  goal.add_geom(
    type=mujoco.mjtGeom.mjGEOM_BOX,
    size=[_CUBE_HALF] * 3,
    material="cube_ghost",
    group=2,
    contype=0,
    conaffinity=0,
  )
  _add_body_axes(goal)

  wb.add_camera(name="view", pos=[0.5, -0.5, 0.8], xyaxes=[0.7, 0.7, 0, -0.3, 0.3, 0.9])
  return spec.compile()


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument(
    "--gen",
    type=int,
    choices=(1, 2),
    default=2,
    help="hand generation (default: 2)",
  )
  ap.add_argument("--hand", choices=["right", "left"], required=True)
  ap.add_argument(
    "--tilt-deg",
    type=float,
    default=10.0,
    help="Downward pitch of the fixed hand mount (deg, about world Y)",
  )
  ap.add_argument(
    "--cube-port",
    type=int,
    default=None,
    help="cube pose SUB port (default: config/control.yaml)",
  )
  ap.add_argument(
    "--hq-render",
    action=argparse.BooleanOptionalAction,
    default=True,
    help="use studio lighting and silver-grey ground with debug frames and collision "
    "geoms hidden (on by default; pass --no-hq-render for the raw debug view or "
    "lower GPU load)",
  )
  args = ap.parse_args()
  try:
    check_gen_side(args.gen, args.hand)
  except ValueError as e:
    ap.error(str(e))

  const = load_constants(args.gen, args.hand)
  root_quat = _root_quat(const, args.tilt_deg)
  model = _build_scene(const, args.gen, args.hand, root_quat, hq_render=args.hq_render)
  data = mujoco.MjData(model)

  jnames = constants.joint_names(args.hand)
  qadr = np.array([model.joint(n).qposadr[0] for n in jnames])
  target_qadr = np.array(
    [model.joint(f"target/{n}").qposadr[0] for n in jnames]
  )
  _cube_bid = model.body("obs_cube").id
  cube_qadr = model.jnt_qposadr[
    model.body_jntadr[_cube_bid]
  ]
  goal_mid = model.body("goal_cube").mocapid[0]

  tag_pos = const.root_pos + quat_apply(root_quat, const.tag_in_palm_pos)
  tag_quat = quat_mul(root_quat, const.tag_in_palm_quat)

  cube_port = args.cube_port if args.cube_port is not None else config_loader.cube_port()
  goal_port = config_loader.goal_port()
  joint_port = config_loader.joint_port()
  cube_recv = CubeReceiver(port=cube_port)
  goal_recv = GoalReceiver()
  joint_recv = JointReceiver()

  data.qpos[qadr] = const.default_joint_pos
  data.qpos[target_qadr] = const.default_joint_pos
  data.qpos[cube_qadr : cube_qadr + 7] = [*tag_pos, 1, 0, 0, 0]
  mujoco.mj_forward(model, data)

  print(
    f"[render_viewer] gen={args.gen} hand={args.hand}; subscribing "
    f"{cube_port}/{goal_port}/{joint_port}. Ctrl+C to quit."
  )
  with mujoco.viewer.launch_passive(model, data) as viewer:
    with viewer.lock():
      lookat = np.asarray(const.root_pos, dtype=np.float64) + np.array([0.02, 0.04, 0.04])
      viewer.cam.lookat[:] = lookat
      viewer.cam.distance = _HQ_CAMERA_DISTANCE
      viewer.cam.azimuth = _HQ_CAMERA_AZIMUTH
      viewer.cam.elevation = _HQ_CAMERA_ELEVATION
    last_report = 0.0
    while viewer.is_running():
      q_target = joint_recv.latest()
      q_measured = joint_recv.latest_measured()
      joint_status = "NO"
      if q_target is not None and q_target.shape[0] == const.num_joints:
        data.qpos[target_qadr] = q_target
        if q_measured is not None and q_measured.shape[0] == const.num_joints:
          data.qpos[qadr] = q_measured
          joint_status = "measured+target-ghost"
        else:
          data.qpos[qadr] = q_target
          joint_status = "target-only"
      cube_pos_tag, cube_quat_tag = cube_recv.latest()
      cube_pos_w = tag_pos + quat_apply(tag_quat, cube_pos_tag)
      cube_quat_w = quat_mul(tag_quat, cube_quat_tag)
      data.qpos[cube_qadr : cube_qadr + 3] = cube_pos_w
      data.qpos[cube_qadr + 3 : cube_qadr + 7] = cube_quat_w
      data.mocap_quat[goal_mid] = quat_mul(tag_quat, goal_recv.latest())
      mujoco.mj_forward(model, data)
      viewer.sync()
      now = time.monotonic()
      if now - last_report > 2.0:
        print(
          f"[render_viewer] cube msgs={cube_recv.count} "
          f"joints={joint_status}  "
          f"cube_pos_tag={np.round(cube_pos_tag, 3)}",
          flush=True,
        )
        last_report = now
      time.sleep(1.0 / 60.0)


if __name__ == "__main__":
  main()
