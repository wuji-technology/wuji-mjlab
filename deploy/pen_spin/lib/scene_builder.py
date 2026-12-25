# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
"""Compose a deployment viewer from the shared robot and pen MJCF assets."""

from __future__ import annotations

import warnings
from pathlib import Path

import mujoco
import numpy as np

from lib.hand2_model import description, load_hand_spec

_HERE = Path(__file__).resolve().parent
ROOT = _HERE.parents[2]
ASSETS = ROOT / "src" / "wuji_mjlab" / "assets"

# The robot MJCF comes from the published wuji-hand2-2-description package and
# the pen MJCF from the shared training assets. Do not copy task-specific deploy
# variants here: each physical asset keeps a single XML.
ROBOT_MJCF = description.glove_xml_path("right")
SCENE_XML = _HERE.parent / "scenes" / "deploy.xml"
PEN_MJCF = ASSETS / "objects" / "aruco_pen250" / "xmls" / "pen_tracking.xml"

#: Calibrated tag100 -> physical wrist pose, metres and wxyz quaternion.
PALM_MOUNT_POS = (-0.08441049950924943, 0.00300004, -0.0309017758746512)
PALM_MOUNT_QUAT = (
    0.5416685725611728, 0.45452740016366616,
    0.45452740016366616, 0.5416685725611728,
)

ROBOT_MOUNT_BODY = "tag100_body"

def _attach(
    world: mujoco.MjSpec,
    child_path: Path,
    body_name: str | None,   # None -> worldbody
    *,
    prefix: str = "",
    pos=(0.0, 0.0, 0.0),
    quat=(1.0, 0.0, 0.0, 0.0),
) -> None:
    """Attach an entity while preserving its asset-relative mesh paths."""
    child = (load_hand_spec(child_path) if child_path == ROBOT_MJCF
             else mujoco.MjSpec.from_file(str(child_path)))
    parent = world.worldbody if body_name is None else world.body(body_name)
    if parent is None:
        raise KeyError(
            f"scene has no body {body_name!r} to attach {child_path.name} under; "
            f"the scene XML must declare it (see lib/scene_builder module docstring)"
        )
    frame = parent.add_frame()
    frame.pos = list(pos)
    frame.quat = list(quat)
    # The entities' <option> blocks conflict on attach; the scene is never
    # stepped, so silence that warning and keep real warnings visible.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*Attach conflict.*")
        world.attach(child, prefix=prefix, frame=frame)


#: Translucent blue for the ghost overlay hand.
GHOST_RGBA = (0.2, 0.6, 1.0, 0.3)


VIEWER_CAM_LOOKAT_OFFSET = (-0.02, 0.0, 0.02)
VIEWER_CAM_DISTANCE = 0.46
VIEWER_CAM_AZIMUTH = -53.5
VIEWER_CAM_ELEVATION = -19.5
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


def _apply_hq_render(world: mujoco.MjSpec) -> None:
    lit_horizon = _lit_floor_horizon(VIEWER_CAM_AZIMUTH, VIEWER_CAM_ELEVATION)
    lift = np.array([0.035, 0.035, 0.035])
    world.visual.quality.shadowsize = 8192
    world.visual.quality.offsamples = 4
    world.visual.map.haze = 0.38
    world.visual.map.shadowclip = 5.0
    world.visual.map.fogstart = 1.8
    world.visual.map.fogend = 5.0
    world.visual.rgba.haze = [*lit_horizon.tolist(), 1.0]
    world.visual.rgba.fog = [*lit_horizon.tolist(), 1.0]
    world.visual.headlight.ambient = list(_HQ_HEADLIGHT_AMBIENT)
    world.visual.headlight.diffuse = list(_HQ_HEADLIGHT_DIFFUSE)
    world.visual.headlight.specular = list(_HQ_HEADLIGHT_SPECULAR)

    for tex in world.textures:
        if tex.type == mujoco.mjtTexture.mjTEXTURE_SKYBOX:
            tex.rgb1 = np.clip(lit_horizon + lift, 0.0, 1.0).tolist()
            tex.rgb2 = np.clip(lit_horizon - lift, 0.0, 1.0).tolist()
        elif tex.name == "groundplane":
            tex.rgb1 = list(_HQ_CHECKER_RGB1)
            tex.rgb2 = list(_HQ_CHECKER_RGB2)
            tex.markrgb = list(_HQ_CHECKER_MARKRGB)

    for mat in world.materials:
        if mat.name == "groundplane":
            mat.texuniform = True
            mat.texrepeat = [14, 14]
            mat.reflectance = 0.0
            mat.specular = 0.03
            mat.shininess = 0.15

    debug_geoms = {
        "tag100_x",
        "tag100_y",
        "tag100_z",
        "palm_frame_x",
        "palm_frame_y",
        "palm_frame_z",
    }
    debug_sites = {"wuji_mount_frame", "tag100_frame", "palm_frame"}
    for body in world.bodies:
        for site in body.sites:
            if site.name in debug_sites:
                site.group = 3
        for geom in body.geoms:
            if geom.name == "floor":
                geom.pos = [0.0, 0.0, -0.20]
                geom.size = [0.0, 0.0, 0.05]
                geom.contype = 0
                geom.conaffinity = 0
                continue
            if geom.name in debug_geoms:
                geom.group = 3
                continue
            if (geom.contype or geom.conaffinity) and body.name != "cube":
                geom.group = 3
            elif body.name.startswith("ghost_"):
                if "_finger" in body.name:
                    geom.rgba = [0.55, 0.58, 0.62, 0.10]
                else:
                    geom.group = 3

    for light in list(world.lights):
        world.delete(light)

    wb = world.worldbody
    focus_center = np.array(PALM_MOUNT_POS, dtype=np.float64)
    for theta, phi, diffuse, specular, castshadow in _HQ_HEMISPHERE_LIGHTS:
        ldir = _hemisphere_light_dir(VIEWER_CAM_AZIMUTH, VIEWER_CAM_ELEVATION, theta, phi)
        wb.add_light(
            pos=(focus_center - 1.2 * ldir).tolist(),
            dir=ldir.tolist(),
            type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
            diffuse=list(diffuse),
            specular=list(specular),
            castshadow=castshadow,
        )


def build(*, ghost: bool = False, hq_render: bool = False) -> mujoco.MjModel:
    """Compose and compile the deployment viewer scene.

    Args:
        ghost: Add a translucent, non-colliding reference hand.
        hq_render: Apply studio lighting and neutral silver-grey ground.

    Returns:
        The compiled model for pose visualization."""
    world = mujoco.MjSpec.from_file(str(SCENE_XML))
    # MjSpec.attach mutates keyframes, so preserve them before adding joints.
    authored_keys = [(k.name, list(k.qpos), list(k.ctrl)) for k in world.keys]
    # Authored keyframes require the hand joints before the object freejoint.
    _attach(world, ROBOT_MJCF, ROBOT_MOUNT_BODY,
            pos=PALM_MOUNT_POS, quat=PALM_MOUNT_QUAT)
    if ghost:
        _attach(world, ROBOT_MJCF, ROBOT_MOUNT_BODY, prefix="ghost_",
                pos=PALM_MOUNT_POS, quat=PALM_MOUNT_QUAT)
        _make_ghost(world)
    _attach(world, PEN_MJCF, None)

    _rebuild_keyframes(world, authored_keys, ghost=ghost)
    _add_palm_frame_viz(world)
    if hq_render:
        _apply_hq_render(world)
    return world.compile()


#: Finger DoF of one hand. The scene keyframe is authored for ONE hand plus the
#: object; the ghost copy adds this many more qpos slots in between.
ROBOT_NQ = 20


def _rebuild_keyframes(world: mujoco.MjSpec, authored, *, ghost: bool) -> None:
    """Restore keyframes after attachment changes the joint layout."""
    for key, (_name, qpos, ctrl) in zip(world.keys, authored, strict=True):
        hand, obj = qpos[:ROBOT_NQ], qpos[ROBOT_NQ:]
        key.qpos = hand + (hand if ghost else []) + obj
        key.ctrl = ctrl[:ROBOT_NQ]


def _make_ghost(world: mujoco.MjSpec) -> None:
    """Remove actuation and collisions from the reference hand overlay."""
    # Ghost actuators would change the control-array layout.
    for act in list(world.actuators):
        if act.name.startswith("ghost_"):
            world.delete(act)
    for body in world.bodies:
        if not body.name.startswith("ghost_"):
            continue
        for geom in list(body.geoms):
            # Collision geoms carry contype/conaffinity; the overlay has none.
            # (Element removal is spec.delete(el) — MjsGeom has no .delete().)
            if geom.contype or geom.conaffinity:
                world.delete(geom)
                continue
            geom.rgba = list(GHOST_RGBA)
            geom.density = 0.0


def _add_palm_frame_viz(world: mujoco.MjSpec) -> None:
    """Add a wrist-frame marker beneath the attached palm."""
    palm = world.body("right_palm_link")
    if palm is None:                       # entity not attached (shouldn't happen)
        return
    frame_body = palm.add_body(name="palm_frame_body", pos=[0.0, 0.0, 0.05])
    frame_body.add_site(name="palm_frame", pos=[0.0, 0.0, 0.0], group=0,
                        type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.005, 0, 0],
                        rgba=[1, 1, 0, 1])
    # Assign quaternions directly: geom.alt.euler does not update these spec geoms.
    R = 0.7071067811865476
    axes = (("x", [0.02, 0, 0], [R, 0, R, 0], [1, 0, 0, 0.9]),
            ("y", [0, 0.02, 0], [R, R, 0, 0], [0, 1, 0, 0.9]),
            ("z", [0, 0, 0.02], [1, 0, 0, 0], [0, 0, 1, 0.9]))
    for axis, pos, quat, rgba in axes:
        frame_body.add_geom(
            name=f"palm_frame_{axis}", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            pos=pos, quat=quat, size=[0.003, 0.02, 0], rgba=rgba, group=0,
            contype=0, conaffinity=0, mass=0.0,
        )
