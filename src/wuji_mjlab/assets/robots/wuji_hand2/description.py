# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
"""Turn the vendor WUJI Hand 2 glove MJCF into the task-named model.

Shared by the training configs and the deploy renderers, which load this file by
path, so it must not import torch, mjlab or any other wuji_mjlab module.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from collections.abc import Mapping
from pathlib import Path

import mujoco
import numpy as np
import wuji_hand2_2_description

HAND_SIDES = ("right", "left")
_ROOTS = ("mount", "palm")
# Vendor hardware collision bitmasks: exclude same-side cover contype (right: bit 3/8; left: bit 2/4).
HAND2_HARDWARE_CONTYPE = 2
HAND2_HARDWARE_CONAFFINITY = 0x7FFFFFF7
HAND2_HARDWARE_CONAFFINITY_BY_SIDE: dict[str, int] = {
  "right": 0x7FFFFFF7,
  "left": 0x7FFFFFFB,
}


def hand2_hardware_conaffinity(hand_side: str = "right") -> int:
  check_hand_side(hand_side)
  return HAND2_HARDWARE_CONAFFINITY_BY_SIDE[hand_side]


# Firmware MIT_V2 effort_limit caps (N*m); higher values are silently clamped and fail deploy readback.
HAND2_FIRMWARE_TORQUE_LIMITS_NM: dict[str, float] = {
  "right_finger1_joint1": 0.8272,
  "right_finger1_joint2": 0.709,
  "right_finger1_joint3": 0.4432,
  "right_finger1_joint4": 0.2658,
  "right_finger2_joint1": 0.8272,
  "right_finger2_joint2": 0.3346,
  "right_finger2_joint3": 0.3346,
  "right_finger2_joint4": 0.3346,
  "right_finger3_joint1": 0.8272,
  "right_finger3_joint2": 0.3346,
  "right_finger3_joint3": 0.3346,
  "right_finger3_joint4": 0.3346,
  "right_finger4_joint1": 0.8272,
  "right_finger4_joint2": 0.3346,
  "right_finger4_joint3": 0.3346,
  "right_finger4_joint4": 0.3346,
  "right_finger5_joint1": 0.8922,
  "right_finger5_joint2": 0.223,
  "right_finger5_joint3": 0.223,
  "right_finger5_joint4": 0.223,
}


def hand2_firmware_torque_limits(hand_side: str = "right") -> dict[str, float]:
  """Return per-joint firmware torque ceilings (N*m) for ``hand_side``."""
  check_hand_side(hand_side)
  return {
    side_name(joint, hand_side): limit
    for joint, limit in HAND2_FIRMWARE_TORQUE_LIMITS_NM.items()
  }


def apply_hand2_torque_limits(
  spec: mujoco.MjSpec, force_limits: Mapping[str, float]
) -> mujoco.MjSpec:
  """Apply matching actuator and joint torque limits so neither clips ahead of the other."""
  actuators = {actuator.target: actuator for actuator in spec.actuators}
  for joint_name, limit in force_limits.items():
    try:
      actuator = actuators[joint_name]
    except KeyError as exc:
      raise ValueError(f"missing WUJI Hand 2 actuator for {joint_name!r}") from exc
    actuator.forcerange = (-limit, limit)
    actuator.forcelimited = mujoco.mjtLimited.mjLIMITED_TRUE
    joint = spec.joint(joint_name)
    joint.actfrcrange = (-limit, limit)
    joint.actfrclimited = mujoco.mjtLimited.mjLIMITED_TRUE
  return spec


def check_hand_side(hand_side: str) -> None:
  if hand_side not in HAND_SIDES:
    raise ValueError(
      f"Unsupported hand_side {hand_side!r}; expected one of {HAND_SIDES}."
    )


def side_name(name: str, hand_side: str) -> str:
  check_hand_side(hand_side)
  if hand_side == "right":
    return name
  for right_token, left_token in (
    ("wujihand2_2-right", "wujihand2_2-left"),
    ("wujihand2-right", "wujihand2-left"),
    ("right_", "left_"),
    ("r_", "l_"),
  ):
    if name.startswith(right_token):
      return left_token + name[len(right_token) :]
  return name


def _side_table(
  table: dict[str, dict[str, str]], hand_side: str
) -> dict[str, dict[str, str]]:
  check_hand_side(hand_side)
  return {
    kind: {
      side_name(source, hand_side): side_name(target, hand_side)
      for source, target in entries.items()
    }
    for kind, entries in table.items()
  }


_RIGHT_TASK_NAMES: dict[str, dict[str, str]] = {
  "body": {
    "r_wrist": "right_palm_link",
    "r_thumb_proximal": "right_finger1_link1",
    "r_thumb_proximal_abd": "right_finger1_link2",
    "r_thumb_middle": "right_finger1_link3",
    "r_thumb_distal": "right_finger1_link4",
    "r_thumb_tip_sensor_frame": "right_finger1_tip_sensor",
    "r_index_finger_proximal": "right_finger2_link1",
    "r_index_finger_proximal_abd": "right_finger2_link2",
    "r_index_finger_middle": "right_finger2_link3",
    "r_index_finger_distal": "right_finger2_link4",
    "r_index_finger_tip_sensor_frame": "right_finger2_tip_sensor",
    "r_middle_finger_proximal": "right_finger3_link1",
    "r_middle_finger_proximal_abd": "right_finger3_link2",
    "r_middle_finger_middle": "right_finger3_link3",
    "r_middle_finger_distal": "right_finger3_link4",
    "r_middle_finger_tip_sensor_frame": "right_finger3_tip_sensor",
    "r_ring_finger_proximal": "right_finger4_link1",
    "r_ring_finger_proximal_abd": "right_finger4_link2",
    "r_ring_finger_middle": "right_finger4_link3",
    "r_ring_finger_distal": "right_finger4_link4",
    "r_ring_finger_tip_sensor_frame": "right_finger4_tip_sensor",
    "r_pinky_proximal": "right_finger5_link1",
    "r_pinky_proximal_abd": "right_finger5_link2",
    "r_pinky_middle": "right_finger5_link3",
    "r_pinky_distal": "right_finger5_link4",
    "r_pinky_tip_sensor_frame": "right_finger5_tip_sensor",
    "r_mount": "right_mount",
  },
  "joint": {
    "r_thumb_cmc_flex": "right_finger1_joint1",
    "r_thumb_cmc_abd": "right_finger1_joint2",
    "r_thumb_mcp": "right_finger1_joint3",
    "r_thumb_ip": "right_finger1_joint4",
    "r_index_finger_mcp_flex": "right_finger2_joint1",
    "r_index_finger_mcp_abd": "right_finger2_joint2",
    "r_index_finger_pip": "right_finger2_joint3",
    "r_index_finger_dip": "right_finger2_joint4",
    "r_middle_finger_mcp_flex": "right_finger3_joint1",
    "r_middle_finger_mcp_abd": "right_finger3_joint2",
    "r_middle_finger_pip": "right_finger3_joint3",
    "r_middle_finger_dip": "right_finger3_joint4",
    "r_ring_finger_mcp_flex": "right_finger4_joint1",
    "r_ring_finger_mcp_abd": "right_finger4_joint2",
    "r_ring_finger_pip": "right_finger4_joint3",
    "r_ring_finger_dip": "right_finger4_joint4",
    "r_pinky_mcp_flex": "right_finger5_joint1",
    "r_pinky_mcp_abd": "right_finger5_joint2",
    "r_pinky_pip": "right_finger5_joint3",
    "r_pinky_dip": "right_finger5_joint4",
  },
  "site": {
    "r_thumb_tip": "right_finger1_tip",
    "r_index_finger_tip": "right_finger2_tip",
    "r_middle_finger_tip": "right_finger3_tip",
    "r_ring_finger_tip": "right_finger4_tip",
    "r_pinky_tip": "right_finger5_tip",
    "r_wrist_imu_frame": "right_wrist_imu_frame",
  },
  "actuator": {
    "r_THJ0": "right_finger1_joint1_actuator",
    "r_THJ1": "right_finger1_joint2_actuator",
    "r_THJ2": "right_finger1_joint3_actuator",
    "r_THJ3": "right_finger1_joint4_actuator",
    "r_FFJ0": "right_finger2_joint1_actuator",
    "r_FFJ1": "right_finger2_joint2_actuator",
    "r_FFJ2": "right_finger2_joint3_actuator",
    "r_FFJ3": "right_finger2_joint4_actuator",
    "r_MFJ0": "right_finger3_joint1_actuator",
    "r_MFJ1": "right_finger3_joint2_actuator",
    "r_MFJ2": "right_finger3_joint3_actuator",
    "r_MFJ3": "right_finger3_joint4_actuator",
    "r_RFJ0": "right_finger4_joint1_actuator",
    "r_RFJ1": "right_finger4_joint2_actuator",
    "r_RFJ2": "right_finger4_joint3_actuator",
    "r_RFJ3": "right_finger4_joint4_actuator",
    "r_LFJ0": "right_finger5_joint1_actuator",
    "r_LFJ1": "right_finger5_joint2_actuator",
    "r_LFJ2": "right_finger5_joint3_actuator",
    "r_LFJ3": "right_finger5_joint4_actuator",
  },
  "mesh": {
    "r_wrist": "r_wrist",
    "r_thumb_proximal": "r_thumb_proximal",
    "r_thumb_proximal_abd": "r_thumb_proximal_abd",
    "r_thumb_middle": "r_thumb_middle",
    "r_thumb_distal": "r_thumb_distal",
    "r_thumb_tip_sensor_frame": "r_thumb_tip_sensor_frame",
    "r_index_finger_proximal": "r_index_finger_proximal",
    "r_index_finger_proximal_abd": "r_index_finger_proximal_abd",
    "r_index_finger_middle": "r_index_finger_middle",
    "r_index_finger_distal": "r_index_finger_distal",
    "r_index_finger_tip_sensor_frame": "r_index_finger_tip_sensor_frame",
    "r_middle_finger_proximal": "r_middle_finger_proximal",
    "r_middle_finger_proximal_abd": "r_middle_finger_proximal_abd",
    "r_middle_finger_middle": "r_middle_finger_middle",
    "r_middle_finger_distal": "r_middle_finger_distal",
    "r_middle_finger_tip_sensor_frame": "r_middle_finger_tip_sensor_frame",
    "r_ring_finger_proximal": "r_ring_finger_proximal",
    "r_ring_finger_proximal_abd": "r_ring_finger_proximal_abd",
    "r_ring_finger_middle": "r_ring_finger_middle",
    "r_ring_finger_distal": "r_ring_finger_distal",
    "r_ring_finger_tip_sensor_frame": "r_ring_finger_tip_sensor_frame",
    "r_pinky_proximal": "r_pinky_proximal",
    "r_pinky_proximal_abd": "r_pinky_proximal_abd",
    "r_pinky_middle": "r_pinky_middle",
    "r_pinky_distal": "r_pinky_distal",
    "r_pinky_tip_sensor_frame": "r_pinky_tip_sensor_frame",
    "r_mount": "r_mount",
  },
  "collision_geom": {
    "r_wrist": "right_palm_collision",
    "r_thumb_proximal": "right_finger1_link1_col",
    "r_thumb_proximal_abd": "right_finger1_link2_col",
    "r_thumb_middle": "right_finger1_link3_col",
    "r_thumb_distal": "right_finger1_link4_col",
    "r_thumb_tip_sensor_frame": "right_finger1_tip_sensor_col",
    "r_index_finger_proximal": "right_finger2_link1_col",
    "r_index_finger_proximal_abd": "right_finger2_link2_col",
    "r_index_finger_middle": "right_finger2_link3_col",
    "r_index_finger_distal": "right_finger2_link4_col",
    "r_index_finger_tip_sensor_frame": "right_finger2_tip_sensor_col",
    "r_middle_finger_proximal": "right_finger3_link1_col",
    "r_middle_finger_proximal_abd": "right_finger3_link2_col",
    "r_middle_finger_middle": "right_finger3_link3_col",
    "r_middle_finger_distal": "right_finger3_link4_col",
    "r_middle_finger_tip_sensor_frame": "right_finger3_tip_sensor_col",
    "r_ring_finger_proximal": "right_finger4_link1_col",
    "r_ring_finger_proximal_abd": "right_finger4_link2_col",
    "r_ring_finger_middle": "right_finger4_link3_col",
    "r_ring_finger_distal": "right_finger4_link4_col",
    "r_ring_finger_tip_sensor_frame": "right_finger4_tip_sensor_col",
    "r_pinky_proximal": "right_finger5_link1_col",
    "r_pinky_proximal_abd": "right_finger5_link2_col",
    "r_pinky_middle": "right_finger5_link3_col",
    "r_pinky_distal": "right_finger5_link4_col",
    "r_pinky_tip_sensor_frame": "right_finger5_tip_sensor_col",
    "r_mount": "right_mount_col",
  },
}

_FINGER_COVERS = {
  "r_thumb_palm_cover": (1, 1),
  "r_index_palm_cover": (2, 1),
  "r_middle_palm_cover": (3, 1),
  "r_ring_palm_cover": (4, 1),
  "r_pinky_proximal_cover": (5, 1),
  "r_index_finger_proximal_abd_cover": (2, 2),
  "r_middle_finger_proximal_abd_cover": (3, 2),
  "r_ring_finger_proximal_abd_cover": (4, 2),
  "r_pinky_proximal_abd_cover": (5, 2),
  "r_thumb_middle_cover": (1, 3),
  "r_index_finger_middle_cover": (2, 3),
  "r_middle_finger_middle_cover": (3, 3),
  "r_ring_finger_middle_cover": (4, 3),
  "r_pinky_middle_cover": (5, 3),
}
_PALM_COVERS = {
  "r_adductor_pollicis_cover": "adductor_pollicis",
  "r_thenar_cover": "thenar",
  "r_midpalm_cover": "midpalm",
  "r_hypothenar_cover": "hypothenar",
  "r_palm_index_cover": "index",
  "r_palm_middle_cover": "middle",
  "r_palm_ring_cover": "ring",
}
_GLOVE_NAIL_MESHES = tuple(
  f"r_{finger}_distal_{part}"
  for finger in ("thumb", "index_finger", "middle_finger", "ring_finger", "pinky")
  for part in ("nail_cap", "black_remainder")
)


def _task_names(hand_side: str) -> dict[str, dict[str, str]]:
  base = _side_table(_RIGHT_TASK_NAMES, hand_side)
  body = dict(base["body"])
  mesh = dict(base["mesh"])
  collision = dict(base["collision_geom"])
  for source, (finger, link) in _FINGER_COVERS.items():
    upstream = side_name(source, hand_side)
    body[upstream] = f"{hand_side}_finger{finger}_link{link}_cover"
    collision[upstream] = f"{hand_side}_finger{finger}_link{link}_cover_col"
    mesh[upstream] = upstream
  for source, part in _PALM_COVERS.items():
    upstream = side_name(source, hand_side)
    body[upstream] = f"{hand_side}_palm_{part}_cover"
    collision[upstream] = f"{hand_side}_palm_{part}_cover_col"
    mesh[upstream] = upstream
  for source in _GLOVE_NAIL_MESHES:
    upstream = side_name(source, hand_side)
    mesh[upstream] = upstream
  return {
    **base,
    "model": {f"wujihand2_2-{hand_side}-glove": f"wujihand2_2-{hand_side}-glove-mjlab"},
    "body": body,
    "mesh": mesh,
    "collision_geom": collision,
  }


WUJI_HAND2_TASK_NAMES_BY_SIDE = {
  hand_side: _task_names(hand_side) for hand_side in HAND_SIDES
}


def hand2_palm_cover_bodies(hand_side: str = "right") -> tuple[str, ...]:
  check_hand_side(hand_side)
  return tuple(f"{hand_side}_palm_{part}_cover" for part in _PALM_COVERS.values())


_RENAMED = ("body", "joint", "site", "actuator", "mesh")
_UNCOVERED = (
  "sensors",
  "tendons",
  "equalities",
  "pairs",
  "cameras",
  "lights",
  "materials",
  "textures",
  "hfields",
  "skins",
  "flexes",
  "keys",
  "numerics",
  "texts",
  "tuples",
  "frames",
  "plugins",
)


def _require_bijection(kind: str, present: list[str], table: dict[str, str]) -> None:
  targets = list(table.values())
  if sorted(present) != sorted(table) or len(set(targets)) != len(targets):
    raise ValueError(
      f"WUJI Hand 2 {kind} names disagree with the task-name table: "
      f"unmapped={sorted(set(present) - set(table))} absent={sorted(set(table) - set(present))} "
      f"duplicate_targets={sorted({t for t in targets if targets.count(t) > 1})}"
    )


def _apply_task_names(
  spec: mujoco.MjSpec, names: dict[str, dict[str, str]]
) -> mujoco.MjSpec:
  uncovered = [kind for kind in _UNCOVERED if getattr(spec, kind)]
  if uncovered:
    raise ValueError(
      f"WUJI Hand 2 MJCF has {uncovered}; the task-name table does not cover them"
    )
  bodies = [body for body in spec.bodies if body.name != "world"]
  elements = {
    "body": bodies,
    "joint": list(spec.joints),
    "site": list(spec.sites),
    "actuator": list(spec.actuators),
    "mesh": list(spec.meshes),
  }
  _require_bijection("model", [spec.modelname], names["model"])
  for kind in _RENAMED:
    _require_bijection(kind, [element.name for element in elements[kind]], names[kind])
  _require_bijection(
    "collision_geom", [body.name for body in bodies], names["collision_geom"]
  )
  if any(geom.name and (geom.contype or geom.conaffinity) for geom in spec.geoms):
    raise ValueError("WUJI Hand 2 collidable upstream geoms are expected to be unnamed")
  collision_geoms = []
  for body in bodies:
    collidable = [geom for geom in body.geoms if geom.contype or geom.conaffinity]
    if len(collidable) != 1:
      raise ValueError(
        f"WUJI Hand 2 body {body.name!r} has {len(collidable)} collidable geoms; expected 1"
      )
    collision_geoms.append((collidable[0], names["collision_geom"][body.name]))
  for actuator in spec.actuators:
    if (
      actuator.trntype != mujoco.mjtTrn.mjTRN_JOINT
      or actuator.refsite
      or actuator.slidersite
    ):
      raise ValueError(
        f"WUJI Hand 2 actuator {actuator.name!r} is not a plain joint actuator"
      )
    actuator.target = names["joint"][actuator.target]
  for exclude in spec.excludes:
    exclude.bodyname1 = names["body"][exclude.bodyname1]
    exclude.bodyname2 = names["body"][exclude.bodyname2]
  for geom in spec.geoms:
    if geom.type == mujoco.mjtGeom.mjGEOM_MESH:
      geom.meshname = names["mesh"][geom.meshname]
  spec.modelname = names["model"][spec.modelname]
  for kind in _RENAMED:
    for element in elements[kind]:
      element.name = names[kind][element.name]
  for geom, name in collision_geoms:
    geom.name = name
  joints = {joint.name for joint in spec.joints}
  bodies_after = {body.name for body in spec.bodies}
  meshes = {mesh.name for mesh in spec.meshes}
  live = (
    sum(actuator.target in joints for actuator in spec.actuators),
    sum(
      e.bodyname1 in bodies_after and e.bodyname2 in bodies_after for e in spec.excludes
    ),
    sum(
      g.meshname in meshes for g in spec.geoms if g.type == mujoco.mjtGeom.mjGEOM_MESH
    ),
  )
  expected = (
    len(spec.actuators),
    len(spec.excludes),
    sum(g.type == mujoco.mjtGeom.mjGEOM_MESH for g in spec.geoms),
  )
  if live != expected:
    raise ValueError(
      f"WUJI Hand 2 references left dangling after renaming: live={live} expected={expected}"
    )
  return spec


def _strip_imu_sensors(spec: mujoco.MjSpec, hand_side: str) -> None:
  sensors = list(spec.sensors)
  imu = {f"{hand_side[0]}_wrist_imu_{kind}" for kind in ("acc", "gyro")}
  if {sensor.name for sensor in sensors} != imu:
    raise ValueError(
      f"WUJI Hand 2 sensors {sorted(s.name for s in sensors)} differ from the "
      f"dropped IMU sensors {sorted(imu)}"
    )
  for sensor in sensors:
    spec.delete(sensor)


def _strip_materials(spec: mujoco.MjSpec) -> None:
  for geom in spec.geoms:
    geom.material = ""
  for material in list(spec.materials):
    spec.delete(material)


def _strip_mount_collision(spec: mujoco.MjSpec, hand_side: str) -> None:
  spec.delete(spec.geom(f"{hand_side}_mount_col"))


def _palm_rooted_xml(xml_path: Path, hand_side: str = "right") -> str:
  """Return the upstream MJCF with the palm as root and the mount as its child."""
  check_hand_side(hand_side)
  prefix = hand_side[0]
  mount_name = f"{prefix}_mount"
  palm_name = f"{prefix}_wrist"
  root = ET.parse(xml_path).getroot()
  worldbody = root.find("worldbody")
  if worldbody is None or [(e.tag, e.get("name")) for e in worldbody] != [
    ("body", mount_name)
  ]:
    raise ValueError(
      f"{xml_path}: expected the worldbody to hold only body {mount_name!r}"
    )
  mount = worldbody[0]
  palms = [e for e in mount if e.tag == "body"]
  if (
    [palm.get("name") for palm in palms] != [palm_name]
    or set(mount.attrib) != {"name"}
    or any(e.tag not in ("inertial", "geom", "body") for e in mount)
    or not set(palms[0].attrib) <= {"name", "pos", "quat"}
  ):
    raise ValueError(
      f"{xml_path}: expected {mount_name!r} at the origin holding only geoms "
      f"and body {palm_name!r}"
    )
  palm = palms[0]
  pos = np.array(palm.attrib.pop("pos", "0 0 0").split(), dtype=np.float64)
  quat = np.array(palm.attrib.pop("quat", "1 0 0 0").split(), dtype=np.float64)
  mount_pos, mount_quat = np.zeros(3), np.zeros(4)
  mujoco.mju_negPose(mount_pos, mount_quat, pos, quat / np.linalg.norm(quat))
  mount.remove(palm)
  worldbody.remove(mount)
  mount.set("pos", " ".join(repr(float(v)) for v in mount_pos))
  mount.set("quat", " ".join(repr(float(v)) for v in mount_quat))
  palm.append(mount)
  worldbody.append(palm)
  return ET.tostring(root, encoding="unicode")


def _get_assets(xml_path: Path, meshdir: str) -> dict[str, bytes]:
  assets: dict[str, bytes] = {}
  mesh_root = (xml_path.parent / meshdir).resolve()
  for pattern in ("*.STL", "*.stl"):
    for path in mesh_root.rglob(pattern):
      if path.is_file():
        rel = path.relative_to(mesh_root).as_posix()
        assets[f"{meshdir}/{rel}" if meshdir else rel] = path.read_bytes()
  return assets


def glove_xml_path(hand_side: str = "right") -> Path:
  """Return the WUJI Hand 2 glove MJCF path."""
  check_hand_side(hand_side)
  return wuji_hand2_2_description.root() / "mjcf" / f"{hand_side}_with_glove.xml"


def palm_pose_in_mount(
  hand_side: str = "right",
) -> tuple[tuple[float, float, float], tuple[float, float, float, float]]:
  """Vendor-authored pose of the palm in the mount frame, read from the MJCF."""
  wrist = mujoco.MjSpec.from_file(str(glove_xml_path(hand_side))).body(
    f"{hand_side[0]}_wrist"
  )
  return tuple(float(v) for v in wrist.pos), tuple(float(v) for v in wrist.quat)


def load_hand2_spec(
  xml_path: Path,
  hand_side: str = "right",
  root: str = "mount",
  *,
  strip_mount_collision: bool = True,
) -> mujoco.MjSpec:
  """Load the glove MJCF as the task-named model.

  ``root="mount"`` keeps the vendor tree with the mount as root; ``root="palm"``
  makes the palm the root and hangs the mount off it.
  """
  check_hand_side(hand_side)
  if root not in _ROOTS:
    raise ValueError(f"Unsupported root {root!r}; expected one of {_ROOTS}.")
  if not xml_path.is_file():
    raise FileNotFoundError(
      f"WUJI Hand 2 MJCF not found: {xml_path}. Reinstall the "
      "wuji-hand2-2-description package with `pixi install`."
    )
  if root == "palm":
    spec = mujoco.MjSpec.from_string(_palm_rooted_xml(xml_path, hand_side))
    # Resolve meshdir against the MJCF's directory, as MjSpec.from_file does.
    spec.modelfiledir = str(xml_path.parent)
  else:
    spec = mujoco.MjSpec.from_file(str(xml_path))
  spec.assets = _get_assets(xml_path, spec.meshdir)
  _strip_imu_sensors(spec, hand_side)
  _strip_materials(spec)
  spec = _apply_task_names(spec, WUJI_HAND2_TASK_NAMES_BY_SIDE[hand_side])
  if strip_mount_collision:
    _strip_mount_collision(spec, hand_side)
  return spec
