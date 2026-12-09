# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
"""Locate public robot and object assets for deployment."""

import importlib.util
from functools import lru_cache
from pathlib import Path
from types import ModuleType

import mujoco

from .constants import check_gen_side


_REPO_ROOT = Path(__file__).resolve().parents[3]
REPO_ASSETS_DIR = _REPO_ROOT / "src" / "wuji_mjlab" / "assets"
HAND1_DESCRIPTION_DIR = REPO_ASSETS_DIR / "robots" / "wuji-description" / "hand" / "body-with-soft"
HAND2_DESCRIPTION_PATH = REPO_ASSETS_DIR / "robots" / "wuji_hand2" / "description.py"
_HAND2_INSTALL_HINT = (
  "Install the wuji-hand2-2-description package with `pixi install -e reorient-deploy`."
)


def hand_mjcf_path(gen: int, hand_side: str) -> Path:
  if gen == 1:
    xml_path = HAND1_DESCRIPTION_DIR / "mjcf" / f"{hand_side}_simplified.xml"
  elif gen == 2:
    try:
      xml_path = _hand2_description().glove_xml_path(hand_side)
    except ModuleNotFoundError as error:
      raise ModuleNotFoundError(
        f"{error}. {_HAND2_INSTALL_HINT}", name=error.name
      ) from error
  else:
    raise ValueError(f"gen must be 1 or 2, got {gen!r}")
  if not xml_path.exists():
    hint = (
      "Fetch the wuji-description submodule with `git submodule update --init`."
      if gen == 1
      else _HAND2_INSTALL_HINT
    )
    raise FileNotFoundError(f"WUJI Hand {gen} MJCF not found: {xml_path}. {hint}")
  return xml_path


# WUJI Hand 1: the training loader's task edits, applied the same way.
_HAND1_COLLISION_GEOMS = (
  "right_palm_collision", "right_finger1_link2_col", "right_finger1_link2_softbody_col",
  "right_finger1_link3_col", "right_finger1_link4_col",
  *(f"right_finger{f}_link{link}_col" for f in range(2, 6) for link in (2, 3, 4)),
)
_HAND1_TIP_SITES = {
  "right_finger1_link4": (0.00026399, -0.00020119, 0.032808),
  "right_finger2_link4": (-0.000749345, 0.0, 0.024),
  "right_finger3_link4": (-0.00075, 0.0, 0.024),
  "right_finger4_link4": (-0.000811164, 0.0, 0.0239995),
  "right_finger5_link4": (-0.000828016, 0.0, 0.0259994),
}
_HAND1_PALM_EXCLUDES = (
  "right_finger1_link1", "right_finger1_link2", "right_finger2_link2",
  "right_finger3_link2", "right_finger4_link2", "right_finger5_link2",
)


def _apply_hand1_task_edits(spec: mujoco.MjSpec) -> mujoco.MjSpec:
  if spec.modelname != "wujihand-right" or spec.sites or spec.excludes:
    raise ValueError(f"WUJI Hand 1 MJCF {spec.modelname!r} is not the upstream hand the task edits expect")
  spec.modelname = "wujihand-right-mjlab"
  builtin = mujoco.MjSpec()
  spec.option.jacobian = builtin.option.jacobian
  spec.option.tolerance = builtin.option.tolerance
  spec.option.timestep = 0.01
  spec.option.integrator = mujoco.mjtIntegrator.mjINT_EULER
  spec.option.iterations = 5
  spec.option.ls_iterations = 8
  spec.option.disableflags |= mujoco.mjtDisableBit.mjDSBL_EULERDAMP
  default = builtin.default.geom
  for geom in spec.geoms:
    if (
      list(geom.friction) != list(default.friction) or list(geom.solref) != list(default.solref)
      or list(geom.solimp) != list(default.solimp) or geom.priority != default.priority
    ):
      raise ValueError(f"WUJI Hand 1 geom on {geom.parent.name!r} sets its own contact")
    if geom.group == default.group:
      geom.group = 3
    geom.friction = (0.7, 0.005, 0.0001)
    geom.solref = (0.02, 1.5)
    geom.priority = 1
  for geom in spec.geoms:
    if not (geom.contype or geom.conaffinity):
      continue
    body = geom.parent.name
    if body == "right_palm_link":
      geom.name = "right_palm_collision"
    elif geom.meshname.endswith("_softbody_simplified"):
      geom.name = f"{body}_softbody_col"
    else:
      geom.name = f"{body}_col"
  named = sorted(geom.name for geom in spec.geoms if geom.name)
  if named != sorted(_HAND1_COLLISION_GEOMS):
    raise ValueError(f"WUJI Hand 1 collision geoms {named} differ from {sorted(_HAND1_COLLISION_GEOMS)}")
  for body, pos in _HAND1_TIP_SITES.items():
    spec.body(body).add_site(name=f"{body.removesuffix('_link4')}_tip", pos=pos, group=4)
  for link in _HAND1_PALM_EXCLUDES:
    spec.add_exclude(bodyname1="right_palm_link", bodyname2=link)
  return spec


@lru_cache(maxsize=None)
def _hand2_description() -> ModuleType:
  # Deployment must remain usable without importing the training stack.
  spec = importlib.util.spec_from_file_location(
    "wuji_hand2_description", HAND2_DESCRIPTION_PATH
  )
  module = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(module)
  return module


def load_hand_spec(gen: int, hand_side: str) -> mujoco.MjSpec:
  check_gen_side(gen, hand_side)
  xml_path = hand_mjcf_path(gen, hand_side)

  if gen == 1:
    return _apply_hand1_task_edits(mujoco.MjSpec.from_file(str(xml_path)))
  return _hand2_description().load_hand2_spec(xml_path, hand_side)
