# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
"""Load the shared hand2 loader by path: the deploy environment has no wuji_mjlab package."""
import importlib.util
from pathlib import Path

import mujoco

_DESCRIPTION_PATH = (
  Path(__file__).resolve().parents[3]
  / "src/wuji_mjlab/assets/robots/wuji_hand2/description.py"
)
_spec = importlib.util.spec_from_file_location("wuji_hand2_description", _DESCRIPTION_PATH)
description = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(description)


def load_hand_spec(xml_path: Path) -> mujoco.MjSpec:
  return description.load_hand2_spec(xml_path, "right", "palm")
