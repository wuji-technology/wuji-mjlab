#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
"""Automated success rate evaluation for the reorient policy in MuJoCo (mjlab)."""

from __future__ import annotations

import os
import sys

# Select a windowed GL backend before any mujoco GL state is initialised.
if "--no-viewer" not in sys.argv[1:] and (
  os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")
):
  os.environ.setdefault("MUJOCO_GL", "glfw")

from wuji_mjlab.tasks.reorient.tooling.eval_core import main  # noqa: E402

if __name__ == "__main__":
  main()
