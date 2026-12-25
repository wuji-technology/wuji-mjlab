# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
def get_wuji_hand_cfg(hand_side: str = "right"):
  from .wuji_hand import get_wuji_hand_cfg as _get_wuji_hand_cfg

  return _get_wuji_hand_cfg(hand_side=hand_side)


def get_wuji_hand2_cfg(
  hand_side: str = "right",
  root: str = "mount",
  *,
  strip_mount_collision: bool = True,
):
  from .wuji_hand2 import get_wuji_hand2_cfg as _get_wuji_hand2_cfg

  return _get_wuji_hand2_cfg(
    hand_side=hand_side,
    root=root,
    strip_mount_collision=strip_mount_collision,
  )


__all__ = ["get_wuji_hand_cfg", "get_wuji_hand2_cfg"]
