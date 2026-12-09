# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
"""Source pen (+Z shaft) versus tracking pen (+X shaft) body frames.

The tracking pen loaded by get_tracking_pen_spec is the source geometry rotated by
Ry(+90), so measured poses are right-multiplied by Ry(-90).
This changes orientation coordinates, never the pen center or wrist frame.
"""
import numpy as np

from lib.math_utils import normalize_quat, quat_mul

TRACKING_IN_SOURCE_QUAT = np.array([2**-.5, 0., -2**-.5, 0.])


def source_to_tracking(quat):
    return normalize_quat(quat_mul(np.asarray(quat), TRACKING_IN_SOURCE_QUAT))
