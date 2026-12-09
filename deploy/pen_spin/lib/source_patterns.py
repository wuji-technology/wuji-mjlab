# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
"""Build a pen-specific codebook from the delivered source artwork only.

IDs are local indices in face_mapping.json order, then row/column order within
each face. They do not refer to any predefined ArUco dictionary. Canonical
orientation is the patch orientation in its delivered texture.
"""
from __future__ import annotations

import cv2
import numpy as np

DICTIONARY_NAME = "SOURCE_1X2_18"


def make_dictionary(bits):
    raw = np.asarray(bits)
    if raw.ndim != 3 or raw.shape[1:] != (4, 4) or not np.all((raw == 0) | (raw == 1)):
        raise ValueError("source codebook must contain binary 4x4 matrices")
    matrices = raw.astype(np.uint8)
    distances = [np.count_nonzero(a != np.rot90(b, rotation))
                 for i, a in enumerate(matrices) for j, b in enumerate(matrices)
                 for rotation in range(4) if i != j or rotation != 0]
    if not distances or min(distances) == 0:
        raise ValueError("source patterns have duplicate codes or ambiguous rotations")
    byte_list = np.concatenate([cv2.aruco.Dictionary_getByteListFromBits(b) for b in matrices])
    # Exact matching: do not silently repair or substitute source patterns.
    return cv2.aruco.Dictionary(byte_list, 4, 0), int(min(distances))
