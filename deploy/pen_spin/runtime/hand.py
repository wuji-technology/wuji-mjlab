# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
"""Hand output: the driver facade plus the joint-limit clamp.

Two implementations behind one surface — the real WUJI Hand 2 over wuji_sdk, and a
perfect-actuator stub for ``--no-hardware`` whose reported position echoes the
last commanded target and whose reported joint velocity is zero. The stub lives
here, next to the thing it stands in for, rather than in the deploy entry script.

The clamp is the last thing between a policy and a physical finger, so it is a
plain function: ``clamp_to_limits`` is called by the loop and by the equivalence
check, and there is no path to the SDK that skips it.
"""

from __future__ import annotations

import numpy as np
from lib.config_loader import get_joint_limits

ACTION_DIM = 20


def joint_limits() -> tuple[np.ndarray, np.ndarray]:
    """(lower, upper) as (5,4), from the deployment hand MJCF.

    Same source the real driver reports, so the stub and the hardware agree and
    an SDK<->MuJoCo identity check stays meaningful.
    """
    lims = get_joint_limits()
    return lims[:, 0].reshape(5, 4), lims[:, 1].reshape(5, 4)


def clamp_to_limits(target20: np.ndarray, lower, upper) -> np.ndarray:
    """(20,) command -> (5,4) clamped into the mechanical range."""
    return np.clip(np.asarray(target20, dtype=np.float64).reshape(5, 4), lower, upper)


class StubController:
    """Perfect actuator: reports back whatever was last commanded."""

    def __init__(self, seed_5x4: np.ndarray):
        self._target = np.asarray(seed_5x4, dtype=np.float64).reshape(5, 4).copy()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def get_joint_actual_position(self) -> np.ndarray:
        return self._target.copy()

    def get_joint_actual_velocity(self) -> np.ndarray:
        return np.zeros((5, 4), dtype=np.float64)

    def set_joint_target_position(self, value_array) -> None:
        self._target = np.asarray(value_array, dtype=np.float64).reshape(5, 4).copy()

    def close(self) -> None:
        pass


class StubHand:
    """--no-hardware stand-in.

    All controller call sites share ONE StubController so the target latch is
    continuous across phases (no jump back to the seed between ease and loop).
    """

    is_real = False

    def __init__(self, lower, upper, seed_5x4):
        self._lower = np.asarray(lower, dtype=np.float64).reshape(5, 4)
        self._upper = np.asarray(upper, dtype=np.float64).reshape(5, 4)
        self._ctrl = StubController(seed_5x4)

    def realtime_controller(self, *_, **__) -> StubController:
        return self._ctrl

    def read_joint_actual_position(self) -> np.ndarray:
        return self._ctrl.get_joint_actual_position()

    def read_joint_actual_velocity(self) -> np.ndarray:
        return self._ctrl.get_joint_actual_velocity()

    def read_joint_upper_limit(self) -> np.ndarray:
        return self._upper.copy()

    def read_joint_lower_limit(self) -> np.ndarray:
        return self._lower.copy()

    def write_joint_enabled(self, *_, **__) -> None:
        pass

    def close(self) -> None:
        pass


def connect_real(*, serial_number: str | None,
                 kp: np.ndarray, kd: np.ndarray, torque_limit: np.ndarray,
                 servo_hz: float, interp_s: float):
    """Open the WUJI Hand 2 in MIT_V2. Raises on any failure — there is no fallback driver.

    ``kp`` (N*m/rad), ``kd`` (N*m*s/rad) and ``torque_limit`` (N*m) are the policy
    package's per-joint (20,) vectors in finger-major order. The adapter writes them
    to the device and reads them back before it will enable the motors.

    ``interp_s`` is passed explicitly rather than left to the adapter's default:
    it is the servo ramp window and must be exactly one control period, so the
    caller — who is the only one holding the checkpoint's ctrl_dt — is the only
    one who can state it.

    Import is local because lib.hand2_adapter pulls in wuji_sdk, which a
    --no-hardware or sim-only machine need not have installed.
    """
    from lib.hand2_adapter import Hand2Compat

    hand = Hand2Compat(
        serial_number=serial_number,
        kp=kp, kd=kd, torque_limit=torque_limit,
        servo_hz=servo_hz, interp_s=interp_s,
    )
    hand.is_real = True
    return hand
