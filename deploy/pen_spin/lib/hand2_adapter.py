# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
"""Hand driver facade over ``wuji_sdk`` for WUJI Hand 2, driven in MIT_V2.

The adapter exposes one stable 20-joint surface to the runtime. The method
names below are the SDK-facing contract:

    Hand2Compat(kp=, kd=, torque_limit=)
      .read_joint_upper_limit() (5,4)    <- hand MJCF joint ranges
      .read_joint_lower_limit() (5,4)       (hand.xml-consistent, so the
      .read_joint_actual_position() (5,4)    SDK<->MuJoCo identity check holds)
      .read_joint_actual_velocity() (5,4)
      .write_joint_enabled(bool)
      .realtime_controller(...) ctx      ~ ctrl.get_joint_actual_position()
                                           ctrl.get_joint_actual_velocity()
                                           ctrl.set_joint_target_position(5x4)

The hand runs in the SDK's MIT_V2 control mode only, which needs firmware 3.1.0
or newer. ``kp`` (N*m/rad), ``kd`` (N*m*s/rad) and ``torque_limit`` (N*m) are
per-joint 20-vectors in finger-major order. They are written while the joints
are disabled and read back before every enable.

The SDK state IDs map to the same finger-major order as the shared MJCF;
commands stream position targets through the SDK's joint command stream.

There is no command-side low-pass filter: smoothing is the position gains
(kp/kd) plus the servo-thread interpolation below.
"""

from __future__ import annotations

import math
import re
import threading
import time

import numpy as np

from lib.config_loader import get_joint_limits

# Commands faster than the firmware loop overwrite its target latch.
DEFAULT_SERVO_HZ = 1000.0
# The runtime must override this fallback with its control period to avoid interrupted ramps.
DEFAULT_INTERP_S = 0.05

NUM_JOINTS = 20
_MIN_FIRMWARE = (3, 1, 0)
_FIRMWARE_VERSION = re.compile(r"(\d+)\.(\d+)\.(\d+)")
_FIRMWARE_UPGRADE_URL = "https://docs.wuji.tech/docs/en/wuji-hand-upgrader/latest/upgrade"
# Same tolerance as the SDK's MIT_V2 example when it compares read-back values.
_READBACK_REL_TOL = 1e-4
_READBACK_ABS_TOL = 1e-6
# status_word.ext_state of an enabled joint: the SDK's MIT_V2 example waits for
# every joint to report it after enable().
_EXT_STATE_ENABLED = 2
_ENABLE_TIMEOUT_S = 5.0


def _joint_name(index: int) -> str:
    return f"finger{index // 4 + 1}_joint{index % 4 + 1}"


def _joint_index(nid: int) -> int | None:
    """Flat finger-major joint index of a firmware stream nid, None for non-joints."""
    finger, joint = divmod(nid - 1, 5)  # nid is 1-based, stride 5 per finger
    return finger * 4 + joint if joint < 4 and 0 <= finger < 5 else None


def _gain_vector(name: str, value) -> np.ndarray:
    vector = np.asarray(value, dtype=np.float64)
    if vector.shape != (NUM_JOINTS,) or not (np.isfinite(vector) & (vector > 0)).all():
        raise ValueError(
            f"{name} must be {NUM_JOINTS} finite positive values (finger-major), "
            f"got shape {vector.shape}"
        )
    return vector.copy()


def _check_firmware(version) -> None:
    text = str(version)
    match = _FIRMWARE_VERSION.search(text)
    minimum = ".".join(map(str, _MIN_FIRMWARE))
    if match is None:
        found = f"cannot read a firmware version from {text!r}"
    elif tuple(int(part) for part in match.groups()) < _MIN_FIRMWARE:
        found = f"hand firmware {text!r} is older than {minimum}"
    else:
        return
    raise RuntimeError(
        f"{found}. This release drives WUJI Hand 2 in MIT_V2 only, which needs "
        f"firmware {minimum} or newer; upgrade the hand: {_FIRMWARE_UPGRADE_URL}"
    )


def _summarize(items: list[str], limit: int = 8) -> str:
    shown = "; ".join(items[:limit])
    return shown + (f"; ... (+{len(items) - limit} more)" if len(items) > limit else "")


class _Hand2Controller:
    """The object yielded by ``realtime_controller``."""

    def __init__(self, hand: "Hand2Compat"):
        self._hand = hand

    def get_joint_actual_position(self) -> np.ndarray:
        return self._hand.read_joint_actual_position()

    def get_joint_actual_velocity(self) -> np.ndarray:
        return self._hand.read_joint_actual_velocity()

    def set_joint_target_position(self, target) -> None:
        self._hand._write_target(np.asarray(target, dtype=np.float64).reshape(20))


class _ControllerContext:
    def __init__(self, hand: "Hand2Compat"):
        self._hand = hand

    def __enter__(self) -> _Hand2Controller:
        self._hand._ensure_enabled()
        return _Hand2Controller(self._hand)

    def __exit__(self, *exc) -> bool:
        return False  # motors stay energized across contexts


class Hand2Compat:
    """WUJI Hand 2 over wuji_sdk in MIT_V2 — the only supported hand and control mode.

    Construction connects, requires firmware 3.1.0 or newer with all 20 joints
    online, and leaves the joints disabled with kp / kd / torque_limit written and
    read back. Any failure after the connection disables the hand and disconnects
    before it propagates.
    """

    def __init__(
        self,
        serial_number: str | None = None,
        *,
        kp,
        kd,
        torque_limit,
        servo_hz: float = DEFAULT_SERVO_HZ,
        interp_s: float = DEFAULT_INTERP_S,
    ):
        self._kp = _gain_vector("kp", kp)
        self._kd = _gain_vector("kd", kd)
        self._torque_limit = _gain_vector("torque_limit", torque_limit)
        self._pub = None
        self._enabled = False
        self._subs: list = []

        # Servo-thread state (all under _servo_lock).
        self._servo_hz = float(servo_hz)
        self._interp_s = float(interp_s)
        self._servo_lock = threading.Lock()
        self._servo_thread: threading.Thread | None = None
        self._servo_stop = threading.Event()
        self._servo_sent = 0
        self._servo_t0 = 0.0
        self._seg_start: np.ndarray | None = None  # interp segment origin
        self._seg_target: np.ndarray | None = None
        self._seg_t0 = 0.0
        self._cmd: np.ndarray | None = None  # last streamed command

        # Deploy-side joint limits (read from the hand MJCF, gen-2 values).
        lims = get_joint_limits()  # (20, 2) [lower, upper]
        self._lower = lims[:, 0].reshape(5, 4).copy()
        self._upper = lims[:, 1].reshape(5, 4).copy()

        self._latest = np.zeros(NUM_JOINTS, dtype=np.float64)
        # Swapped atomically as (vel_or_none, invalid_indices) so readers never see torn velocity frames.
        self._vel_state: tuple[np.ndarray | None, tuple[int, ...]] = (
            None,
            tuple(range(NUM_JOINTS)),
        )
        self._got_state = False
        # (frames received, ext_state per joint of the latest frame); one tuple so
        # the main thread reads a consistent pair while the SDK thread replaces it.
        self._diagnostics: tuple[int, list[int | None]] = (0, [None] * NUM_JOINTS)

        import wuji_sdk  # lazy: keep --no-hardware / --sim runnable without the SDK

        self._sdk = wuji_sdk
        self._mgr = wuji_sdk.SdkManager.instance()
        opts = wuji_sdk.ConnectOptions(enable_bridge=False)
        sn = serial_number
        if not sn:
            devs = self._mgr.scan()
            if len(devs) == 0:
                raise RuntimeError(
                    "no WUJI hand found on the bus (USB/UDP) — is the hand "
                    "powered on and on this host's network/USB?"
                )
            if len(devs) > 1:
                listing = ", ".join(
                    f"sn={d.sn} ip={d.ip} tp={d.transport_type}" for d in devs
                )
                raise RuntimeError(
                    f"{len(devs)} hands on the bus ({listing}) — pass a "
                    "serial_number to pin one"
                )
            sn = devs[0].sn
            print(f"[hand2] one hand found: sn={sn}  ip={devs[0].ip}  "
                  f"transport={devs[0].transport_type}")
        self._hand = self._mgr.connect(
            sn=sn, device_name="wuji_hand_2", options=opts
        )
        print(f"[hand2] connected: {self._hand.serial_number}")
        try:
            self._configure(sn)
        except BaseException:
            try:
                self.close()
            except Exception as exc:  # noqa: BLE001 — the start-up failure is the one to report
                print(f"[hand2] cleanup after the failed start-up also failed: {exc}")
            raise

    def read_joint_upper_limit(self) -> np.ndarray:
        return self._upper.copy()

    def read_joint_lower_limit(self) -> np.ndarray:
        return self._lower.copy()

    def read_joint_actual_position(self) -> np.ndarray:
        return self._latest.reshape(5, 4).copy()

    def read_joint_actual_velocity(self) -> np.ndarray:
        vel, invalid = self._vel_state
        if vel is None:
            details = [_joint_name(i) for i in invalid]
            raise RuntimeError(
                "[hand2] incomplete joint velocity feedback from latest joint_states "
                f"frame: {_summarize(details)}"
            )
        return vel.reshape(5, 4).copy()

    def write_joint_enabled(self, enabled) -> None:
        # callers pass an array/bool; any truthy -> energize, falsy -> limp.
        if np.any(np.asarray(enabled)):
            self._ensure_enabled()
        else:
            self._stop_servo()
            try:
                self._hand.disable()
            finally:
                self._enabled = False
                self._pub = None
            print("[hand2] motors DISABLED")

    def realtime_controller(self, *_, **__) -> _ControllerContext:
        return _ControllerContext(self)

    def close(self) -> None:
        self._stop_servo()
        try:
            self._hand.disable()
        except Exception:
            pass
        try:
            for sub in self._subs:
                sub.close()
        finally:
            self._mgr.disconnect_all()

    # ---- internals -----------------------------------------------------

    def _configure(self, sn: str) -> None:
        """Firmware and online checks, MIT_V2 parameters, then the state streams."""
        _check_firmware(self._hand.firmware_version().get())
        n_online = self._hand.online_joints_count().get()
        if n_online != NUM_JOINTS:
            raise RuntimeError(
                f"hand {sn}: {n_online}/{NUM_JOINTS} joints online — MIT_V2 needs all {NUM_JOINTS}"
            )
        print(f"[hand2] joints online: {n_online}")

        # The control mode can only change while the joints are disabled.
        self._hand.disable()
        self._hand.control_mode().set(self._sdk.ControlMode.MitV2)
        MitParam = self._sdk.MitParam
        self._hand.mit_params().set(
            [MitParam(float(p), float(d)) for p, d in zip(self._kp, self._kd)]
        )
        self._hand.effort_limit().set([float(t) for t in self._torque_limit])
        self._verify_params()

        self._subs.append(
            self._hand.joint_states().subscribe_with_callback(self._on_state)
        )
        self._subs.append(
            self._hand.joint_diagnostics().subscribe_with_callback(self._on_diagnostics)
        )
        # Refuse to move blind: interpolations start from the true pose.
        t0 = time.monotonic()
        while not self._got_state:
            if time.monotonic() - t0 > 2.0:
                raise RuntimeError(
                    "no joint_states frame within 2s of connecting"
                )
            time.sleep(0.02)

    def _verify_params(self) -> None:
        """Compare what the device holds against kp / kd / torque_limit.

        MIT_V2 gains reset to 0 when the hand reboots, so this runs again before
        every enable rather than trusting the values written at construction.
        """
        gains = self._hand.mit_params().get()
        limits = self._hand.effort_limit().get()
        if len(gains) != NUM_JOINTS or len(limits) != NUM_JOINTS:
            raise RuntimeError(
                f"[hand2] MIT_V2 read-back has {len(gains)} gains and {len(limits)} "
                f"torque limits, expected {NUM_JOINTS} of each; motors NOT enabled"
            )
        mismatches = []
        for i in range(NUM_JOINTS):
            gain = gains[i]
            for what, want, got in (
                ("kp", self._kp[i], None if gain is None else gain.kp),
                ("kd", self._kd[i], None if gain is None else gain.kd),
                ("torque_limit", self._torque_limit[i], limits[i]),
            ):
                if got is None or not math.isclose(
                    got, want, rel_tol=_READBACK_REL_TOL, abs_tol=_READBACK_ABS_TOL
                ):
                    shown = "None" if got is None else f"{got:g}"
                    mismatches.append(
                        f"{_joint_name(i)} {what} target={want:g} readback={shown}"
                    )
        if mismatches:
            raise RuntimeError(
                "[hand2] MIT_V2 read-back mismatch, motors NOT enabled: "
                + _summarize(mismatches)
            )

    def _wait_joints_enabled(self) -> None:
        frames_before = self._diagnostics[0]
        deadline = time.monotonic() + _ENABLE_TIMEOUT_S
        while True:
            frames, states = self._diagnostics
            # Frames from before enable() returned may still show the joints as
            # they were then, e.g. enabled by the previous cycle, so they do not count.
            if frames > frames_before and all(s == _EXT_STATE_ENABLED for s in states):
                return
            if time.monotonic() >= deadline:
                break
            time.sleep(0.01)
        if frames == frames_before:
            raise RuntimeError(
                f"[hand2] no joint_diagnostics frame within {_ENABLE_TIMEOUT_S:g}s of enable()"
            )
        pending = [
            f"{_joint_name(i)} ({'absent from the frame' if s is None else f'ext_state={s}'})"
            for i, s in enumerate(states)
            if s != _EXT_STATE_ENABLED
        ]
        raise RuntimeError(
            f"[hand2] joints not enabled within {_ENABLE_TIMEOUT_S:g}s "
            f"(ext_state must be {_EXT_STATE_ENABLED}): " + _summarize(pending)
        )

    def _ensure_enabled(self) -> None:
        if self._enabled:
            return
        self._verify_params()
        try:
            self._hand.enable()
            self._wait_joints_enabled()
            self._pub = self._hand.joint_command().publish()
        except BaseException:
            self._pub = None
            try:
                self._hand.disable()
                print("[hand2] motors DISABLED after the failed enable")
            except Exception as exc:  # noqa: BLE001 — the enable failure is the one to report
                print(f"[hand2] disable after the failed enable also failed: {exc}")
            raise
        self._enabled = True
        # Seed the servo stream from the TRUE pose so the first interp
        # segment starts where the hand actually is (no snap), then start
        # the high-rate streamer.
        with self._servo_lock:
            self._cmd = self._latest.copy()
            self._seg_start = self._cmd.copy()
            self._seg_target = self._cmd.copy()
            self._seg_t0 = time.monotonic()
        self._servo_stop.clear()
        self._servo_thread = threading.Thread(
            target=self._servo_loop, daemon=True, name="hand2-servo"
        )
        self._servo_thread.start()
        print(
            "[hand2] motors ENABLED (MIT_V2, gains and torque limits read back)  "
            f"servo={self._servo_hz:.0f}Hz "
            f"(linear interp over {self._interp_s * 1000:.0f}ms)"
        )

    def _stop_servo(self) -> None:
        self._servo_stop.set()
        t = self._servo_thread
        if t is not None and t.is_alive():
            t.join(timeout=1.0)
        self._servo_thread = None
        if self._servo_sent and self._servo_t0:
            el = time.monotonic() - self._servo_t0
            if el > 0.5:
                print(f"[hand2] servo achieved {self._servo_sent / el:.0f} Hz "
                      f"avg over {el:.1f}s (target {self._servo_hz:.0f} Hz)")

    def _write_target(self, q20: np.ndarray) -> None:
        """Start a new interpolation segment: current streamed cmd → q20.

        The control-rate caller never touches the wire — the servo thread streams
        the linear ramp at servo_hz and holds q20 once the segment ends.
        """
        if self._pub is None:
            raise RuntimeError("set_joint_target_position before enable")
        with self._servo_lock:
            self._seg_start = (
                self._cmd.copy() if self._cmd is not None else q20.copy()
            )
            self._seg_target = q20.copy()
            self._seg_t0 = time.monotonic()

    def _servo_loop(self) -> None:
        JC = self._sdk.JointCommand
        dt = 1.0 / self._servo_hz
        self._servo_sent = 0
        self._servo_t0 = time.monotonic()
        next_t = time.monotonic()
        while not self._servo_stop.is_set():
            now = time.monotonic()
            with self._servo_lock:
                s = min(max((now - self._seg_t0) / self._interp_s, 0.0), 1.0)
                cmd = self._seg_start + s * (self._seg_target - self._seg_start)
                self._cmd = cmd
                pub = self._pub
            if pub is None:
                break
            try:
                pub.send([JC(float(x), 0.0, 0.0) for x in cmd])
                self._servo_sent += 1
            except Exception as e:  # noqa: BLE001 — surface, don't spin
                print(f"[hand2] servo stream error: {e} — servo stopped")
                break
            next_t += dt
            sleep = next_t - time.monotonic()
            if sleep > 0:
                time.sleep(sleep)
            else:
                next_t = time.monotonic()  # fell behind: resync, don't burst

    def _on_state(self, frame) -> None:
        q = self._latest
        dq = np.full(NUM_JOINTS, np.nan, dtype=np.float64)
        for e in frame.joints:
            index = _joint_index(e.nid)
            if index is not None:
                q[index] = e.position
                dq[index] = e.velocity
        invalid = tuple(i for i in range(NUM_JOINTS) if not math.isfinite(float(dq[i])))
        self._vel_state = (None, invalid) if invalid else (dq, ())
        self._got_state = True

    def _on_diagnostics(self, frame) -> None:
        states: list[int | None] = [None] * NUM_JOINTS
        for e in frame.joints:
            index = _joint_index(e.nid)
            if index is not None:
                states[index] = e.status_word.ext_state
        self._diagnostics = (self._diagnostics[0] + 1, states)
