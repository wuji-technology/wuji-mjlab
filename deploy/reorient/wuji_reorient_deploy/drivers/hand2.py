# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
"""WUJI Hand 2 real-hardware driver (wuji_sdk, MIT_V2).

wuji_sdk joint layout: nid is 1-based with stride 5 per finger (1-4, 6-9, ...).
Joint index in our flat 20-vector = finger*4 + joint_within_finger, i.e.
finger1(thumb)..finger5(pinky) × joint1..4 — matching mjcf ``*_finger{1-5}_joint{1-4}``.
"""
from __future__ import annotations

import math
import re
import time

import numpy as np

from ..constants import Constants
from .base import HandDriverBase

_MIN_FIRMWARE = (3, 1, 0)
_UPGRADE_URL = "https://docs.wuji.tech/docs/en/wuji-hand-upgrader/latest/upgrade"
# StatusWord.ext_state of an enabled joint, as checked by the wuji_sdk MIT_V2
# example (examples/python/wuji_hand_2/2_publish.py) after enable().
_EXT_STATE_ENABLED = 2
_ENABLE_TIMEOUT_S = 5.0
# Tolerance of the wuji_sdk MIT_V2 example's parameter readback check.
_READBACK_TOLERANCE = {"rel_tol": 1e-4, "abs_tol": 1e-6}


def _per_joint(name: str, values, num_joints: int) -> list[float]:
  array = np.asarray(values, dtype=np.float64)
  if array.shape != (num_joints,):
    raise ValueError(f"{name} must have shape ({num_joints},), got {array.shape}")
  return [float(x) for x in array]


class WujiHand2Driver(HandDriverBase):
  """Real WUJI Hand 2 via wuji_sdk in MIT_V2, holding joint targets with physical-unit gains."""

  def __init__(
    self,
    constants: Constants,
    hand_side: str = "right",
    serial_number: str | None = None,
    *,
    kp: np.ndarray,
    kd: np.ndarray,
    torque_limit_nm: np.ndarray,
  ):
    """Connect to a WUJI Hand 2, configure and verify MIT_V2, enable it, start the feeds.

    ``kp`` (N*m/rad), ``kd`` (N*m*s/rad) and ``torque_limit_nm`` (N*m) hold one
    value per joint in the flat joint order.
    """
    super().__init__(constants, hand_side)
    n = constants.num_joints
    self._mit_params = list(zip(_per_joint("kp", kp, n), _per_joint("kd", kd, n), strict=True))
    self._torque_limits = _per_joint("torque_limit_nm", torque_limit_nm, n)
    import wuji_sdk

    self._sdk = wuji_sdk
    self._JointCommand = wuji_sdk.JointCommand
    self._mgr = wuji_sdk.SdkManager.instance()
    opts = wuji_sdk.ConnectOptions(enable_bridge=False)
    try:
      if serial_number:
        self._hand = self._mgr.connect(
          sn=serial_number, device_name="wuji_hand_2", options=opts
        )
      else:
        self._hand = self._mgr.auto_connect(device_name="wuji_hand_2")
    except Exception as e:
      self._diagnose(serial_number, e)
      raise
    print(f"[hand_driver] connected: {self._hand.serial_number}")

    self._pub = None
    self._sub = None
    self._diag_sub = None
    self._errors: dict[int, int] = {}
    self._temps: dict[int, float] = {}
    self._dismissed: set[tuple[int, int]] = set()
    self._ext_state = np.full(n, -1, dtype=np.int64)
    self._latest = constants.default_joint_pos.copy()
    self._joint_t: np.ndarray = np.full(n, -np.inf, dtype=np.float64)
    self._got_state = False
    self._last_state_t = time.monotonic()

    # Any failure after the connection is up must disable the hand and release
    # the connection before propagating: the caller never owns the driver when
    # __init__ raises, so its own close() would never run.
    try:
      self._check_firmware()
      self._require_all_joints_online()
      self._configure_mit_v2()
      self._sub = self._hand.joint_states().subscribe_with_callback(self._on_state)
      self._diag_sub = self._hand.joint_diagnostics().subscribe_with_callback(self._on_diag)
      self._hand.enable()
      self._wait_enabled()
      self._wait_for_feedback()
      # A joint can drop out while feedback is awaited; never publish to one.
      self._wait_enabled()
      print(f"[hand_driver] MIT_V2 active: {n} joints enabled")
      self._pub = self._hand.joint_command().publish()
    except BaseException:
      self.close()
      raise

  def _check_firmware(self) -> None:
    version = str(self._hand.firmware_version().get())
    found = re.search(r"(\d+)\.(\d+)\.(\d+)", version)
    if found is None or tuple(int(part) for part in found.groups()) < _MIN_FIRMWARE:
      raise RuntimeError(
        f"WUJI Hand {self._hand.serial_number}: firmware {version!r} cannot be driven. "
        f"MIT_V2 needs firmware {'.'.join(map(str, _MIN_FIRMWARE))} or newer, and this "
        f"release drives WUJI Hand 2 only in MIT_V2. Upgrade the hand: {_UPGRADE_URL}"
      )
    print(f"[hand_driver] firmware {version}")

  def _require_all_joints_online(self) -> None:
    n = self.constants.num_joints
    n_online = self._hand.online_joints_count().get()
    if n_online != n:
      raise RuntimeError(
        f"Hand {self._hand.serial_number}: {n_online}/{n} joints online — "
        "refusing to move with an incomplete hand (missing joints would silently "
        "read back the default pose)")

  def _configure_mit_v2(self) -> None:
    hand = self._hand
    # The control mode only changes while the joints are disabled, and the SDK
    # keeps gains and torque limits per mode, so select MIT_V2 before writing them.
    hand.disable()
    hand.control_mode().set(self._sdk.ControlMode.MitV2)
    hand.mit_params().set(self._mit_params)
    hand.effort_limit().set(self._torque_limits)
    self._verify_mit_v2_parameters()

  def _verify_mit_v2_parameters(self) -> None:
    n = self.constants.num_joints
    gains = self._hand.mit_params().get()
    limits = self._hand.effort_limit().get()
    if len(gains) != n or len(limits) != n:
      raise RuntimeError(
        f"MIT_V2 readback returned {len(gains)} gain entries and {len(limits)} "
        f"torque limits, expected {n} of each")
    problems = []
    limit_below_policy = False
    for i, name in enumerate(self.joint_names_in_encoder_order()):
      if gains[i] is None or limits[i] is None:
        problems.append(f"{name} read back as None (joint offline?)")
        continue
      for label, expected, actual in (
        ("kp", self._mit_params[i][0], gains[i].kp),
        ("kd", self._mit_params[i][1], gains[i].kd),
        ("torque_limit_nm", self._torque_limits[i], limits[i]),
      ):
        if math.isclose(actual, expected, **_READBACK_TOLERANCE):
          continue
        problems.append(f"{name} {label} expected {expected:.6g}, read back {actual:.6g}")
        if label == "torque_limit_nm" and actual < expected:
          limit_below_policy = True
    if problems:
      message = (
        "MIT_V2 parameter readback mismatch, the hand was not enabled: "
        + "; ".join(problems))
      if limit_below_policy:
        message += (
          ". This policy's torque limits exceed the hand firmware's; use a policy from "
          "this release's asset bundle, or train and export your own with this "
          "release's code.")
      raise RuntimeError(message)

  def _wait_enabled(self) -> None:
    deadline = time.monotonic() + _ENABLE_TIMEOUT_S
    while True:
      pending = [
        f"{name} (ext_state={state})" if state >= 0 else f"{name} (no diagnostics yet)"
        for name, state in zip(
          self.joint_names_in_encoder_order(), self._ext_state.tolist(), strict=True
        )
        if state != _EXT_STATE_ENABLED
      ]
      if not pending:
        return
      if time.monotonic() > deadline:
        raise RuntimeError(
          f"joints not enabled (ext_state != {_EXT_STATE_ENABLED}) within "
          f"{_ENABLE_TIMEOUT_S:g}s: " + ", ".join(pending))
      time.sleep(0.02)

  def _wait_for_feedback(self) -> None:
    t0 = time.monotonic()
    while True:
      missing = self.missing_feedback()
      if not missing:
        return
      if time.monotonic() - t0 > 2.0:
        raise RuntimeError(
          "missing fresh joint_states feedback within 2s for: "
          + ", ".join(missing))
      time.sleep(0.02)

  def _diagnose(self, serial_number, err) -> None:
    print(f"\n[hand_driver] CONNECT FAILED for sn={serial_number or 'auto'}: {err}")
    try:
      devs = self._mgr.scan()
    except Exception as e:
      print(f"[hand_driver] scan also failed: {e}")
      return
    print(f"[hand_driver] scan found {len(devs)} device(s):")
    ips = {}
    for d in devs:
      key = f"{d.ip}"
      ips.setdefault(key, []).append(d.sn)
      print(f"    sn={d.sn}  ip={d.ip}  transport={d.transport_type}")
    dup = {ip: sns for ip, sns in ips.items() if len(sns) > 1}
    if dup:
      print("[hand_driver] ⚠ IP CONFLICT — multiple devices share an IP; the SDK "
            "cannot reach a specific one reliably:")
      for ip, sns in dup.items():
        print(f"    {ip} -> {sns}")
      print("[hand_driver] fix: give each hand a unique static IP, or power on "
            "only the target hand and run without --sn (auto-connect).")

  @staticmethod
  def _joint_index(nid: int) -> int | None:
    finger, jw = divmod(nid - 1, 5)
    return finger * 4 + jw if jw < 4 and 0 <= finger < 5 else None

  def _on_state(self, frame) -> None:
    now = time.monotonic()
    self._last_state_t = now
    self._got_state = True
    q = self._latest
    for e in frame.joints:  # nid 1-based, stride 5 per finger
      index = self._joint_index(e.nid)
      if index is not None:
        q[index] = e.position
        self._joint_t[index] = now

  def missing_feedback(self, max_age_s: float = 0.5) -> tuple[str, ...]:
    """Joint names with no fresh per-joint feedback."""
    now = time.monotonic()
    names = self.joint_names_in_encoder_order()
    return tuple(
      name
      for name, updated_at in zip(names, self._joint_t, strict=True)
      if now - updated_at > max_age_s
    )

  def _on_diag(self, frame) -> None:
    for e in frame.joints:
      nid = int(e.nid)
      self._temps[nid] = float(e.mcu_temp_c_fb)
      code = int(e.error_code_current)
      if code != 0:
        self._errors[nid] = code
      index = self._joint_index(nid)
      if index is not None:
        self._ext_state[index] = int(e.status_word.ext_state)

  @staticmethod
  def _joint_name(nid: int) -> str:
    finger, jw = divmod(nid - 1, 5)
    return (f"finger{finger + 1} joint{jw + 1}" if jw < 4
            else f"finger{finger + 1} node{jw + 1}")

  def temp_summary(self) -> str | None:
    temps = self._temps.copy()
    if not temps:
      return None
    hot_nid, hi = max(temps.items(), key=lambda item: item[1])
    lo = min(temps.values())
    mean = sum(temps.values()) / len(temps)
    return (
      f"{lo:.1f}-{hi:.1f}°C "
      f"(mean {mean:.1f}, hot: {self._joint_name(hot_nid)} {hi:.1f})"
    )

  def fault(self) -> str | None:
    for nid, code in list(self._errors.items()):
      if (nid, code) in self._dismissed:
        continue
      detail, severity = f"0x{code:04X}", ""
      try:
        d = self._hand.describe_error(code)
        if isinstance(d, dict):
          severity = str(d.get("severity", ""))
          detail = (f"0x{code:04X} {d.get('name')} [{severity}] "
                    f"{d.get('desc')} — {d.get('resolution')}")
      except Exception:
        pass
      sev_lower = severity.lower()
      if sev_lower == "info" or "warn" in sev_lower:
        print(f"[hand_driver] ⚠ joint nid={nid} ({self._joint_name(nid)}) "
              f"{sev_lower} {detail}")
        self._dismissed.add((nid, code))
        continue
      return f"joint nid={nid} ({self._joint_name(nid)}) error {detail}"
    missing = self.missing_feedback()
    if missing:
      return f"joint feedback missing or stale: {', '.join(missing)}"
    stale = time.monotonic() - self._last_state_t
    if stale > 0.5:
      return f"joint_states feed stale for {stale:.1f}s (bus/comm lost?)"
    return None

  def write_target(self, qpos: np.ndarray) -> None:
    qpos = np.asarray(qpos, dtype=np.float64)
    n = self.constants.num_joints
    if qpos.shape != (n,):
      raise ValueError(f"expected ({n},), got {qpos.shape}")
    # Never stream NaN/Inf to real MIT-impedance motors:
    # np.clip upstream passes NaN through and the EMA would latch it permanently.
    # Explicit raise (not assert) so guards survive `python -O`.
    if not np.isfinite(qpos).all():
      raise ValueError("WujiHand2Driver refuses NaN/Inf")
    JC = self._JointCommand
    self._pub.send([JC(float(x), 0.0, 0.0) for x in qpos])

  def read_encoders(self) -> np.ndarray:
    return self._latest.copy()

  def close(self) -> None:
    try:
      self._hand.disable()
    except Exception as e:
      print(f"[hand_driver] disable() failed: {e}")
    try:
      if self._diag_sub is not None:
        self._diag_sub.close()
    except Exception:
      pass
    try:
      if self._sub is not None:
        self._sub.close()
    finally:
      self._mgr.disconnect_all()
