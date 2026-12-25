#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
"""Enable the hand and hold it at the default (cage home) pose — to eyeball the pose."""
from __future__ import annotations

import argparse
import math
import signal
import threading
import time
from pathlib import Path

from wuji_reorient_deploy import config_loader
from wuji_reorient_deploy.constants import check_gen_side, load_constants
from wuji_reorient_deploy.drivers import make_driver
from wuji_reorient_deploy.onnx_policy import ONNXPolicy

_POLICY_DIR = Path(__file__).resolve().parents[1] / "policies"


def _install_signal_handlers() -> None:
  if threading.current_thread() is not threading.main_thread():
    return

  def _raise_interrupt(signum, _frame):
    if signum != signal.SIGINT:
      signal.signal(signum, signal.SIG_IGN)
    raise KeyboardInterrupt

  if hasattr(signal, "SIGTSTP"):
    signal.signal(signal.SIGTSTP, signal.SIG_IGN)
  for name in ("SIGINT", "SIGTERM", "SIGHUP"):
    sig = getattr(signal, name, None)
    if sig is not None:
      signal.signal(sig, _raise_interrupt)


def main() -> None:
  _install_signal_handlers()
  p = argparse.ArgumentParser()
  p.add_argument("--gen", type=int, choices=(1, 2), default=2,
                help="hand generation (default: 2)")
  p.add_argument("--hand", choices=["right", "left"], required=True)
  p.add_argument("--ckpt", type=str, default=None,
                 help="WUJI Hand 2 only: ONNX path whose config.json supplies the gains "
                      "(default policies/policy_hand{gen}_<hand>.onnx)")
  p.add_argument("--sn", default=None, help="hand serial (default: control.yaml, else auto)")
  p.add_argument("--mock", action="store_true")
  p.add_argument("--effort-limit", type=float, default=None,
                 help="WUJI Hand 1 only, amperes (default: the Hand 1 driver's 0.5)")
  p.add_argument("--hz", type=float, default=100.0, help="hold-stream rate")
  args = p.parse_args()
  try:
    check_gen_side(args.gen, args.hand)
  except ValueError as e:
    p.error(str(e))
  if args.gen == 2 and args.effort_limit is not None:
    p.error("--effort-limit applies to WUJI Hand 1 only (amperes); WUJI Hand 2 torque "
            "limits come from the policy's config.json (torque_limit_nm)")
  if args.gen == 1 and args.ckpt is not None:
    p.error("--ckpt only supplies the gains of a WUJI Hand 2 policy; WUJI Hand 1 reads "
            "no policy here")
  if not math.isfinite(args.hz) or args.hz <= 0:
    p.error("--hz must be a finite positive number")

  sn = args.sn or config_loader.serial_number(args.hand) or None

  const = load_constants(args.gen, args.hand)
  if args.gen == 2:
    ckpt = args.ckpt or str(_POLICY_DIR / f"policy_hand{args.gen}_{args.hand}.onnx")
    gains = ONNXPolicy(ckpt, const, hand_side=args.hand).hand2_gains()
    driver_kwargs = {"kp": gains.kp, "kd": gains.kd, "torque_limit_nm": gains.torque_limit}
    drive_note = f"MIT_V2 {gains.summary()}"
  else:
    driver_kwargs = {}
    if args.effort_limit is not None:
      driver_kwargs["effort_limit_a"] = args.effort_limit
    drive_note = f"effort={0.5 if args.effort_limit is None else args.effort_limit}A"
  driver = make_driver(args.gen, args.hand, sn, mock=args.mock, constants=const, **driver_kwargs)
  try:
    print(f"[home_check] gen={args.gen} hand={args.hand} {drive_note} — "
          "homing to default pose…")
    driver.home()
    print("[home_check] holding at default pose. Ctrl+C to disable & exit.")
    dt = 1.0 / args.hz
    while True:
      driver.write_target(const.default_joint_pos)
      time.sleep(dt)
  except KeyboardInterrupt:
    print("\n[home_check] disabling…")
  finally:
    driver.close()


if __name__ == "__main__":
  main()
