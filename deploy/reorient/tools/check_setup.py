#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
"""WUJI Hand deploy preflight — check deps, SDKs, and policy before a run."""
from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path

from wuji_reorient_deploy.mvs_sdk import find_mvs_python_path, mvs_python_path

GREEN, RED, YELLOW, DIM, RESET = "\033[32m", "\033[31m", "\033[33m", "\033[2m", "\033[0m"


class Check:
  def __init__(self, name: str, ok: bool, detail: str, required: bool, hint: str = ""):
    self.name, self.ok, self.detail, self.required, self.hint = (
      name, ok, detail, required, hint)


def _dep(module: str, required: bool, hint: str = "") -> Check:
  try:
    m = importlib.import_module(module)
    return Check(module, True, getattr(m, "__version__", "ok"), required)
  except Exception as e:  # noqa: BLE001 — report any import failure
    return Check(module, False, f"{type(e).__name__}", required, hint)


def _check_mvs() -> Check:
  path = find_mvs_python_path()
  if path is None:
    return Check(
      "MvImport (MVS)", False, f"not found at {mvs_python_path()}/MvImport", False,
      "install Hikvision MVS SDK (hikrobotics.com) or set MVS_PYTHON_PATH")
  return Check("MvImport (MVS)", True, path, False)


def _check_policy(ckpt: str, gen: int, hand: str) -> Check:
  onnx = Path(ckpt)
  if not onnx.exists():
    return Check(
      f"policy ({hand})", False, f"missing {onnx}", True,
      "pass an existing --ckpt path; export one with: pixi run python -m "
      "wuji_mjlab.tasks.reorient.scripts.export_onnx <model.pt> --filename "
      f"policy_hand{gen}_{hand}.onnx  (its config sidecar must sit beside it)")
  try:
    from wuji_reorient_deploy.constants import load_constants
    from wuji_reorient_deploy.onnx_policy import ONNXPolicy
    const = load_constants(gen, hand)
    p = ONNXPolicy(str(onnx), const, hand_side=hand)
    const = p.constants
    cfg = p.config
    inputs = "; ".join(f"{value.name} {value.shape} {value.type}"
                       for value in p.session.get_inputs())
    outputs = "; ".join(f"{value.name} {value.shape} {value.type}"
                        for value in p.session.get_outputs())
    recurrent = "none"
    if p.recurrent is not None:
      spec = p.recurrent
      recurrent = (
        f"{spec['rnn_type']} layers={spec['num_layers']} hidden_size={spec['hidden_size']} "
        f"{spec['input_name']}->{spec['output_name']}"
      )
    gains = ""
    if gen == 2:
      try:
        gains = f"; gains: {p.hand2_gains().summary()}"
      except ValueError as e:
        return Check(
          f"policy ({hand})", False, f"{type(e).__name__}: {e}", True,
          "the policy config lacks valid WUJI Hand 2 gains — use a policy from this "
          "release's asset bundle, or train and export your own with this release's code")
    return Check(
      f"policy ({hand})", True,
      f"IO {const.obs_dim}->{const.action_dim}, history_len={const.history_length}, "
      f"control_mode={cfg.get('control_mode', 'absolute')}, recurrent={recurrent}; "
      f"inputs: {inputs}; outputs: {outputs}{gains}", True)
  except Exception as e:  # noqa: BLE001
    hint = ("obs/action contract mismatch — use a policy from this release's asset "
            "bundle, or train and export your own with this release's code")
    if str(e).startswith("Policy hand-side mismatch"):
      hint = ("policy was trained for the other hand — pass the --hand that matches "
              "the policy")
    return Check(f"policy ({hand})", False, f"{type(e).__name__}: {e}", True, hint)


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__,
                               formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--gen", type=int, choices=(1, 2), default=2,
                 help="hand generation (default: 2)")
  ap.add_argument("--hand", choices=["right", "left"], default="right")
  ap.add_argument("--ckpt", required=True,
                  help="path to the ONNX policy to validate (no default location; "
                       "its config sidecar must sit beside it)")
  ap.add_argument("--need-camera", action="store_true",
                  help="treat a missing MVS camera SDK as a failure")
  args = ap.parse_args()
  try:
    from wuji_reorient_deploy.constants import check_gen_side
    check_gen_side(args.gen, args.hand)
  except ImportError:
    # numpy is itself a preflight item; the dependency checks below report it.
    pass
  except ValueError as e:
    ap.error(str(e))

  driver_sdk = "wujihandpy" if args.gen == 1 else "wuji_sdk"
  checks: list[Check] = [
    _dep("numpy", True),
    _dep("onnxruntime", True),
    _dep("cv2", True, "pixi install -e reorient-deploy (opencv-contrib-python)"),
    _dep("pupil_apriltags", True, "pixi install -e reorient-deploy"),
    _dep("zmq", True, "pixi install -e reorient-deploy (pyzmq)"),
    _dep("yaml", True, "pixi install -e reorient-deploy (pyyaml)"),
    _dep("scipy", True),
    _dep("wuji_hand2_2_description", args.gen == 2, "pixi install -e reorient-deploy"),
    _check_policy(args.ckpt, args.gen, args.hand),
    _dep(driver_sdk, False,
         "driver SDK for this --gen; `pixi install -e reorient-deploy` on a "
         "glibc>=2.28 host installs it (not needed for offline checks)"),
    _check_mvs() if not args.need_camera else _need(_check_mvs()),
  ]
  print(f"\nWUJI Hand deploy preflight  (gen={args.gen}, hand={args.hand}, "
        "mode=offline)\n")
  width = max(len(c.name) for c in checks)
  failed_required = 0
  for c in checks:
    if c.ok:
      mark = f"{GREEN}PASS{RESET}"
    elif c.required:
      mark = f"{RED}FAIL{RESET}"
      failed_required += 1
    else:
      mark = f"{YELLOW}n/a {RESET}"
    line = f"  [{mark}] {c.name:<{width}}  {c.detail}"
    print(line)
    if not c.ok and c.hint:
      print(f"         {DIM}↳ {c.hint}{RESET}")

  print()
  if failed_required:
    print(f"{RED}✗ {failed_required} required check(s) failed — not ready to "
          f"run.{RESET}\n")
    sys.exit(1)
  print(f"{GREEN}✓ ready to run{RESET}\n")


def _need(c: Check) -> Check:
  c.required = True
  return c


if __name__ == "__main__":
  main()
