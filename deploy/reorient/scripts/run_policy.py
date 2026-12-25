#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
"""WUJI Hand cube-reorient policy runner (process 2 of 3), gen1 + gen2."""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import itertools
import math
import os
import re
import signal
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import BinaryIO

import numpy as np
import zmq
from wuji_reorient_deploy import config_loader
from wuji_reorient_deploy.constants import (
  cage_up_axis_sign,
  check_gen_side,
  joint_names,
  load_constants,
)
from wuji_reorient_deploy.drivers import make_driver
from wuji_reorient_deploy.math_utils import (
  matrix_from_quat,
  quat_apply,
  quat_inv,
  quat_mul,
)
from wuji_reorient_deploy.obs_builder import ActionPostprocessor, ObsAssembler
from wuji_reorient_deploy.onnx_policy import Hand2Gains, ONNXPolicy
from wuji_reorient_deploy.zmq_bridge import (
  CubePublisher,
  CubeReceiver,
  GoalPublisher,
  JointPublisher,
)

_POLICY_DIR = Path(__file__).resolve().parents[1] / "policies"

_LOG_DIR_ENV = "WUJI_REORIENT_LOG_DIR"
_LOG_DIR_DEFAULT = "/tmp/wuji-reorient-deploy"
_LOG_NAME_MAX = 200
# Room kept free for the "-N" that _claim_log appends to a taken name (up to seven digits).
_LOG_SEQ_RESERVE = 8
_LOG_SN_MAX = 32
_FILENAME_UNSAFE = re.compile(r"[^A-Za-z0-9._-]+")


def _pick(cli, cfg_dict, key, fallback):
  return cli if cli is not None else float(cfg_dict.get(key, fallback))


def _require_positive_finite(name: str, value) -> None:
  bad = [float(x) for x in np.ravel(value) if not (math.isfinite(x) and x > 0)]
  if bad:
    raise SystemExit(
      f"[run_policy] {name} must be finite and > 0, got {bad if np.ndim(value) else bad[0]}"
    )


def gain_report(names: tuple[str, ...], gains: Hand2Gains, verbose: bool) -> list[str]:
  lines = [f"[run_policy] gains (MIT_V2): {gains.summary()}"]
  if verbose:
    lines += [
      f"[run_policy]   {name} kp={p:.4f} kd={d:.4f} torque_limit={t:.4f}"
      for name, p, d, t in zip(names, gains.kp, gains.kd, gains.torque_limit, strict=True)
    ]
  return lines


def _rand_quat() -> np.ndarray:
  q = np.random.randn(4)
  return q / np.linalg.norm(q)


def _geodesic(a: np.ndarray, b: np.ndarray) -> float:
  """Angle (rad) between two unit quaternions (w,x,y,z)."""
  d = quat_mul(a, quat_inv(b))
  return 2.0 * float(np.arccos(min(1.0, abs(d[0]))))


def _aligned_quats() -> list[np.ndarray]:
  """The 24 proper rotations of a cube (face-up, axis-aligned) as (w,x,y,z)."""
  import itertools

  from scipy.spatial.transform import Rotation

  out = []
  for perm in itertools.permutations(range(3)):
    for signs in itertools.product((1.0, -1.0), repeat=3):
      m = np.zeros((3, 3))
      for i, p in enumerate(perm):
        m[i, p] = signs[i]
      if np.linalg.det(m) > 0:
        x, y, z, w = Rotation.from_matrix(m).as_quat()
        out.append(np.array([w, x, y, z], dtype=np.float64))
  return out


class AutoGoal:
  """Goal generator, switch on accumulated within-threshold time or timeout."""

  def __init__(self, success_threshold: float, hold_s: float, timeout_s: float,
               ctrl_dt: float, mode: str = "so3", initial_goal: np.ndarray | None = None,
               rest_s: float = 0.0):
    self.thr = success_threshold
    self.hold_steps = max(1, int(hold_s / ctrl_dt))
    self.timeout_steps = max(1, int(timeout_s / ctrl_dt))
    self.rest_steps = max(0, int(rest_s / ctrl_dt))
    self.mode = mode
    self._aligned = _aligned_quats() if mode == "aligned" else None
    if initial_goal is not None:
      self.goal = np.asarray(initial_goal, dtype=np.float64)
      self.goal /= np.linalg.norm(self.goal)
    else:
      self.goal = self._sample(np.array([1.0, 0.0, 0.0, 0.0]))
    self._hold = 0
    self._age = 0
    self._rest = 0
    self.reached = 0
    self.timedout = 0

  def _sample(self, prev: np.ndarray) -> np.ndarray:
    if self.mode == "aligned":
      for _ in range(200):
        q = self._aligned[np.random.randint(len(self._aligned))]
        if _geodesic(q, prev) > np.pi / 2:
          return q
      return self._aligned[np.random.randint(len(self._aligned))]
    for _ in range(100):
      q = _rand_quat()
      if _geodesic(q, prev) > np.pi / 2:
        return q
    return _rand_quat()

  def err_deg(self, cube_quat_tag: np.ndarray) -> float:
    return float(np.degrees(_geodesic(cube_quat_tag, self.goal)))

  def update(self, cube_quat_tag: np.ndarray) -> np.ndarray:
    if self._rest > 0:
      self._rest -= 1
      if self._rest == 0:
        self.goal = self._sample(self.goal)
        self._hold = 0
        self._age = 0
      return self.goal
    self._age += 1
    if _geodesic(cube_quat_tag, self.goal) < self.thr:
      self._hold += 1  # accumulated within-threshold time; no reset on exits
    if self._hold >= self.hold_steps:
      self.reached += 1
      if self.rest_steps > 0:
        self._rest = self.rest_steps
      else:
        self.goal = self._sample(self.goal)
        self._hold = 0
        self._age = 0
    elif self._age >= self.timeout_steps:
      self.timedout += 1
      self.goal = self._sample(self.goal)
      self._hold = 0
      self._age = 0
    return self.goal


class CageDropDetector:
  """Track the training cage counter from measured joints and tag-frame cube pose."""

  def __init__(self, gen: int, hand_side: str, const):
    import mujoco
    from wuji_reorient_deploy.repo_assets import load_hand_spec

    self._mujoco = mujoco
    self._model = load_hand_spec(gen, hand_side).compile()
    self._data = mujoco.MjData(self._model)
    palm_name = f"{hand_side}_palm_link"
    self._palm_id = self._model.body(palm_name).id
    body_names = [palm_name] + [
      f"{hand_side}_finger{finger}_link{link}"
      for finger in range(1, 6) for link in range(1, 5)
    ]
    self._body_ids = np.array([self._model.body(name).id for name in body_names])
    self._qpos_ids = np.array([
      self._model.joint(name).qposadr[0] for name in joint_names(hand_side)
    ])
    self._tag_pos = const.tag_in_palm_pos
    self._tag_rotation = matrix_from_quat(const.tag_in_palm_quat)
    # Match reorient_terms.py and the Hand2 env_cfgs.py overrides without importing
    # the training stack into deployment.
    self._up_axis, self._up_sign = cage_up_axis_sign(gen, hand_side)
    self._threshold, self._max_count = {
      1: (10, 15.0), 2: (25, 37.5),
    }[gen]
    self._counter = 0.0

  def update(self, joint_pos: np.ndarray, cube_pos_tag: np.ndarray) -> bool:
    self._data.qpos[self._qpos_ids] = joint_pos
    self._mujoco.mj_kinematics(self._model, self._data)
    palm_pos = self._data.xpos[self._palm_id]
    palm_rotation = self._data.xmat[self._palm_id].reshape(3, 3)
    hand_in_palm = (self._data.xpos[self._body_ids] - palm_pos) @ palm_rotation
    lo = hand_in_palm.min(axis=0) - 0.01
    hi = hand_in_palm.max(axis=0) + 0.01
    if self._up_sign == 1.0:
      hi[self._up_axis] = hand_in_palm[:, self._up_axis].max() + 0.03
    else:
      lo[self._up_axis] = hand_in_palm[:, self._up_axis].min() - 0.03
    cube_in_palm = self._tag_pos + self._tag_rotation @ cube_pos_tag
    outside = bool(np.any(cube_in_palm < lo) or np.any(cube_in_palm > hi))
    self._counter = min(self._counter + 1.0, self._max_count) if outside \
        else max(self._counter - 0.5, 0.0)
    return self._counter >= self._threshold


def _filename_part(text: str) -> str:
  return _FILENAME_UNSAFE.sub("-", text).strip("-._")


def _log_root() -> Path:
  return Path(os.environ.get(_LOG_DIR_ENV) or _LOG_DIR_DEFAULT).expanduser().absolute()


def _auto_log_name(started: datetime, sn: str | None, hand: str, ckpt: str) -> str:
  """Name the log after the run: start time, hand, and the policy that was loaded.

  The policy is its run directory plus the first 8 hex digits of the ONNX SHA-256; only the
  run directory is shortened to keep the name within ``_LOG_NAME_MAX``.
  """
  path = Path(ckpt).resolve()
  run = _filename_part(path.parent.name) or _filename_part(path.stem) or "policy"
  with open(ckpt, "rb") as f:
    sha = hashlib.file_digest(f, "sha256").hexdigest()[:8]
  sn_part = _filename_part(sn or "")[:_LOG_SN_MAX] or "auto"
  head = f"{started:%Y%m%d-%H%M%S}_{sn_part}_{hand}_"
  tail = f"-{sha}.npz"
  room = _LOG_NAME_MAX - _LOG_SEQ_RESERVE - len(head) - len(tail)
  return f"{head}{run[:room].rstrip('-._')}{tail}"


def _log_path(
  p: argparse.ArgumentParser, args: argparse.Namespace, ckpt: str, sn: str | None,
  started: datetime,
) -> Path:
  """Fail now, not after a full real-hand run, if the per-tick log cannot be written on exit."""
  if args.log_npz is None:
    directory = _log_root() / f"{started:%Y%m%d}"
    what = "the automatic log"
    hint = f"; set {_LOG_DIR_ENV} to a writable directory or pass --no-log"
    try:
      name = _auto_log_name(started, "mock" if args.mock else sn, args.hand, ckpt)
    except OSError as e:
      p.error(f"cannot read checkpoint {ckpt!r}: {e.strerror}")
  else:
    path = Path(args.log_npz).expanduser().absolute()
    if path.suffix != ".npz":
      p.error(f"--log-npz {args.log_npz!r} must end with .npz")
    directory, name, what, hint = path.parent, path.name, "--log-npz", ""
  try:
    directory.mkdir(parents=True, exist_ok=True)
  except OSError as e:
    p.error(f"{what} cannot create directory {str(directory)!r}: {e}{hint}")
  if not os.access(directory, os.W_OK | os.X_OK):
    p.error(f"{what} directory {str(directory)!r} is not writable{hint}")
  return directory / name


def _log_names(path: Path, stamp: str | None):
  yield path
  stem = path.stem
  if stamp is not None:
    stem = f"{stem}-{stamp}"
    yield path.with_name(f"{stem}.npz")
  for n in itertools.count(2):
    yield path.with_name(f"{stem}-{n}.npz")


def _claim_log(path: Path, stamp: str | None) -> BinaryIO:
  """Create the log file now, so the path printed at startup is the one that gets written.

  Exclusive creation, not an existence check followed by a write: of two runs that pick the
  same name in the same second, the later one gets the next free name instead of replacing
  the earlier log. A taken name becomes ``<name>-2``, ``<name>-3``, ...; with ``stamp`` (an
  explicit --log-npz) the first alternative is ``<name>-<stamp>``.
  """
  for candidate in _log_names(path, stamp):
    try:
      return open(candidate, "xb")
    except FileExistsError:
      pass


def _save_log(rec: dict, log_file: BinaryIO) -> None:
  ticks = len(rec["t"])
  with log_file:
    if ticks:
      np.savez(log_file, **{k: np.asarray(v) for k, v in rec.items()})
  if ticks:
    print(f"[run_policy] per-tick log ({ticks} ticks) → {log_file.name}")
  else:
    os.unlink(log_file.name)
    print(f"[run_policy] no ticks recorded, removed the empty log {log_file.name}")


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


class _MockCubeReceiver:
  """Synthesize an in-cage rotating cube pose in the wrist-tag frame for --mock-cube."""

  def __init__(self, gen: int, hand_side: str, const, publisher=None):
    if gen == 1:
      world_cube_pos = np.array([-0.0967, 0.0100, 0.5599], dtype=np.float64)
      cube_in_palm = quat_apply(quat_inv(const.root_quat), world_cube_pos - const.root_pos)
    else:
      right_const = const if hand_side == "right" else load_constants(2, "right")
      world_cube_pos = np.array([-0.108, 0.0072, 0.5616], dtype=np.float64)
      cube_in_palm = quat_apply(
        quat_inv(right_const.root_quat), world_cube_pos - right_const.root_pos
      )
      if hand_side == "left":
        cube_in_palm[1] = -cube_in_palm[1]
    self._pos_tag = quat_apply(
      quat_inv(const.tag_in_palm_quat), cube_in_palm - const.tag_in_palm_pos
    )
    self._publisher = publisher
    self._t0 = time.monotonic()
    self._count = 0

  def _quat_now(self) -> np.ndarray:
    angle = 0.4 * (time.monotonic() - self._t0)
    return np.array([math.cos(0.5 * angle), 0.0, 0.0, math.sin(0.5 * angle)], dtype=np.float64)

  def _publish(self, quat: np.ndarray) -> None:
    if self._publisher is not None:
      self._publisher.publish(self._pos_tag, quat, frame=self._count)

  def wait_for_fix(self, timeout_s: float) -> bool:
    del timeout_s
    self._publish(self._quat_now())
    return True

  def age_s(self) -> float:
    return 0.0

  def latest(self) -> tuple[np.ndarray, np.ndarray]:
    quat = self._quat_now()
    self._count += 1
    self._publish(quat)
    return self._pos_tag.copy(), quat

  @property
  def count(self) -> int:
    return self._count

  def close(self) -> None:
    self._publisher = None


@contextlib.contextmanager
def _ignore_interrupt_signals():
  if threading.current_thread() is not threading.main_thread():
    yield
    return
  previous = []
  for name in ("SIGINT", "SIGTERM", "SIGHUP"):
    sig = getattr(signal, name, None)
    if sig is not None:
      previous.append((sig, signal.signal(sig, signal.SIG_IGN)))
  try:
    yield
  finally:
    for sig, handler in previous:
      if handler is not None:
        signal.signal(sig, handler)


def _shutdown(driver, rec: dict | None, log_file: BinaryIO | None) -> None:
  closed = driver is None
  saved = log_file is None
  while not (closed and saved):
    try:
      with _ignore_interrupt_signals():
        if not closed:
          closed = True
          try:
            print("[run_policy] disabling hand…")
          except BaseException:  # noqa: BLE001
            pass
          try:
            driver.close()
          except BaseException as e:  # noqa: BLE001 - a failed disable must still be reported
            try:
              print(f"[run_policy] ⚠ driver.close() FAILED: {e} — HAND MAY STILL BE LIVE")
            except BaseException:  # noqa: BLE001
              pass

        if not saved:
          saved = True
          try:
            _save_log(rec, log_file)
          except BaseException as e:  # noqa: BLE001 - log loss must never mask shutdown
            try:
              print(f"[run_policy] ⚠ per-tick log NOT saved: {e}")
            except BaseException:  # noqa: BLE001
              pass
    except KeyboardInterrupt:
      continue


def main() -> None:
  _install_signal_handlers()
  p = argparse.ArgumentParser()
  p.add_argument("--gen", type=int, choices=(1, 2), default=2,
                help="hand generation (default: 2)")
  p.add_argument("--hand", choices=["right", "left"], required=True)
  p.add_argument("--ckpt", type=str, default=None,
                 help="ONNX path (default policies/policy_hand{gen}_<hand>.onnx)")
  p.add_argument("--sn", type=str, default=None,
                 help="Hand serial number (default: config/control.yaml, else auto-connect)")
  p.add_argument("--mock", action="store_true", help="Run without hardware (MockHandDriver)")
  p.add_argument(
    "--mock-cube",
    action="store_true",
    help="Synthesize an in-cage cube pose without a camera observer (requires --mock)",
  )
  p.add_argument("--goal-mode", choices=["so3", "aligned"], default="so3",
                 help="'so3'=uniform goals (as trained); 'aligned'=face-up axis-aligned (simplified)")
  p.add_argument("--initial-goal", default=None,
                 help="first goal quat w,x,y,z in tag frame (e.g. 1,0,0,0 = red/TOP up); "
                      "default = sampled")
  p.add_argument(
    "--cube-wait",
    type=float,
    default=5.0,
    help="seconds to wait for the first valid cube pose before entering the main loop "
         "(default: 5.0)",
  )
  p.add_argument(
    "--cube-timeout",
    type=float,
    default=0.5,
    help="stop if the cube pose is older than this many seconds; 0 disables "
         "(default: 0.5, matching the WUJI Hand 2 driver's joint-state fault timeout)",
  )
  p.add_argument("--servo-hz", type=float, default=None)
  p.add_argument("--effort-limit", type=float, default=None,
                 help="WUJI Hand 1 only, amperes (default: the Hand 1 driver's 0.5); WUJI "
                      "Hand 2 torque limits come from the policy's config.json")
  p.add_argument("--verbose", action="store_true",
                 help="print every joint's kp/kd/torque limit at startup, not just min/max")
  p.add_argument("--ema-alpha", type=float, default=None,
                 help="action smoothing (lower = slower/smoother)")
  p.add_argument("--action-scale", type=float, default=None,
                 help="per-action motion size (lower = smaller motions)")
  p.add_argument("--success-threshold", type=float, default=None)
  p.add_argument("--goal-hold", type=float, default=None)
  p.add_argument("--goal-timeout", type=float, default=None)
  p.add_argument("--goal-rest", type=float, default=None,
                 help="seconds to keep a reached goal before switching "
                      "(default 3; config goal.rest_s)")
  p.add_argument("--no-rest", action="store_true",
                 help="disable the post-goal rest")
  p.add_argument("--seed", type=int, default=0)
  log = p.add_mutually_exclusive_group()
  log.add_argument("--log-npz", default=None, metavar="PATH",
                   help="write the per-tick log (obs/action/target/encoders/cube/goal) to PATH "
                        f"on exit, instead of {_LOG_DIR_DEFAULT}/YYYYMMDD/"
                        "<start>_<sn>_<hand>_<policy>.npz (the directory comes from "
                        f"${_LOG_DIR_ENV} if set); a taken name is never overwritten, the log "
                        "goes to <name>-YYYYMMDD-HHMMSS.npz instead")
  log.add_argument("--no-log", action="store_true", help="do not record the per-tick log")
  args = p.parse_args()
  if args.mock_cube and not args.mock:
    p.error("--mock-cube requires --mock; refusing synthetic cube pose on real hardware")
  try:
    check_gen_side(args.gen, args.hand)
  except ValueError as e:
    p.error(str(e))
  if args.gen == 2 and args.effort_limit is not None:
    p.error("--effort-limit applies to WUJI Hand 1 only (amperes); WUJI Hand 2 torque "
            "limits come from the policy's config.json (torque_limit_nm)")
  if not math.isfinite(args.cube_wait) or args.cube_wait < 0:
    p.error("--cube-wait must be a finite non-negative number")
  if not math.isfinite(args.cube_timeout) or args.cube_timeout < 0:
    p.error("--cube-timeout must be a finite non-negative number")
  np.random.seed(args.seed)

  ctl, gl = config_loader.control(), config_loader.goal()
  servo_hz = _pick(args.servo_hz, ctl, "servo_hz", 100.0)
  success_threshold = _pick(args.success_threshold, gl, "success_threshold_rad", 0.4)
  goal_hold = _pick(args.goal_hold, gl, "hold_s", 0.5)
  goal_timeout = _pick(args.goal_timeout, gl, "timeout_s", 8.0)
  goal_rest = 0.0 if args.no_rest else _pick(args.goal_rest, gl, "rest_s", 3.0)
  sn = args.sn or config_loader.serial_number(args.hand) or None

  const = load_constants(args.gen, args.hand)
  ckpt = args.ckpt or str(_POLICY_DIR / f"policy_hand{args.gen}_{args.hand}.onnx")
  started = datetime.now()
  log_path = None if args.no_log else _log_path(p, args, ckpt, sn, started)
  policy = ONNXPolicy(ckpt, const, hand_side=args.hand)
  driver = None
  rec = None
  log_file = None
  goal_pub = None
  joint_pub = None
  cube_recv = None
  cube_pub = None
  try:
    const = policy.constants
    cfg = policy.config
    if args.gen == 2:
      gains = policy.hand2_gains()
      for line in gain_report(joint_names(args.hand), gains, args.verbose):
        print(line)
      driver_kwargs = {"kp": gains.kp, "kd": gains.kd, "torque_limit_nm": gains.torque_limit}
      drive_note = (f"control=MIT_V2 torque_limit[{gains.torque_limit.min():.3f}-"
                    f"{gains.torque_limit.max():.3f}] N*m")
    else:
      driver_kwargs = {}
      if args.effort_limit is not None:
        driver_kwargs["effort_limit_a"] = args.effort_limit
      drive_note = f"effort={0.5 if args.effort_limit is None else args.effort_limit}A"
    ctrl_dt = float(cfg.get("ctrl_dt", 0.05))
    episode_steps = None
    if policy.recurrent is not None:
      episode_length_s = cfg.get("episode_length_s")
      if (type(episode_length_s) not in (int, float)
          or not math.isfinite(episode_length_s) or episode_length_s <= 0):
        raise ValueError("recurrent policy requires a positive finite episode_length_s")
      _require_positive_finite("ctrl_dt", ctrl_dt)
      episode_steps = math.ceil(episode_length_s / ctrl_dt)
    ema_alpha = args.ema_alpha if args.ema_alpha is not None \
        else float(ctl.get("ema_alpha", cfg.get("ema_alpha", 0.5)))
    action_scale = args.action_scale if args.action_scale is not None \
        else float(ctl.get("action_scale", cfg.get("action_scale", 0.5)))
    if ema_alpha != cfg.get("ema_alpha", 0.5) or action_scale != cfg.get("action_scale", 0.5):
      print(f"[run_policy] OVERRIDE ema_alpha={ema_alpha} action_scale={action_scale} "
            f"(trained: ema={cfg.get('ema_alpha')} scale={cfg.get('action_scale')})")
    post = ActionPostprocessor(
      const,
      action_scale=action_scale,
      ema_alpha=ema_alpha,
      warmup_time_s=cfg.get("warmup_time_s", 0.4),
      ctrl_dt=ctrl_dt,
    )
    asm = ObsAssembler(const)
    init_goal = None
    if args.initial_goal is not None:
      init_goal = np.array([float(x) for x in args.initial_goal.split(",")], dtype=np.float64)
    goal_gen = AutoGoal(success_threshold, goal_hold, goal_timeout, ctrl_dt,
                        mode=args.goal_mode, initial_goal=init_goal, rest_s=goal_rest)
    cage = CageDropDetector(args.gen, args.hand, const) if policy.recurrent is not None else None

    driver = make_driver(
      args.gen, args.hand, sn, mock=args.mock, constants=const, **driver_kwargs,
    )
    goal_pub = GoalPublisher()
    joint_pub = JointPublisher()
    if args.mock_cube:
      try:
        cube_pub = CubePublisher()
      except zmq.ZMQError as e:
        print(f"[run_policy] warning: CubePublisher bind failed ({e}); continuing without ZMQ cube publish")
        cube_pub = None
      cube_recv = _MockCubeReceiver(args.gen, args.hand, const, publisher=cube_pub)
    else:
      cube_recv = CubeReceiver()
    if not cube_recv.wait_for_fix(args.cube_wait):
      raise SystemExit(
        f"[run_policy] no valid cube pose within {args.cube_wait}s — is "
        "cube_world_observer.py running, is its zmq port the same as "
        "config/control.yaml, and has the world frame been fixed?"
      )

    mode = "MOCK (no hardware)" if args.mock else f"REAL sn={sn or 'auto-connect'}"
    print(f"[run_policy] gen={args.gen} hand={args.hand} ckpt={Path(ckpt).name} ctrl_dt={ctrl_dt} "
          f"driver={mode} {drive_note} goal_rest={goal_rest}s")
    if log_path is None:
      print("[run_policy] per-tick log disabled (--no-log)")
    else:
      stamp = None if args.log_npz is None else f"{started:%Y%m%d-%H%M%S}"
      log_file = _claim_log(log_path, stamp)
      rec = {k: [] for k in ("t", "obs", "raw", "target", "enc", "cube_pos",
                             "cube_quat", "goal", "err_deg")}
      print(f"[run_policy] log-npz -> {log_file.name}")
    print(f"[run_policy] policy config: {cfg}")
    print("[run_policy] homing…")
    driver.home()
    policy.reset()
    episode_step = 0
    if not args.mock:
      input("[run_policy] hand homed. Press ENTER to let the policy take "
            "control of the real hand (Ctrl+C to abort)... ")

    servo_dt = 1.0 / servo_hz
    last_raw = np.zeros(const.action_dim)
    cube_pos, cube_quat = cube_recv.latest()
    goal = goal_gen.goal
    target = post.default_target
    enc = driver.read_encoders()
    obs = asm.build(enc, target, cube_pos, cube_quat, goal, last_raw)

    print("[run_policy] running. Ctrl+C to stop.")
    last_report = 0.0
    last_temp_report = 0.0
    t_start = time.monotonic()
    while True:
      hw_fault = driver.fault()
      if hw_fault:
        print(f"\n[run_policy] ⛔ HAND FAULT — {hw_fault}")
        print("[run_policy] stopping WITHOUT homing (won't drive faulted joints); "
              "motors will be disabled.")
        break

      age = cube_recv.age_s()
      if args.cube_timeout > 0 and (age is None or age > args.cube_timeout):
        policy.reset()
        shown = "never" if age is None else f"{age:.2f}s"
        print(f"\n[run_policy] ⛔ VISION STALE — no cube pose for {shown} "
              "(camera down / tag occluded / world frame lost); "
              "motors will be disabled.")
        break

      t0 = time.monotonic()
      if episode_steps is not None:
        dropped = cage.update(enc, cube_pos)
        if dropped or episode_step >= episode_steps:
          policy.reset()
          episode_step = 0
      raw = policy(obs)
      if episode_steps is not None:
        episode_step += 1
      prev_target = target
      target = post.process(raw)

      n_sub = max(1, int(ctrl_dt / servo_dt))
      for i in range(1, n_sub + 1):
        s = i / n_sub
        driver.write_target(prev_target + s * (target - prev_target))
        goal_pub.publish(goal)
        joint_pub.publish(target, enc)
        rem = t0 + servo_dt * i - time.monotonic()
        if rem > 0:
          time.sleep(rem)

      cube_pos, cube_quat = cube_recv.latest()
      err_before = goal_gen.err_deg(cube_quat)
      goal = goal_gen.update(cube_quat)
      enc = driver.read_encoders()
      obs = asm.build(enc, target, cube_pos, cube_quat, goal, last_raw)
      last_raw = raw

      if rec is not None:
        rec["t"].append(time.monotonic() - t_start)
        rec["obs"].append(obs.copy())
        rec["raw"].append(raw.copy())
        rec["target"].append(target.copy())
        rec["enc"].append(enc.copy())
        rec["cube_pos"].append(cube_pos.copy())
        rec["cube_quat"].append(cube_quat.copy())
        rec["goal"].append(goal.copy())
        rec["err_deg"].append(err_before)

      now = time.monotonic()
      if now - last_report > 5.0:
        report_age = cube_recv.age_s()
        shown_age = "never" if report_age is None else f"{report_age:.2f}s"
        print(f"[run_policy] cube↔goal err={err_before:6.1f}°  "
              f"cube_pos_tag={np.round(cube_pos, 3)}  cube_msgs={cube_recv.count}  "
              f"cube_age={shown_age}  "
              f"reached={goal_gen.reached} timedout={goal_gen.timedout}", flush=True)
        last_report = now
      if now - last_temp_report > 10.0:
        summary = driver.temp_summary()
        if summary is not None:
          print(f"[run_policy] temp: {summary}", flush=True)
        last_temp_report = now
  except KeyboardInterrupt:
    policy.reset()
    if driver is not None:
      print("\n[run_policy] Ctrl+C — homing hand…")
      try:
        driver.home()
      except Exception:
        pass
  finally:
    _shutdown(driver, rec, log_file)
    try:
      policy.reset()
    except BaseException:  # noqa: BLE001
      pass
    for endpoint in (cube_recv, cube_pub, goal_pub, joint_pub):
      if endpoint is not None and hasattr(endpoint, "close"):
        try:
          endpoint.close()
        except BaseException:  # noqa: BLE001
          pass


if __name__ == "__main__":
  main()
