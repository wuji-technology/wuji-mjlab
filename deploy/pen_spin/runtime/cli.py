# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
"""Command line for the public fixed-wrist pen-spin runtime."""

from __future__ import annotations

import argparse
import math

from lib.config_loader import get_timing


def _positive_float(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a number") from None
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError(f"must be finite and greater than 0, got {text}")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pen-spin-runtime",
        description="Fixed-wrist pen-spin deployment for the WUJI Hand.",
    )
    source = parser.add_argument_group("release artifacts")
    source.add_argument("--policy", required=True, help="exported policy .onnx")
    source.add_argument("--motion", required=True, help="reference clip .npz")

    mode = parser.add_argument_group("mode")
    mode.add_argument("--hold-last-frame", action="store_true",
                      help="keep running against a stationary final reference until manually stopped")
    mode.add_argument("--open-loop", action="store_true",
                      help="stream the reference joint trajectory directly without running the policy")
    mode.add_argument("--obj-from-ref", action="store_true",
                      help="feed the reference clip object pose instead of live camera observations")

    io = parser.add_argument_group("hardware and streams")
    io.add_argument("--no-hardware", action="store_true",
                    help="use a stub hand controller instead of connecting to physical hardware")
    io.add_argument("--hand-sn", help="serial number; otherwise the only hand on the bus")
    sim = io.add_mutually_exclusive_group()
    sim.add_argument("--sim", dest="sim", action="store_true", default=True,
                     help="open the live MuJoCo mirror alongside policy control (default; requires a desktop display)")
    sim.add_argument("--no-sim", dest="sim", action="store_false",
                     help="disable the mirror for headless deployment; real-hand control remains enabled")
    io.add_argument("--hq-render", action=argparse.BooleanOptionalAction, default=True,
                    help="use studio lighting and silver-grey ground in the mirror viewer, "
                         "hiding debug frames, collision geoms, and non-alignment pen axes "
                         "(on by default; pass --no-hq-render for the raw debug view or lower GPU load)")
    io.add_argument("--pen-host", default="localhost",
                    help="camera observer host (default: localhost)")
    io.add_argument("--pen-port", type=int, default=5555,
                    help="camera observer ZMQ port (default: 5555)")
    # The shipped tag layout describes the physical pen with a +Z shaft. The
    # policy and reference clips use the tracking frame (+X), so live camera poses
    # must be converted unless a custom observer already publishes +X.
    io.add_argument("--pen-source-frame", choices=("tracking-x", "source-z"),
                    default="source-z",
                    help="observer pen body frame; source-z is the shipped tag layout")
    io.add_argument("--pen-axis-offset-m", type=float, default=0.0,
                    help="optional offset toward the pen A_top axis")
    io.add_argument("--jmode", choices=("neg90", "default"), default="default",
                    help="default: level jig base, hand pitched down 10 degrees; neg90: legacy flat-hand scene")
    io.add_argument("--servo-hz", type=_positive_float, default=None, metavar="HZ",
                    help="servo streaming rate in Hz (default: timing.servo_hz in config/control.yaml)")
    io.add_argument("--init-curl-deg", type=float, default=0.0, metavar="DEG",
                    help="initial finger curl offset in degrees applied at startup (default: 0.0)")
    return parser


def resolve_sources(args) -> tuple[str, str]:
    """Return the explicit public release artifacts."""
    return args.policy, args.motion


def resolve_servo_hz(args) -> float:
    """The servo streaming rate: ``--servo-hz``, else ``timing.servo_hz`` of config/control.yaml."""
    return args.servo_hz if args.servo_hz is not None else float(get_timing()["servo_hz"])
