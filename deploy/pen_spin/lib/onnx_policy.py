# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
"""Torch-free ONNX policy runner for the fixed-wrist pen-spin contract."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np

from lib.motion_clip import NUM_JOINTS, RIGHT_FINGER_JOINT_NAMES

OBS_DIM = 155
ACTION_DIM = 20

# Names of the control fields in the exported config.json; deployment cannot import
# them from src/wuji_mjlab/rl/onnx_export.py (_build_config), so this copy must stay
# equal to what it writes.
CONTROL_CONFIG_KEYS = ("ctrl_dt", "action_scale", "action_residual_clip", "action_ema_alpha")

# Names of the WUJI Hand 2 gain fields in the exported config.json; deployment
# cannot import them from src/wuji_mjlab/rl/actuator_gains.py (GAIN_CONFIG_KEYS), so
# this copy must stay equal to it.
GAIN_CONFIG_KEYS = ("kp_nm_per_rad", "kd_nm_s_per_rad", "torque_limit_nm")

_REMEDY = (
    "Use a policy from this release's asset bundle, "
    "or train and export your own with this release's code."
)


def _gain_vector(path: Path, key: str, value: Any) -> np.ndarray:
    message = f"{path}: {key} must be {NUM_JOINTS} finite positive numbers in joint_order"
    try:
        vector = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError):
        raise ValueError(message) from None
    if vector.shape != (NUM_JOINTS,) or not (np.isfinite(vector) & (vector > 0)).all():
        raise ValueError(message)
    return vector


def _span(values: np.ndarray) -> str:
    return f"{values.min():g}..{values.max():g}"


def _finite(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


class ONNXPolicy:
    """Load one ONNX policy together with the config.json the exporter wrote beside it.

    That file carries the control settings and the WUJI Hand 2 gains and torque
    limits (MIT_V2, physical units). The model's input and output widths are
    checked against the fixed-wrist pen-spin observation and action.
    """

    def __init__(self, path: str | Path):
        # Limit worker threads to avoid contention with the camera observer.
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        import onnxruntime as ort

        self.path = Path(path).expanduser().resolve()
        if self.path.suffix != ".onnx":
            raise ValueError(f"pen-spin deploy expects an .onnx policy, got {self.path}")
        if not self.path.is_file():
            raise FileNotFoundError(f"policy not found: {self.path}")

        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(self.path), sess_options=options, providers=["CPUExecutionProvider"]
        )
        inputs = self.session.get_inputs()
        outputs = self.session.get_outputs()
        if len(inputs) != 1 or len(outputs) != 1:
            raise ValueError("pen-spin policy must have exactly one input and output")
        self._input = inputs[0].name
        self._output = outputs[0].name
        input_dim = inputs[0].shape[-1]
        output_dim = outputs[0].shape[-1]
        if input_dim != OBS_DIM or output_dim != ACTION_DIM:
            raise ValueError(
                f"policy IO ({input_dim}->{output_dim}) != expected "
                f"({OBS_DIM}->{ACTION_DIM})"
            )

        self.config_path = self._find_config()
        self.config = self._load_config()
        self.kp, self.kd, self.torque_limit = self._load_gains()
        (
            self.ctrl_dt,
            self.action_scale,
            self.action_residual_clip,
            self.action_ema_alpha,
        ) = self._load_control()
        self.obs_dim = OBS_DIM

        # The first forward pays allocation and kernel selection.
        self.infer(np.zeros(OBS_DIM, dtype=np.float32))

        print(
            f"[pen policy] loaded {self.path.name}: "
            f"obs_dim={OBS_DIM} action_dim={ACTION_DIM}"
        )
        print(f"  config: {self.config_path}")
        print(
            f"  gains: kp={_span(self.kp)} N*m/rad  "
            f"kd={_span(self.kd)} N*m*s/rad  torque_limit={_span(self.torque_limit)} N*m"
        )
        print(
            f"  ctrl_dt={self.ctrl_dt}  scale={self.action_scale}  "
            f"clip={self.action_residual_clip}  ema_alpha={self.action_ema_alpha}"
        )

    def _find_config(self) -> Path:
        candidates = (
            self.path.with_name(self.path.name + ".config.json"),
            self.path.with_name("config.json"),
        )
        for candidate in candidates:
            if candidate.is_file():
                return candidate
        raise FileNotFoundError(
            f"no config.json for {self.path}: expected {candidates[0].name} or "
            f"{candidates[1].name} next to it. The exporter writes it beside "
            "policy.onnx; it carries the control settings and the joint gains and "
            "torque limits that deployment needs"
        )

    def _load_config(self) -> dict[str, Any]:
        with self.config_path.open(encoding="utf-8") as stream:
            config = json.load(stream)
        if not isinstance(config, dict):
            raise ValueError(f"policy config must be a JSON object: {self.config_path}")
        return config

    def _load_gains(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        path, config = self.config_path, self.config
        missing = [key for key in GAIN_CONFIG_KEYS if key not in config]
        if missing:
            raise ValueError(
                "policy package lacks the kp/kd gain fields "
                f"({', '.join(GAIN_CONFIG_KEYS)}); it predates MIT_V2 deployment. "
                f"{_REMEDY} config: {path}; missing: {', '.join(missing)}"
            )
        if config.get("joint_order") != list(RIGHT_FINGER_JOINT_NAMES):
            raise ValueError(
                f"{path}: joint_order must list the {NUM_JOINTS} deployment joints "
                f"{RIGHT_FINGER_JOINT_NAMES[0]} .. {RIGHT_FINGER_JOINT_NAMES[-1]} "
                f"in finger-major order, got {config.get('joint_order')!r}"
            )
        kp, kd, torque_limit = (
            _gain_vector(path, key, config[key]) for key in GAIN_CONFIG_KEYS
        )
        return kp, kd, torque_limit

    def _load_control(self) -> tuple[float, float, tuple[float, float], float]:
        missing = [key for key in CONTROL_CONFIG_KEYS if key not in self.config]
        if missing:
            raise ValueError(
                f"policy package lacks the control fields ({', '.join(CONTROL_CONFIG_KEYS)}). "
                f"{_REMEDY} config: {self.config_path}; missing: {', '.join(missing)}"
            )
        ctrl_dt = self.config["ctrl_dt"]
        action_scale = self.config["action_scale"]
        clip = self.config["action_residual_clip"]
        ema_alpha = self.config["action_ema_alpha"]
        requirements = (
            ("ctrl_dt", "a finite number > 0", _finite(ctrl_dt) and ctrl_dt > 0),
            ("action_scale", "a finite number > 0", _finite(action_scale) and action_scale > 0),
            (
                "action_residual_clip",
                "[low, high] of finite numbers with low < high",
                isinstance(clip, list)
                and len(clip) == 2
                and all(_finite(bound) for bound in clip)
                and clip[0] < clip[1],
            ),
            (
                "action_ema_alpha",
                "a finite number in [0, 1]",
                _finite(ema_alpha) and 0 <= ema_alpha <= 1,
            ),
        )
        for key, requirement, met in requirements:
            if not met:
                raise ValueError(
                    f"{self.config_path}: {key} must be {requirement}, "
                    f"got {self.config[key]!r}. {_REMEDY}"
                )
        return (
            float(ctrl_dt),
            float(action_scale),
            (float(clip[0]), float(clip[1])),
            float(ema_alpha),
        )

    def infer(self, obs: np.ndarray) -> np.ndarray:
        if obs.shape != (OBS_DIM,):
            raise ValueError(f"obs shape {obs.shape} disagrees with obs_dim={OBS_DIM}")
        vector = np.asarray(obs, dtype=np.float32).reshape(1, OBS_DIM)
        action = self.session.run([self._output], {self._input: vector})[0]
        return np.asarray(action, dtype=np.float32).reshape(ACTION_DIM)
