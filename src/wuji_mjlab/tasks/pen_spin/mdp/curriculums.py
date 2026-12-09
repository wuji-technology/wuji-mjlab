# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
"""Curriculum terms for the single-hand tracking task."""

from __future__ import annotations


def linear_step_curriculum(
  env,
  env_ids,
  warmup_frac: float,
  full_frac: float,
) -> dict:
  """Disturbance progress: flat 0 during a warmup, then a linear ramp to 1.

  Replaces the success-rate rule for RSI/adaptive-sampling runs: with random
  start frames the ``time_out``-based success definition is biased by where an
  episode starts, so gating the disturbance on it couples the curriculum to the
  sampler. Here progress ignores performance entirely::

    progress = clamp((step - warmup) / (full - warmup), 0, 1)

  ``warmup`` and ``full`` are the fractions ``warmup_frac`` and ``full_frac`` of
  ``env.max_common_steps``, the whole run's length: total iterations, counting
  a resumed checkpoint's, times ``num_steps_per_env``. The schedule therefore
  follows ``agent.max_iterations``.
  ``common_step_counter`` advances once per control step per rank. With the
  WUJI Hand 2 production setting (``warmup_frac=0.1``, ``full_frac=0.6``) and
  4_000 iterations of 40 steps, the disturbance stays at zero for the first
  400 iterations and reaches full strength at iteration 2_400. The dict shape
  (``value`` first) matches what ``get_curriculum_value`` reads for the object
  wrench, fingertip bumps, action mask, and reset-state noise.
  """
  if not 0.0 <= warmup_frac < full_frac <= 1.0:
    raise ValueError(
      f"need 0 <= warmup_frac < full_frac <= 1, got warmup_frac={warmup_frac} "
      f"and full_frac={full_frac}"
    )
  total_steps = getattr(env, "max_common_steps", None)
  if total_steps is None:
    raise ValueError(
      "Set env.max_common_steps to max_iterations * num_steps_per_env "
      "before the first reset; the disturbance ramp is a fraction of it."
    )
  total = max(float(total_steps), 1.0)
  warmup = warmup_frac * total
  span = (full_frac - warmup_frac) * total
  progress = min(max((env.common_step_counter - warmup) / span, 0.0), 1.0)
  return {"value": progress, "progress": progress}
