# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
"""WUJI Hand 2 reorient task registration."""

from dataclasses import replace

from mjlab.tasks.registry import register_mjlab_task

from wuji_mjlab.rl.runner import WujiOnPolicyRunner

from .env_cfgs import wuji_hand2_reorient_env_cfg
from .rsl_rl.ppo import wuji_hand2_reorient_ppo_runner_cfg


def _hand2_rl_cfg(run_name: str, experiment_name: str):
  return replace(
    wuji_hand2_reorient_ppo_runner_cfg(run_name=run_name, max_iterations=4000),
    experiment_name=experiment_name,
  )


register_mjlab_task(
  task_id="WujiHand2_Reorient",
  env_cfg=wuji_hand2_reorient_env_cfg(num_envs=16384),
  play_env_cfg=wuji_hand2_reorient_env_cfg(play=True),
  rl_cfg=_hand2_rl_cfg("Reorient_Hand2", "wuji_reorient_hand2"),
  runner_cls=WujiOnPolicyRunner,
)
