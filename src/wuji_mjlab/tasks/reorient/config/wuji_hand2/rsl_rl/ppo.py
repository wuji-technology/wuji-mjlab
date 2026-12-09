# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
"""RL configuration for the WUJI Hand Reorient task."""

from mjlab.rl import (
  RslRlModelCfg,
  RslRlOnPolicyRunnerCfg,
  RslRlPpoAlgorithmCfg,
)


def wuji_hand2_reorient_ppo_runner_cfg(
  run_name: str = "Reorient",
  max_iterations: int = 5000,
) -> RslRlOnPolicyRunnerCfg:
  """Build the PPO runner cfg for the WUJI Hand 2 reorient tasks."""
  return RslRlOnPolicyRunnerCfg(
    obs_groups={"actor": ("policy",), "critic": ("critic",)},
    actor=RslRlModelCfg(
      hidden_dims=(512, 256, 128),
      activation="elu",
      obs_normalization=True,
      distribution_cfg={
        "class_name": "rsl_rl.modules:HeteroscedasticGaussianDistribution",
        "init_std": 0.5,
        "std_range": (0.2, 50.0),
        "std_type": "scalar",
      },
      rnn_type="gru",
      rnn_hidden_dim=256,
      rnn_num_layers=1,
      class_name="RNNModel",
    ),
    critic=RslRlModelCfg(
      hidden_dims=(512, 512, 256, 128),
      activation="elu",
      obs_normalization=True,
      class_name="MLPModel",
    ),
    algorithm=RslRlPpoAlgorithmCfg(
      value_loss_coef=0.5,
      use_clipped_value_loss=False,
      clip_param=0.2,
      entropy_coef=0.001,
      num_learning_epochs=4,
      num_mini_batches=32,
      learning_rate=1.5e-4,
      schedule="fixed",
      gamma=0.996,
      lam=0.95,
      max_grad_norm=1.0,
    ),
    experiment_name="wuji_reorient_hand2",
    logger="tensorboard",
    wandb_project="",
    run_name=run_name,
    save_interval=50,
    num_steps_per_env=50,
    max_iterations=max_iterations,
  )
