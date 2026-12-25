# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
"""WUJI-specific extension of mjlab's on-policy runner."""

from __future__ import annotations

import os

import torch
from mjlab.rl import MjlabOnPolicyRunner

DIST_BACKEND_ENV = "WUJI_DIST_BACKEND"
DIST_BACKENDS = ("gloo", "nccl")


class WujiOnPolicyRunner(MjlabOnPolicyRunner):
  def __init__(
    self,
    env,
    train_cfg: dict,
    log_dir: str | None = None,
    device: str = "cpu",
  ) -> None:
    env.unwrapped.max_common_steps = (
      train_cfg["max_iterations"] * train_cfg["num_steps_per_env"]
    )
    # mjlab serializes its logger setting as a string, while rsl-rl's plugin
    # resolver requires a class_name mapping. Rewrite it here rather than
    # duplicating mjlab's runner configuration dataclass.
    if log_dir is not None and train_cfg.get("logger") == "wandb":
      from wuji_mjlab.rl.log_writer import require_wandb_project

      train_cfg["wandb_project"] = require_wandb_project(train_cfg.get("wandb_project"))
      train_cfg["logger"] = {
        "class_name": "wuji_mjlab.rl.log_writer:WujiWandbLogWriter",
        "project_name": train_cfg["wandb_project"],
      }
    super().__init__(env, train_cfg, log_dir, device)
    metrics = getattr(getattr(env.unwrapped, "cfg", None), "metrics", {})
    if "action_jerk_rms" in metrics:
      from wuji_mjlab.tasks.reorient.mdp.metrics import MeanActionMetricsWrapper

      self.env = MeanActionMetricsWrapper(env, self.alg.get_policy())

  def _configure_multi_gpu(self) -> None:
    """rsl_rl's multi-GPU setup with a selectable process-group backend.

    rsl_rl hard-codes NCCL, which faults with a CUDA illegal memory access on
    GeForce RTX 5090 nodes at the first policy forward pass. Gradients and
    normalizer statistics are small, so gloo (the default here) costs little;
    set WUJI_DIST_BACKEND=nccl where NCCL works.
    """
    self.gpu_world_size = int(os.getenv("WORLD_SIZE", "1"))
    self.is_distributed = self.gpu_world_size > 1
    if not self.is_distributed:
      self.gpu_local_rank = 0
      self.gpu_global_rank = 0
      self.cfg["multi_gpu"] = None
      return

    backend = os.getenv(DIST_BACKEND_ENV, DIST_BACKENDS[0]).lower()
    if backend not in DIST_BACKENDS:
      raise ValueError(f"{DIST_BACKEND_ENV}={backend!r} is not one of {DIST_BACKENDS}")
    self.gpu_local_rank = int(os.getenv("LOCAL_RANK", "0"))
    self.gpu_global_rank = int(os.getenv("RANK", "0"))
    self.cfg["multi_gpu"] = {
      "global_rank": self.gpu_global_rank,
      "local_rank": self.gpu_local_rank,
      "world_size": self.gpu_world_size,
    }
    if self.device != f"cuda:{self.gpu_local_rank}":
      raise ValueError(
        f"Device '{self.device}' does not match expected device for local rank "
        f"'{self.gpu_local_rank}'."
      )
    if max(self.gpu_local_rank, self.gpu_global_rank) >= self.gpu_world_size:
      raise ValueError(
        f"Ranks (local {self.gpu_local_rank}, global {self.gpu_global_rank}) must "
        f"be below the world size {self.gpu_world_size}."
      )
    torch.distributed.init_process_group(
      backend=backend, rank=self.gpu_global_rank, world_size=self.gpu_world_size
    )
    torch.cuda.set_device(self.gpu_local_rank)
    print(
      f"[WujiOnPolicyRunner] distributed backend {backend}, rank "
      f"{self.gpu_global_rank}/{self.gpu_world_size}",
      flush=True,
    )

  def learn(
    self, num_learning_iterations: int, init_at_random_ep_len: bool = False
  ) -> None:
    total_iterations = self.current_learning_iteration + num_learning_iterations
    self._final_iteration = total_iterations - 1
    # rsl_rl adds num_learning_iterations to the loaded iteration and mjlab
    # restores common_step_counter, so a resumed run's step-scaled curricula
    # must span the whole run, not only the new iterations.
    self.env.unwrapped.max_common_steps = (
      total_iterations * self.cfg["num_steps_per_env"]
    )
    # Sync step-scaled curricula on resume immediately; empty env_ids leaves episode-driven terms untouched.
    self.env.unwrapped.curriculum_manager.compute(
      torch.empty(0, dtype=torch.long, device=self.env.unwrapped.device)
    )
    super().learn(num_learning_iterations, init_at_random_ep_len)

  def save(self, path: str, infos=None) -> None:
    original = self.cfg.get("upload_model")
    self.cfg["upload_model"] = self.should_upload_artifact()
    try:
      super().save(path, infos)
    finally:
      self.cfg["upload_model"] = original

  def should_upload_artifact(self) -> bool:
    """Whether the current iteration is eligible for a W&B artifact upload.

    ``>=`` prevents an upstream counter increment before the final save from
    silently suppressing the terminal artifact. Subclasses that emit their own
    artifacts should gate ``self.logger.save_model`` with this predicate.
    """
    if not self.cfg.get("upload_model"):
      return False
    final = getattr(self, "_final_iteration", None)
    if final is None:
      return False
    return self.current_learning_iteration >= final
