"""Rollout storage and Generalized Advantage Estimation."""

from __future__ import annotations

import torch


class RolloutBuffer:
    """Preallocated [num_steps, num_envs, ...] tensors on the training device."""

    def __init__(self, num_steps: int, num_envs: int, obs_shape: tuple, act_shape: tuple,
                 device: torch.device) -> None:
        # TODO(day1): obs, actions, logprobs, rewards, dones, values
        self.num_steps = num_steps
        self.num_envs = num_envs
        self.device = device

    def add(self, step: int, obs, action, logprob, reward, done, value) -> None:
        raise NotImplementedError("TODO(day1)")

    def compute_gae(self, next_value: torch.Tensor, next_done: torch.Tensor,
                    gamma: float, gae_lambda: float) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (advantages, returns).

        Only true termination stops bootstrapping; truncation does not.
        returns = advantages + values (computed before advantage normalization).
        """
        raise NotImplementedError("TODO(day1)")

    def flatten(self, advantages: torch.Tensor, returns: torch.Tensor) -> dict[str, torch.Tensor]:
        """Flatten [steps, envs] -> [batch] for minibatching."""
        raise NotImplementedError("TODO(day1)")
