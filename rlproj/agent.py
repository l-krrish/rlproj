"""Actor-critic network."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


def layer_init(layer: nn.Linear, std: float = np.sqrt(2), bias: float = 0.0) -> nn.Linear:
    """Orthogonal weight init + constant bias."""
    raise NotImplementedError("TODO(day1)")


class Agent(nn.Module):
    """Separate actor and critic MLPs (2x64, tanh).

    Day 1: discrete actions (Categorical).
    Day 2: continuous actions (Normal + learned log-std).
    """

    def __init__(self, envs) -> None:
        super().__init__()
        # TODO(day1): build self.critic and self.actor from envs.single_observation_space
        #             and envs.single_action_space

    def get_value(self, obs: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("TODO(day1)")

    def get_action_and_value(
        self, obs: torch.Tensor, action: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (action, log_prob, entropy, value). Samples an action if none is given."""
        raise NotImplementedError("TODO(day1)")
