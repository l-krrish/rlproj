"""PPO update step."""

from __future__ import annotations

import torch

from .agent import Agent
from .config import Config


def ppo_update(agent: Agent, optimizer: torch.optim.Optimizer, batch: dict[str, torch.Tensor],
               cfg: Config) -> dict[str, float]:
    """Run update_epochs x num_minibatches of PPO on one rollout batch.

    Clipped surrogate loss, (optionally clipped) value loss, entropy bonus,
    per-minibatch advantage normalization, global grad-norm clipping.

    Returns metrics: policy_loss, value_loss, entropy, approx_kl, clipfrac,
    explained_variance.
    """
    raise NotImplementedError("TODO(day1)")
