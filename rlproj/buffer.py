"""Rollout storage and Generalized Advantage Estimation."""

from __future__ import annotations

import torch


class RolloutBuffer:
    """Preallocated [num_steps, num_envs, ...] tensors on the training device.

    `dones[t]` is 1 if obs[t] is the first observation of a new episode (the previous
    step ended the episode by termination *or* truncation). GAE never chains across
    that boundary. Truncation is handled by the trainer, which adds
    gamma * V(final_obs) to the reward of the truncated step, so cutting the chain
    there doesn't drop the value of the unfinished episode.
    """

    def __init__(self, num_steps: int, num_envs: int, obs_shape: tuple, act_shape: tuple,
                 device: torch.device) -> None:
        self.num_steps = num_steps
        self.num_envs = num_envs
        self.device = device
        shape = (num_steps, num_envs)
        self.obs = torch.zeros(shape + tuple(obs_shape), device=device)
        self.actions = torch.zeros(shape + tuple(act_shape), device=device)
        self.logprobs = torch.zeros(shape, device=device)
        self.rewards = torch.zeros(shape, device=device)
        self.dones = torch.zeros(shape, device=device)
        self.values = torch.zeros(shape, device=device)

    def add(self, step: int, obs, action, logprob, reward, done, value) -> None:
        self.obs[step] = obs
        self.actions[step] = action
        self.logprobs[step] = logprob
        self.rewards[step] = reward
        self.dones[step] = done
        self.values[step] = value

    @torch.no_grad()
    def compute_gae(self, next_value: torch.Tensor, next_done: torch.Tensor,
                    gamma: float, gae_lambda: float) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (advantages, returns).

        returns = advantages + values (computed before any advantage normalization).
        """
        advantages = torch.zeros_like(self.rewards)
        lastgaelam = torch.zeros(self.num_envs, device=self.device)
        for t in reversed(range(self.num_steps)):
            if t == self.num_steps - 1:
                nextnonterminal = 1.0 - next_done
                nextvalues = next_value
            else:
                nextnonterminal = 1.0 - self.dones[t + 1]
                nextvalues = self.values[t + 1]
            delta = self.rewards[t] + gamma * nextvalues * nextnonterminal - self.values[t]
            lastgaelam = delta + gamma * gae_lambda * nextnonterminal * lastgaelam
            advantages[t] = lastgaelam
        returns = advantages + self.values
        return advantages, returns

    def flatten(self, advantages: torch.Tensor, returns: torch.Tensor) -> dict[str, torch.Tensor]:
        """Flatten [steps, envs] -> [batch] for minibatching."""
        n = self.num_steps * self.num_envs
        return {
            "obs": self.obs.reshape(n, *self.obs.shape[2:]),
            "actions": self.actions.reshape(n, *self.actions.shape[2:]),
            "logprobs": self.logprobs.reshape(n),
            "advantages": advantages.reshape(n),
            "returns": returns.reshape(n),
            "values": self.values.reshape(n),
        }
