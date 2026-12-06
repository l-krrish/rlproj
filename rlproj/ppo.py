"""PPO update step."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from .agent import Agent
from .config import Config


def explained_variance(y_pred: torch.Tensor, y_true: torch.Tensor) -> float:
    """1 - Var[y - y_pred] / Var[y]. 1 is perfect, 0 is no better than a constant, <0 is worse."""
    var_y = torch.var(y_true)
    if var_y == 0:
        return float("nan")
    return float(1 - torch.var(y_true - y_pred) / var_y)


def ppo_update(agent: Agent, optimizer: torch.optim.Optimizer, batch: dict[str, torch.Tensor],
               cfg: Config) -> dict[str, float]:
    """Run update_epochs x num_minibatches of PPO on one rollout batch.

    Clipped surrogate loss, (optionally clipped) value loss, entropy bonus,
    per-minibatch advantage normalization, grad-norm clipping (per network by default).

    Returns metrics: policy_loss, value_loss, entropy, approx_kl, old_approx_kl,
    clipfrac, explained_variance, epochs (actually run, < update_epochs if
    target_kl stopped early).
    """
    b_obs, b_actions = batch["obs"], batch["actions"]
    b_logprobs, b_advantages = batch["logprobs"], batch["advantages"]
    b_returns, b_values = batch["returns"], batch["values"]
    batch_size = b_obs.shape[0]
    device = b_obs.device

    clipfracs: list[float] = []
    pg_loss = v_loss = entropy_loss = approx_kl = old_approx_kl = torch.zeros((), device=device)
    epochs_run = 0

    for epoch in range(cfg.update_epochs):
        epochs_run = epoch + 1
        perm = torch.randperm(batch_size, device=device)
        for start in range(0, batch_size, cfg.minibatch_size):
            mb = perm[start:start + cfg.minibatch_size]

            _, newlogprob, entropy, newvalue = agent.get_action_and_value(b_obs[mb], b_actions[mb].long())
            logratio = newlogprob - b_logprobs[mb]
            ratio = logratio.exp()

            with torch.no_grad():
                # http://joschu.net/blog/kl-approx.html
                old_approx_kl = (-logratio).mean()
                approx_kl = ((ratio - 1) - logratio).mean()
                clipfracs.append(((ratio - 1.0).abs() > cfg.clip_coef).float().mean().item())

            mb_adv = b_advantages[mb]
            if cfg.norm_adv:
                mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

            # policy loss (pessimistic of the clipped / unclipped surrogate)
            pg_loss1 = -mb_adv * ratio
            pg_loss2 = -mb_adv * torch.clamp(ratio, 1 - cfg.clip_coef, 1 + cfg.clip_coef)
            pg_loss = torch.max(pg_loss1, pg_loss2).mean()

            # value loss
            if cfg.clip_vloss:
                v_unclipped = (newvalue - b_returns[mb]) ** 2
                v_clipped = b_values[mb] + torch.clamp(newvalue - b_values[mb], -cfg.clip_coef, cfg.clip_coef)
                v_clipped = (v_clipped - b_returns[mb]) ** 2
                v_loss = 0.5 * torch.max(v_unclipped, v_clipped).mean()
            else:
                v_loss = 0.5 * ((newvalue - b_returns[mb]) ** 2).mean()

            entropy_loss = entropy.mean()
            loss = pg_loss - cfg.ent_coef * entropy_loss + cfg.vf_coef * v_loss

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if cfg.separate_grad_clip:
                nn.utils.clip_grad_norm_(agent.actor.parameters(), cfg.max_grad_norm)
                nn.utils.clip_grad_norm_(agent.critic.parameters(), cfg.max_grad_norm)
            else:
                nn.utils.clip_grad_norm_(agent.parameters(), cfg.max_grad_norm)
            optimizer.step()

        if cfg.target_kl is not None and approx_kl > cfg.target_kl:
            break

    return {
        "policy_loss": pg_loss.item(),
        "value_loss": v_loss.item(),
        "entropy": entropy_loss.item(),
        "approx_kl": approx_kl.item(),
        "old_approx_kl": old_approx_kl.item(),
        "clipfrac": float(np.mean(clipfracs)),
        "explained_variance": explained_variance(b_values, b_returns),
        "epochs": float(epochs_run),
    }
