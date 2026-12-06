"""Evaluate a trained checkpoint.

    python evaluate.py --checkpoint runs/<run>/final.pt --episodes 20 [--render] [--stochastic]
"""

from __future__ import annotations

import argparse

import gymnasium as gym
import numpy as np
import torch

from rlproj.agent import Agent
from rlproj.utils import get_device, load_checkpoint


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--seed", type=int, default=12345, help="eval seed (differs from training seeds)")
    p.add_argument("--render", action="store_true", help="open a window and watch the agent")
    p.add_argument("--stochastic", action="store_true", help="sample actions instead of argmax")
    p.add_argument("--device", default="cpu")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = get_device(args.device)
    cfg = torch.load(args.checkpoint, map_location="cpu", weights_only=False)["config"]

    env = gym.make(cfg["env_id"], render_mode="human" if args.render else None)
    agent = Agent(env.observation_space, env.action_space).to(device)
    load_checkpoint(args.checkpoint, agent, device=device)
    agent.eval()

    returns, lengths = [], []
    for ep in range(args.episodes):
        obs, _ = env.reset(seed=args.seed + ep)
        done, ep_ret, ep_len = False, 0.0, 0
        while not done:
            obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
            action = agent.act(obs_t, deterministic=not args.stochastic).item()
            obs, reward, terminated, truncated, _ = env.step(action)
            ep_ret += float(reward)
            ep_len += 1
            done = terminated or truncated
        returns.append(ep_ret)
        lengths.append(ep_len)
    env.close()

    mode = "stochastic" if args.stochastic else "deterministic"
    print(f"{cfg['env_id']}  {args.episodes} episodes ({mode})")
    print(f"return: {np.mean(returns):.1f} +/- {np.std(returns):.1f}  (min {np.min(returns):.1f}, max {np.max(returns):.1f})")
    print(f"length: {np.mean(lengths):.1f}")


if __name__ == "__main__":
    main()
