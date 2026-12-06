"""Train PPO.

    python train.py --config configs/cartpole.yaml [--seed 2 --lr 1e-3 ...]
    python train.py --resume runs/<run>/checkpoint.pt [--total_timesteps 1000000 ...]

Any `--key value` not listed below overrides the matching field in rlproj/config.py.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from rlproj.agent import Agent
from rlproj.buffer import RolloutBuffer
from rlproj.config import Config, config_from_dict, load_config, save_config
from rlproj.envs import make_vector_env
from rlproj.ppo import ppo_update
from rlproj.utils import get_device, load_checkpoint, make_run_dir, save_checkpoint, set_seed


def parse_args() -> tuple[argparse.Namespace, list[str]]:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", help="path to YAML config (required unless --resume)")
    p.add_argument("--resume", help="checkpoint to continue from; logs go to the same run dir")
    args, overrides = p.parse_known_args()  # unknown --key value pairs become config overrides
    if not args.config and not args.resume:
        p.error("one of --config or --resume is required")
    return args, overrides


def to_tensor(x, device: torch.device) -> torch.Tensor:
    return torch.as_tensor(np.asarray(x), dtype=torch.float32, device=device)


def main() -> None:
    args, overrides = parse_args()

    # ---- config, run dir, resume -------------------------------------------------
    ckpt = None
    if args.resume:
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        base = load_config(args.config).to_dict() if args.config else ckpt["config"]
        cfg = config_from_dict(base, overrides).finalize()
        run_dir = Path(args.resume).parent
    else:
        cfg = load_config(args.config, overrides).finalize()
        run_dir = make_run_dir(cfg.run_dir, cfg.exp_name, cfg.env_id, cfg.seed)
    save_config(cfg, run_dir / "config.yaml")

    set_seed(cfg.seed, cfg.torch_deterministic)
    torch.set_num_threads(cfg.torch_threads)
    device = get_device(cfg.device)

    envs = make_vector_env(cfg.env_id, cfg.num_envs, cfg.seed)
    agent = Agent(envs.single_observation_space, envs.single_action_space).to(device)
    optimizer = torch.optim.Adam(agent.parameters(), lr=cfg.lr, eps=1e-5)

    global_step, start_update = 0, 1
    env_seed = cfg.seed
    if ckpt is not None:
        ckpt = load_checkpoint(args.resume, agent, optimizer, device=device, restore_rng=True)
        global_step, start_update = ckpt["global_step"], ckpt["update"] + 1
        env_seed = cfg.seed + 10_000 * ckpt["update"]  # fresh episodes; env state can't be restored
        print(f"resumed from {args.resume} at update {ckpt['update']} / step {global_step}")

    writer = SummaryWriter(str(run_dir))
    if ckpt is None:
        writer.add_text("config", "\n".join(f"- {k}: {v}" for k, v in cfg.to_dict().items()))
    print(f"run dir: {run_dir}\ndevice: {device}  |  updates: {cfg.num_updates}  |  batch: {cfg.batch_size}")

    obs_shape = envs.single_observation_space.shape
    act_shape = envs.single_action_space.shape
    buffer = RolloutBuffer(cfg.num_steps, cfg.num_envs, obs_shape, act_shape, device)

    next_obs, _ = envs.reset(seed=env_seed)
    next_obs = to_tensor(next_obs, device)
    next_done = torch.zeros(cfg.num_envs, device=device)
    recent_returns: deque[float] = deque(maxlen=cfg.window)
    recent_lengths: deque[int] = deque(maxlen=cfg.window)
    episodes = 0
    t_start, step_start = time.time(), global_step

    # ---- training loop -------------------------------------------------------------
    for update in range(start_update, cfg.num_updates + 1):
        if cfg.anneal_lr:
            frac = 1.0 - (update - 1.0) / cfg.num_updates
            optimizer.param_groups[0]["lr"] = frac * cfg.lr

        # rollout
        for step in range(cfg.num_steps):
            global_step += cfg.num_envs
            with torch.no_grad():
                action, logprob, _, value = agent.get_action_and_value(next_obs)
            obs, reward, terminated, truncated, info = envs.step(action.cpu().numpy())
            reward_t = to_tensor(reward, device)

            # Time-limit truncation is not a real ending: bootstrap the value of the
            # final observation into this step's reward, so GAE can cut the chain safely.
            trunc_only = np.flatnonzero(truncated & ~terminated)
            if trunc_only.size:
                final_obs = to_tensor(np.stack([info["final_obs"][i] for i in trunc_only]), device)
                with torch.no_grad():
                    reward_t[trunc_only] += cfg.gamma * agent.get_value(final_obs)

            buffer.add(step, next_obs, action, logprob, reward_t, next_done, value)
            next_obs = to_tensor(obs, device)
            next_done = to_tensor(terminated | truncated, device)

            if "episode" in info:
                for i in np.flatnonzero(info["_episode"]):
                    ep_r, ep_l = float(info["episode"]["r"][i]), int(info["episode"]["l"][i])
                    recent_returns.append(ep_r)
                    recent_lengths.append(ep_l)
                    episodes += 1
                    writer.add_scalar("charts/episodic_return", ep_r, global_step)
                    writer.add_scalar("charts/episodic_length", ep_l, global_step)

        # advantages + update
        with torch.no_grad():
            next_value = agent.get_value(next_obs)
        advantages, returns = buffer.compute_gae(next_value, next_done, cfg.gamma, cfg.gae_lambda)
        metrics = ppo_update(agent, optimizer, buffer.flatten(advantages, returns), cfg)

        # logging
        sps = int((global_step - step_start) / (time.time() - t_start))
        writer.add_scalar("charts/learning_rate", optimizer.param_groups[0]["lr"], global_step)
        writer.add_scalar("charts/SPS", sps, global_step)
        for k, v in metrics.items():
            writer.add_scalar(f"losses/{k}", v, global_step)
        mean_ret = float(np.mean(recent_returns)) if recent_returns else float("nan")
        if recent_returns:
            writer.add_scalar("charts/mean_return_window", mean_ret, global_step)
        if update % cfg.log_every_updates == 0 or update == cfg.num_updates:
            print(
                f"update {update:4d}/{cfg.num_updates}  step {global_step:8d}  "
                f"return {mean_ret:7.1f}  kl {metrics['approx_kl']:.4f}  "
                f"clipfrac {metrics['clipfrac']:.3f}  ev {metrics['explained_variance']:.3f}  "
                f"ent {metrics['entropy']:.3f}  sps {sps}",
                flush=True,
            )

        if update % cfg.save_every_updates == 0:
            save_checkpoint(run_dir / "checkpoint.pt", agent, optimizer, global_step, update, cfg)

    # ---- wrap up -----------------------------------------------------------------
    save_checkpoint(run_dir / "checkpoint.pt", agent, optimizer, global_step, cfg.num_updates, cfg)
    save_checkpoint(run_dir / "final.pt", agent, optimizer, global_step, cfg.num_updates, cfg)
    summary = {
        "env_id": cfg.env_id,
        "seed": cfg.seed,
        "global_step": global_step,
        "episodes": episodes,
        f"mean_return_last_{cfg.window}": mean_ret,
        "wall_time_s": round(time.time() - t_start, 1),
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary))
    envs.close()
    writer.close()


if __name__ == "__main__":
    main()
