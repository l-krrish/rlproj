"""Train PPO.

    python train.py --config configs/cartpole.yaml [--seed 2 --lr 1e-3 ...]
"""

from __future__ import annotations

import argparse


def parse_args() -> tuple[argparse.Namespace, list[str]]:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True, help="path to YAML config")
    return p.parse_known_args()  # unknown --key value pairs become config overrides


def main() -> None:
    args, overrides = parse_args()
    # TODO(day1):
    #   cfg = load_config(args.config, overrides).finalize()
    #   set_seed, get_device, make_run_dir, save_config, SummaryWriter
    #   envs = make_vector_env(...); agent = Agent(envs); optimizer = Adam(eps=1e-5)
    #   optional resume from checkpoint
    #   for update in range(num_updates):
    #       anneal lr
    #       collect num_steps of rollout into RolloutBuffer (no_grad)
    #       compute GAE, flatten, ppo_update, log metrics + SPS
    #       periodic checkpoint
    #   final checkpoint, close envs/writer
    raise NotImplementedError("TODO(day1)")


if __name__ == "__main__":
    main()
