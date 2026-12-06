"""Environment construction.

Vector envs use Gymnasium's SAME_STEP autoreset: when a sub-env finishes, `step()`
returns the first observation of the next episode, and the true last observation is
in `info["final_obs"]`. That lets the trainer bootstrap V(final_obs) on time-limit
truncation, and it means no transition in the buffer is a fake "reset" step.
"""

from __future__ import annotations

from typing import Callable

import gymnasium as gym


def make_env(env_id: str, seed: int, idx: int, render_mode: str | None = None) -> Callable[[], gym.Env]:
    """Return a thunk that builds one env. Sub-env `idx` is seeded `seed + idx` at first reset."""

    def thunk() -> gym.Env:
        env = gym.make(env_id, render_mode=render_mode)
        env.action_space.seed(seed + idx)
        return env

    return thunk


def make_vector_env(env_id: str, num_envs: int, seed: int) -> gym.vector.VectorEnv:
    """SyncVectorEnv of `num_envs` copies with episode statistics.

    Day 2: optional obs/reward normalization and AsyncVectorEnv.
    """
    envs = gym.vector.SyncVectorEnv(
        [make_env(env_id, seed, i) for i in range(num_envs)],
        autoreset_mode=gym.vector.AutoresetMode.SAME_STEP,
    )
    envs = gym.wrappers.vector.RecordEpisodeStatistics(envs)
    return envs
