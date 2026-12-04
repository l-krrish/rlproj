"""Environment construction."""

from __future__ import annotations

from typing import Callable

import gymnasium as gym


def make_env(env_id: str, seed: int, idx: int) -> Callable[[], gym.Env]:
    """Return a thunk that builds one env wrapped with RecordEpisodeStatistics.

    Each sub-env gets seed `seed + idx`.
    """
    raise NotImplementedError("TODO(day1)")


def make_vector_env(env_id: str, num_envs: int, seed: int) -> gym.vector.VectorEnv:
    """SyncVectorEnv of `num_envs` copies. (Day 2: optional obs/reward normalization.)"""
    raise NotImplementedError("TODO(day1)")
