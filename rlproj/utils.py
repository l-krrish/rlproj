"""Seeding, device selection, logging, checkpoints."""

from __future__ import annotations

from pathlib import Path

import torch


def set_seed(seed: int, torch_deterministic: bool = True) -> None:
    """Seed random, numpy and torch."""
    raise NotImplementedError("TODO(day1)")


def get_device(device: str = "auto") -> torch.device:
    """'auto' -> cuda if available, else cpu."""
    raise NotImplementedError("TODO(day1)")


def make_run_dir(base: str, exp_name: str, env_id: str, seed: int) -> Path:
    """Create runs/<env>__<exp>__<seed>__<timestamp>/."""
    raise NotImplementedError("TODO(day1)")


def save_checkpoint(path: str | Path, agent, optimizer, global_step: int, update: int, cfg) -> None:
    raise NotImplementedError("TODO(day1)")


def load_checkpoint(path: str | Path, agent, optimizer=None, device=None) -> dict:
    """Restore weights (and optimizer if given). Returns the checkpoint dict."""
    raise NotImplementedError("TODO(day1)")
