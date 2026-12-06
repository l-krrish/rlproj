"""Seeding, device selection, run dirs, checkpoints."""

from __future__ import annotations

import os
import random
import time
from pathlib import Path

import numpy as np
import torch


def set_seed(seed: int, torch_deterministic: bool = True) -> None:
    """Seed random, numpy and torch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = torch_deterministic
    torch.backends.cudnn.benchmark = not torch_deterministic


def get_device(device: str = "auto") -> torch.device:
    """'auto' -> cuda if available, else cpu."""
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev = torch.device(device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("device=cuda requested but CUDA is not available")
    return dev


def make_run_dir(base: str, exp_name: str, env_id: str, seed: int) -> Path:
    """Create runs/<env>__<exp>__s<seed>__<timestamp>[__<slurm job id>]/."""
    name = f"{env_id}__{exp_name}__s{seed}__{time.strftime('%Y%m%d-%H%M%S')}"
    job = os.environ.get("SLURM_JOB_ID")
    if job:
        name += f"__j{job}"
    path = Path(base) / name
    path.mkdir(parents=True, exist_ok=False)
    return path


def save_checkpoint(path: str | Path, agent, optimizer, global_step: int, update: int, cfg) -> None:
    """Atomically write model + optimizer + progress + config + RNG states."""
    path = Path(path)
    state = {
        "agent": agent.state_dict(),
        "optimizer": optimizer.state_dict(),
        "global_step": global_step,
        "update": update,
        "config": cfg.to_dict(),
        "rng": {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        },
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)  # never leave a half-written checkpoint if the job is killed


def load_checkpoint(path: str | Path, agent, optimizer=None, device=None, restore_rng: bool = False) -> dict:
    """Restore weights (and optimizer if given). Returns the checkpoint dict."""
    ckpt = torch.load(path, map_location=device or "cpu", weights_only=False)
    agent.load_state_dict(ckpt["agent"])
    if optimizer is not None:
        optimizer.load_state_dict(ckpt["optimizer"])
    if restore_rng:
        rng = ckpt["rng"]
        random.setstate(rng["python"])
        np.random.set_state(rng["numpy"])
        torch.set_rng_state(rng["torch"].cpu())
        if rng["cuda"] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all([s.cpu() for s in rng["cuda"]])
    return ckpt
