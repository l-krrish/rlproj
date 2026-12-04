"""Run configuration: one dataclass, loaded from YAML, overridable from the CLI."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Config:
    # experiment
    env_id: str = "CartPole-v1"
    seed: int = 1
    exp_name: str = "ppo"
    run_dir: str = "runs"
    device: str = "auto"  # "auto" | "cpu" | "cuda"
    torch_deterministic: bool = True

    # rollout
    total_timesteps: int = 500_000
    num_envs: int = 4
    num_steps: int = 128

    # optimization
    lr: float = 2.5e-4
    anneal_lr: bool = True
    num_minibatches: int = 4
    update_epochs: int = 4
    max_grad_norm: float = 0.5

    # PPO / GAE
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    clip_vloss: bool = True
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    norm_adv: bool = True
    target_kl: float | None = None

    # checkpointing
    save_every_updates: int = 50
    resume: str | None = None

    # derived (filled in by finalize())
    batch_size: int = field(init=False, default=0)
    minibatch_size: int = field(init=False, default=0)
    num_updates: int = field(init=False, default=0)

    def finalize(self) -> "Config":
        """Compute derived fields. Call after all overrides are applied."""
        raise NotImplementedError("TODO(day1): batch_size, minibatch_size, num_updates")


def load_config(path: str | Path, overrides: list[str] | None = None) -> Config:
    """Load YAML into Config, then apply `--key value` overrides (type-cast to field types)."""
    raise NotImplementedError("TODO(day1)")


def save_config(cfg: Config, path: str | Path) -> None:
    """Write the fully resolved config to YAML so the run is reproducible."""
    raise NotImplementedError("TODO(day1)")
