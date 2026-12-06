"""Run configuration: one dataclass, loaded from YAML, overridable from the CLI."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class Config:
    # experiment
    env_id: str = "CartPole-v1"
    seed: int = 1
    exp_name: str = "ppo"
    run_dir: str = "runs"
    device: str = "auto"  # "auto" | "cpu" | "cuda"
    torch_deterministic: bool = True
    torch_threads: int = 1  # tiny MLPs run much faster single-threaded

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
    # Clip actor and critic gradients separately. With one global clip, the much larger
    # value-loss gradient eats the whole norm budget and shrinks policy updates ~10-100x.
    separate_grad_clip: bool = True

    # PPO / GAE
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    clip_vloss: bool = True
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    norm_adv: bool = True
    target_kl: float | None = None

    # logging / checkpointing
    log_every_updates: int = 10
    save_every_updates: int = 50
    window: int = 20  # episodes averaged for the reported return

    # derived (filled in by finalize())
    batch_size: int = field(init=False, default=0)
    minibatch_size: int = field(init=False, default=0)
    num_updates: int = field(init=False, default=0)

    def finalize(self) -> "Config":
        """Compute derived fields. Call after all overrides are applied."""
        self.batch_size = self.num_envs * self.num_steps
        if self.batch_size % self.num_minibatches:
            raise ValueError(
                f"batch_size {self.batch_size} not divisible by num_minibatches {self.num_minibatches}"
            )
        self.minibatch_size = self.batch_size // self.num_minibatches
        self.num_updates = self.total_timesteps // self.batch_size
        if self.num_updates < 1:
            raise ValueError("total_timesteps is smaller than one batch")
        return self

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


_DERIVED = {"batch_size", "minibatch_size", "num_updates"}


def _cast(name: str, type_str: str, value: Any) -> Any:
    """Cast a YAML/CLI value to the dataclass field's declared type."""
    if isinstance(value, str) and value.lower() in {"none", "null", "~"} and "None" in type_str:
        return None
    if value is None:
        if "None" in type_str:
            return None
        raise ValueError(f"{name} cannot be None")
    base = type_str.replace("| None", "").strip()
    if base == "bool":
        if isinstance(value, bool):
            return value
        s = str(value).lower()
        if s in {"true", "1", "yes", "y", "on"}:
            return True
        if s in {"false", "0", "no", "n", "off"}:
            return False
        raise ValueError(f"{name}: cannot parse {value!r} as bool")
    if base == "int":
        return int(float(value)) if isinstance(value, str) else int(value)
    if base == "float":
        return float(value)
    return str(value)


def _parse_overrides(overrides: list[str]) -> dict[str, str]:
    """['--seed', '3', '--lr=1e-3'] -> {'seed': '3', 'lr': '1e-3'}"""
    out: dict[str, str] = {}
    i = 0
    while i < len(overrides):
        tok = overrides[i]
        if not tok.startswith("--"):
            raise ValueError(f"unexpected argument {tok!r}; overrides look like --key value")
        key = tok[2:].replace("-", "_")
        if "=" in key:
            key, val = key.split("=", 1)
            i += 1
        else:
            if i + 1 >= len(overrides):
                raise ValueError(f"missing value for --{key}")
            val = overrides[i + 1]
            i += 2
        out[key] = val
    return out


def config_from_dict(data: dict[str, Any], overrides: list[str] | None = None) -> Config:
    types = {f.name: str(f.type) for f in dataclasses.fields(Config) if f.name not in _DERIVED}
    merged = {k: v for k, v in data.items() if k not in _DERIVED}
    merged.update(_parse_overrides(overrides or []))
    unknown = set(merged) - set(types)
    if unknown:
        raise ValueError(f"unknown config keys: {sorted(unknown)}")
    return Config(**{k: _cast(k, types[k], v) for k, v in merged.items()})


def load_config(path: str | Path, overrides: list[str] | None = None) -> Config:
    """Load YAML into Config, then apply `--key value` overrides (type-cast to field types)."""
    with open(path) as f:
        data = yaml.safe_load(f) or {}
    return config_from_dict(data, overrides)


def save_config(cfg: Config, path: str | Path) -> None:
    """Write the fully resolved config to YAML so the run is reproducible."""
    with open(path, "w") as f:
        yaml.safe_dump(cfg.to_dict(), f, sort_keys=False)
