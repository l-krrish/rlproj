# rlproj: PPO from scratch in PyTorch

A small, readable implementation of Proximal Policy Optimization (PPO). It is developed locally on CPU and trained on the **tiramisu** GPU (UW CS Club) with Slurm.

| Day | Focus | Status |
|-----|-------|--------|
| **1** | Core PPO, solve CartPole on local CPU | 🚧 in progress |
| 2 | LunarLander, continuous control, Atari, GPU speed | planned |
| 3 | Slurm on tiramisu, multi-seed sweeps, results | planned |

---

## Day 1: core PPO on CartPole

### Goal
Get a correct, minimal PPO that **solves `CartPole-v1`** (mean episodic return ≥ 475 over the last 20 episodes) in **under 5 minutes on a laptop CPU**, using only config changes, with no edits to the algorithm code.

All later days build on this. If PPO is subtly wrong here, every result after it is suspect. So Day 1 is about correctness and good diagnostics, not speed.

### Project layout (end of Day 1)

```
rlproj/
├── README.md
├── pyproject.toml          # deps: torch, gymnasium, pyyaml, tensorboard
├── configs/
│   └── cartpole.yaml
├── rlproj/
│   ├── __init__.py
│   ├── config.py           # dataclass config + YAML load + CLI overrides
│   ├── envs.py             # make_env(), vector env, episode stats wrapper
│   ├── agent.py            # actor-critic network (discrete + continuous heads)
│   ├── buffer.py           # rollout storage + GAE
│   ├── ppo.py              # PPO update (losses, minibatching, metrics)
│   └── utils.py            # seeding, device pick, logger, checkpoint I/O
├── train.py                # entry point: python train.py --config configs/cartpole.yaml
├── evaluate.py             # load checkpoint, run N episodes, report return
└── runs/                   # TensorBoard logs + checkpoints (gitignored)
```

### Tasks

**1. Setup**
- [ ] `pyproject.toml` with `torch`, `gymnasium[box2d]>=1.0`, `pyyaml`, `tensorboard`
- [ ] `uv venv && uv pip install -e .` works on CPU
- [ ] `.gitignore` for `runs/`, `__pycache__/`, `.venv/`

**2. Config (`config.py`)**
- [ ] One `Config` dataclass holding every hyperparameter
- [ ] Load from YAML, then apply `--key value` CLI overrides (e.g. `--seed 3 --lr 1e-3`)
- [ ] Save the resolved config into the run directory, so every run can be reproduced

**3. Environments (`envs.py`)**
- [ ] `make_env(env_id, seed, idx)` returns a thunk; wraps with `RecordEpisodeStatistics`
- [ ] `gym.vector.SyncVectorEnv` with `num_envs` copies, each seeded `seed + idx`
- [ ] Optional observation/reward normalization (off for CartPole, needed on Day 2)

**4. Agent (`agent.py`)**
- [ ] Separate actor and critic MLPs (2×64, tanh), orthogonal init (`√2` hidden, `0.01` policy head, `1.0` value head)
- [ ] `get_value(obs)` and `get_action_and_value(obs, action=None)` → action, log-prob, entropy, value
- [ ] Discrete head (`Categorical`) now; leave a hook for the continuous head (`Normal` + learned log-std) for Day 2

**5. Rollout + GAE (`buffer.py`)**
- [ ] Preallocated tensors `[num_steps, num_envs, ...]` on the training device
- [ ] GAE(γ, λ) with correct bootstrapping from the value of the next observation
- [ ] Handle `terminated` vs `truncated` correctly: only stop bootstrapping on true termination (Gymnasium ≥ 1.0 semantics)

**6. PPO update (`ppo.py`)**
- [ ] Flatten the batch, shuffle, run `update_epochs` × `num_minibatches`
- [ ] Per-minibatch advantage normalization
- [ ] Clipped surrogate policy loss, clipped value loss, entropy bonus
- [ ] Global gradient-norm clipping, Adam with `eps=1e-5`, linear LR annealing
- [ ] Return metrics: `policy_loss`, `value_loss`, `entropy`, `approx_kl`, `clipfrac`, `explained_variance`

**7. Training loop + logging (`train.py`, `utils.py`)**
- [ ] Seed `random`, `numpy`, `torch`; optional `torch.backends.cudnn.deterministic`
- [ ] Auto-select device: `cuda` if available, else `cpu` (override with `--device`)
- [ ] TensorBoard: episodic return/length, all PPO metrics, LR, steps per second (SPS)
- [ ] Checkpoint every N updates and at the end (model + optimizer + step + config)
- [ ] `--resume path/to/ckpt.pt` works. This matters on Day 3, because Slurm can preempt and requeue jobs.

**8. Evaluation (`evaluate.py`)**
- [ ] Load a checkpoint, run deterministic (argmax) episodes, print mean ± std return
- [ ] Optional `--render` for a quick visual check

### CartPole config (`configs/cartpole.yaml`)

These are well-known working defaults. Change them only once the baseline is solved.

```yaml
env_id: CartPole-v1
seed: 1
total_timesteps: 500000
num_envs: 4
num_steps: 128          # rollout length per env → batch = 512
num_minibatches: 4      # minibatch = 128
update_epochs: 4
lr: 2.5e-4
anneal_lr: true
gamma: 0.99
gae_lambda: 0.95
clip_coef: 0.2
clip_vloss: true
ent_coef: 0.01
vf_coef: 0.5
max_grad_norm: 0.5
norm_adv: true
device: auto
```

### How to run

```bash
uv venv && source .venv/bin/activate && uv pip install -e .
```
```bash
python train.py --config configs/cartpole.yaml
```
```bash
tensorboard --logdir runs
```
```bash
python evaluate.py --checkpoint runs/<run_name>/final.pt --episodes 20
```

### Definition of done (Day 1)

- [ ] CartPole reaches mean return ≥ 475 with **at least 3 of 3 seeds** (`--seed 1/2/3`)
- [ ] Healthy diagnostics during training:
  - `approx_kl` mostly **< 0.02**
  - `clipfrac` roughly **0.05–0.2** (not 0, not near 1)
  - `explained_variance` climbs toward **> 0.8**
  - `entropy` decreases gradually and does not collapse to 0 early
- [ ] Same seed + CPU gives the same learning curve when run twice
- [ ] Resume from a mid-run checkpoint continues the curve smoothly
- [ ] `evaluate.py` on the final checkpoint scores ≥ 475

### Common PPO bugs to check if CartPole won't learn

1. **Bootstrapping through `truncated`.** Treating time-limit truncation as termination caps the return around 200–500 and makes training noisy.
2. **Advantage/return mix-up.** The value target should be `returns = advantages + values`, computed *before* advantage normalization.
3. **Stale log-probs.** The `old_logprob` must come from the rollout, not be recomputed after the update.
4. **Shape broadcasting.** For example, `[N]` vs `[N,1]` in value loss silently produces an N×N matrix.
5. **LR annealing to exactly 0** too early, or an annealing step computed per minibatch instead of per update.
6. **Missing `.detach()`/`no_grad`** during rollout, causing memory growth and slowdowns.

---

## Up next

- **Day 2.** Obs/reward normalization, continuous actions (Gaussian head), LunarLander ≥ 200, HalfCheetah or BipedalWalker, an optional Atari CNN, then `torch.compile`, AMP and SPS tuning on GPU.
- **Day 3.** `slurm/train.sbatch` + `slurm/sweep.sbatch` (array jobs over seeds), `scripts/sync.sh` (rsync to/from tiramisu), checkpoint/requeue handling, multi-seed plots.
  - **Needed from tiramisu first:** GPU model (`nvidia-smi`), partitions/time limits (`sinfo`), account/QOS (`sacctmgr`), Python/module setup, and whether compute nodes have internet.
