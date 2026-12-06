# rlproj: PPO from scratch in PyTorch

A small, readable implementation of Proximal Policy Optimization (PPO). It is developed locally on CPU and trained on the **tiramisu** GPU (UW CS Club) with Slurm.

| Day | Focus | Status |
|-----|-------|--------|
| **1** | Core PPO, solve CartPole on local CPU | ✅ done |
| 2 | LunarLander, continuous control, Atari, GPU speed | planned |
| 3 | Slurm on tiramisu, multi-seed sweeps, results | planned |

---

## Day 1: core PPO on CartPole

### Goal
Get a correct, minimal PPO that **solves `CartPole-v1`** (mean episodic return ≥ 475 over the last 20 episodes) in **under 5 minutes on a laptop CPU**, using only config changes, with no edits to the algorithm code.

All later days build on this. If PPO is subtly wrong here, every result after it is suspect. So Day 1 is about correctness and good diagnostics, not speed.

### Results

Measured on a laptop CPU (12 cores, one run per core, `torch_threads: 1`):

| Check | Result |
|-------|--------|
| CartPole solved, seeds 1/2/3 | ✅ mean return 500 on all 3, in about 2.5 min each (~3,500 steps/s) |
| `evaluate.py`, deterministic, 20 episodes | ✅ 500.0 ± 0.0 on 5 of 5 trained agents |
| Same seed twice gives the same run | ✅ identical return, value-loss and KL curves (359 episodes) |
| Kill with `-9` at update 100, then `--resume` | ✅ continues at step 51,200, return keeps climbing (194 → 350) |

**Two fixes found while testing:**

1. **`torch_threads: 1`.** PyTorch defaults to one thread per core, and for 64-unit MLPs that thread overhead made training **~6× slower** (800 vs 5,400 steps/s).
2. **`separate_grad_clip: true`.** The usual PPO recipe clips the gradient norm of the whole agent at 0.5. Here the value-loss gradient was ~30× larger than the policy gradient (7.4 vs 0.23 at init), so the shared clip shrank policy updates to a few percent of their intended size. Clipping actor and critic separately fixed it. Ablation, 5 seeds each (11–15):

   | Grad clipping | Steps to reach 475 (mean) | Mean return over whole run |
   |---|---|---|
   | joint (standard) | 161k | 424 ± 6 |
   | **separate (default)** | **94k** | **443 ± 4** |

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
│   └── utils.py            # seeding, device pick, run dirs, checkpoint I/O
├── train.py                # entry point: python train.py --config configs/cartpole.yaml
├── evaluate.py             # load checkpoint, run N episodes, report return
└── runs/                   # per run: config.yaml, TensorBoard events, checkpoint.pt,
                            # final.pt, summary.json (gitignored)
```

### Tasks

**1. Setup**
- [x] `pyproject.toml` with `torch`, `gymnasium[box2d]>=1.0`, `pyyaml`, `tensorboard`
- [x] `uv venv && uv pip install -e .` works on CPU
- [x] `.gitignore` for `runs/`, `__pycache__/`, `.venv/`

**2. Config (`config.py`)**
- [x] One `Config` dataclass holding every hyperparameter
- [x] Load from YAML, then apply `--key value` CLI overrides (e.g. `--seed 3 --lr 1e-3`)
- [x] Save the resolved config into the run directory, so every run can be reproduced

**3. Environments (`envs.py`)**
- [x] `make_env(env_id, seed, idx)` returns a thunk; wraps with `RecordEpisodeStatistics`
- [x] `gym.vector.SyncVectorEnv` with `num_envs` copies, each seeded `seed + idx`, SAME_STEP autoreset so `final_obs` is available for truncation bootstrapping
- [ ] Optional observation/reward normalization (moved to Day 2; CartPole doesn't need it)

**4. Agent (`agent.py`)**
- [x] Separate actor and critic MLPs (2×64, tanh), orthogonal init (`√2` hidden, `0.01` policy head, `1.0` value head)
- [x] `get_value(obs)` and `get_action_and_value(obs, action=None)` → action, log-prob, entropy, value
- [x] Discrete head (`Categorical`) now; leave a hook for the continuous head (`Normal` + learned log-std) for Day 2

**5. Rollout + GAE (`buffer.py`)**
- [x] Preallocated tensors `[num_steps, num_envs, ...]` on the training device
- [x] GAE(γ, λ) with correct bootstrapping from the value of the next observation
- [x] Handle `terminated` vs `truncated` correctly: only stop bootstrapping on true termination (Gymnasium ≥ 1.0 semantics)

**6. PPO update (`ppo.py`)**
- [x] Flatten the batch, shuffle, run `update_epochs` × `num_minibatches`
- [x] Per-minibatch advantage normalization
- [x] Clipped surrogate policy loss, clipped value loss, entropy bonus
- [x] Gradient-norm clipping (per network, see Results), Adam with `eps=1e-5`, linear LR annealing
- [x] Return metrics: `policy_loss`, `value_loss`, `entropy`, `approx_kl`, `clipfrac`, `explained_variance`

**7. Training loop + logging (`train.py`, `utils.py`)**
- [x] Seed `random`, `numpy`, `torch`; optional `torch.backends.cudnn.deterministic`
- [x] Auto-select device: `cuda` if available, else `cpu` (override with `--device`)
- [x] TensorBoard: episodic return/length, all PPO metrics, LR, steps per second (SPS)
- [x] Checkpoint every N updates and at the end (model + optimizer + step + config)
- [x] `--resume path/to/ckpt.pt` works. This matters on Day 3, because Slurm can preempt and requeue jobs.

**8. Evaluation (`evaluate.py`)**
- [x] Load a checkpoint, run deterministic (argmax) episodes, print mean ± std return
- [x] Optional `--render` for a quick visual check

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
separate_grad_clip: true
norm_adv: true
device: auto
```

### How to run

```bash
uv venv --python 3.12 && source .venv/bin/activate
```
```bash
uv pip install torch --index-url https://download.pytorch.org/whl/cpu && uv pip install -e .
```

(CPU-only PyTorch is enough locally. On the GPU, install the CUDA build instead.)
```bash
python train.py --config configs/cartpole.yaml
```
Any config field can be overridden, e.g. `--seed 2 --lr 1e-3 --total_timesteps 200000`.

```bash
tensorboard --logdir runs
```
```bash
python train.py --resume runs/<run_name>/checkpoint.pt
```
```bash
python evaluate.py --checkpoint runs/<run_name>/final.pt --episodes 20
```

### Definition of done (Day 1)

- [x] CartPole reaches mean return ≥ 475 with **at least 3 of 3 seeds** (`--seed 1/2/3`)
- [x] Healthy diagnostics during training:
  - `approx_kl` stays **< 0.02** (observed up to ~0.01 early on)
  - `clipfrac` is non-zero while learning (~0.01–0.05 early on) and never near 1
  - `entropy` decreases gradually (0.69 → ~0.4) and does not collapse to 0
- [x] Same seed + CPU gives the same learning curve when run twice
- [x] Resume from a mid-run checkpoint continues the curve smoothly
- [x] `evaluate.py` on the final checkpoint scores ≥ 475

**Reading the diagnostics on CartPole.** Once the agent hits 500 every episode, the policy barely needs to change and the learning rate anneals toward 0. So late in training `approx_kl` and `clipfrac` go to ~0, which is expected. `explained_variance` is noisy and can go negative there too. Nearly every return is then the same bootstrapped ~100, so the variance it divides by is tiny. Judge EV on LunarLander (Day 2), where returns vary.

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
