# drague

League training vs self-play vs prioritized fictitious self-play (PFSP) for multi-drone tracking teams,
compared at equal compute. Class research project.

**Research question.** Does league training with dedicated exploiter agents make multi-drone tracking
teams less exploitable, and better at generalizing, than plain self-play or PFSP at the same compute?
Exploitability is measured as the win rate of a fresh exploiter trained for a fixed budget against a
frozen team, alongside Elo and cross-play.

## Layout

```
src/drague/
  config.py            all game numbers (GameConfig)
  rules.py             spawn, tracking, crashes, outcome, rewards, observations (pure NumPy/JAX functions)
  env.py               TrackingEnv: batched reset/step over either physics backend
  physics/point_mass.py  simple drone model, for fast development and as a fallback
  physics/crazyflow.py   Crazyflie dynamics via Crazyflow (state control, so_rpy)
  algos/               MAPPO, policy network, PFSP opponent pool
  train.py, eval.py    training loop for one cell; cross-play and Elo
  scripted.py          hand-written pursuers/evaders: sanity checks and held-out opponents
tests/                 run on NumPy and JAX
scripts/spike_crazyflow.py   week-1 check of Crazyflow + throughput measurement
scripts/train.py             train one cell (method, team size, budget, seed)
scripts/gate.py              exploration gate: pursuers alone vs a motionless evader
scripts/eval_matrix.py       cross-play saved runs against each other
scripts/exploitability.py    fresh-exploiter win curve against saved pursuer teams
scripts/bench_train.py       training throughput per backend and world count
cluster/spike.sbatch         Empire AI (Slurm) job for the spike
cluster/bench.sbatch         Empire AI job for bench_train.py on one GPU
cluster/train.sbatch         Empire AI job array for the method x team size x seed grid
docs/game_spec.md            the game rules and the env API both of us code against
EXPERIMENTS.md               running log of what we ran and what we learned
```

Every training and eval script takes `--backend point_mass|crazyflow` (default `point_mass`) and
`--device cpu|gpu`. Checkpoints record their backend, and `eval_matrix.py` plays on it unless told otherwise.

## Setup

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --extra dev                # laptop (CPU JAX; works on macOS)
uv sync --extra gpu --extra dev    # Linux + CUDA 12 (Empire AI)
uv run pytest -q                   # all tests should pass
```

## Week-1 spike

```bash
uv run python scripts/spike_crazyflow.py            # laptop, quick
sbatch cluster/spike.sbatch                         # Empire AI, full sweep (fill in partition/account first)
```

The spike writes `results/spike_<host>_<time>.json`. Copy the key numbers into `EXPERIMENTS.md`.

## Training grid on Empire AI

The grid runs on CPU nodes. Fill in `PARTITION`/`ACCOUNT` in `cluster/train.sbatch`, run
`uv sync --extra dev` once on a login node, then from the repo root:

```bash
BUDGET=smoke SEEDS=1 sbatch --array=0-2 cluster/train.sbatch   # smoke test: one tiny run per method
sbatch cluster/train.sbatch                                    # 3 methods x P=3 x 5 seeds, 20M steps, point-mass
```

Defaults match the 2026-11-27 runs: 20M env steps, W = 128, 25% scripted evaders, exploitability on.
Since 2026-12-06 every method gives the main pursuer the same 50% of the budget and the PFSP/league pools were
reworked (EXPERIMENTS.md), so runs before that date are not directly comparable to the grid.
`BACKEND=crazyflow` and `PURSUERS="2 3 4"` switch the backend and team sizes (update `--array` to match).
Each task writes to `results/slurm_<jobid>/<method>_p<P>_s<seed>/`. The header of the script lists every option.

## Conventions

- Drone index `0..P-1` = pursuers, index `P` = evader.
- Everything is batched over a leading world axis `W`.
- Game numbers only live in `GameConfig`. Experiments differ by config, not by code edits.
- Count compute as **env steps = worlds × policy steps** (one policy step = 50 ms = 25 Crazyflow physics ticks), including exploiter training.
