<h1 align="center">drague</h1>

<div align="center">
  <img src="./docs/img/demo.gif" alt="Render Demo" width="600" />
</div>

<div align="center">

**League training vs self-play vs PFSP for multi-drone tracking teams with Crazyflow**

[![Python](https://img.shields.io/badge/python-3.11%2B-blue)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-Apache--2.0-green)](https://www.apache.org/licenses/LICENSE-2.0)

</div>

## Overview

**Research question.** Does league training with dedicated exploiter agents make multi-drone tracking teams less exploitable, and better at generalizing, than plain self-play or PFSP at the same compute?


We compare three training methods (self-play, PFSP, league) on a pursuit-evasion game
simulated with Crazyflow (JAX), trained with MAPPO on Empire AI. Teams are evaluated by exploitability (win rate of a fresh exploiter), cross-play Elo, and held-out opponents.


## Repository structure
```
src/drague/   environment, physics backends, MAPPO, PFSP pool, evaluation
scripts/      training, evaluation, rendering entry points
cluster/      Slurm job scripts for Empire AI
tests/        pytest suite
data/         paper runs: checkpoints, metrics, eval JSONs, cross-play matrices
results/      output of new runs (created when you train; gitignored)
docs/         game spec and logging format
```

## Setup

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --extra dev                # laptop (CPU JAX; works on macOS)
uv sync --extra gpu --extra dev    # Linux + CUDA 12 (Empire AI)
uv run pytest -q                   # all tests should pass
```

## Running experiments

The training, exploitability and cross-play scripts take `--backend` and `--device`, so the same code runs on a laptop or a cluster.

**Parameters used in our experiment:** Crazyflow backend, CPU, 3 pursuers, 5 seeds, 128 parallel worlds, 20M env steps, 25% scripted evaders while the pursuer learns, no videos, with exploitability on. Self-play, PFSP and league get the same compute.

### 1. Full grid: 3 methods x 5 seeds, 20M steps

**On Empire AI** (Slurm, CPU JAX with `JAX_PLATFORMS=cpu`).

One-time setup: Login into Empire AI through SSH

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
uv sync --extra dev                  # CPU JAX
uv run pytest -q
sacctmgr show assoc user=$USER format=User,Account   # find your account
sinfo                                                # find your partition
```

Edit `PARTITION` and `ACCOUNT` in `cluster/train.sbatch` (or pass `--partition` and `--account` to `sbatch`).

Run to start training:

```bash
BACKEND=crazyflow sbatch --array=0-14 --time=08:00:00 cluster/train.sbatch
```
The defaults in `cluster/train.sbatch` already match everything else (`BUDGET=20000000`, `WORLDS=128`,
`SCRIPTED=0.25`, `EXPLOIT=1`, `VIDEO=none`, `PURSUERS=3`, `SEEDS=5`). Results go to
`results/slurm_<jobid>/<method>_p3_s<seed>/<timestamp>_<method>_p3_s<seed>/`.

**On a laptop**:

```bash
uv sync --extra dev
PARALLEL=3 caffeinate -i bash scripts/run_grid_local.sh # 3 methods x 5 seeds, 20M steps, crazyflow
```

Results go to `results/local/`. `caffeinate -i` keeps a Mac awake during the run; it only exists on macOS, so drop it on Linux.

### 2. Extra compute: 40M steps

```bash
# cluster (Empire AI)
METHODS=league BUDGET=40000000 BACKEND=crazyflow sbatch --array=0-4 --time=16:00:00 cluster/train.sbatch
# laptop:
METHODS=league BUDGET=40000000 bash scripts/run_grid_local.sh
```

### 3. Exploitability and held-out scores

These are produced at the end of each training run when `--exploitability` is on (the default in both launch scripts). A fresh exploiter is trained against the frozen pursuers, scored at 16 checkpoints with 256 episodes each.

Results are in `<run>/eval/`:
- `000000000.json`, `000000001.json`: held-out idle and flee evaluations
- `000000002.json`: exploiter win rate, AUC and steps-to-exploit, with the 16-point curve

To re-measure saved runs with a different exploiter budget:
```bash
uv run python scripts/exploitability.py --runs results/slurm_<jobid>/*/2026-* \
  --backend crazyflow --budget 2000000 --worlds 128 --episodes 256 --checkpoints 16
```
`--budget 2000000` matches the 20M runs. Use `--budget 4000000` for the 40M runs.

### 4. Cross-play and Elo

Collect the 15 runs (methods in alphabetical order: league, PFSP, self-play) and play every pursuer
against every evader:
```bash
uv run python scripts/eval_matrix.py \
  --runs results/slurm_<jobid>/*/2026-* \
  --backend crazyflow --episodes 256 --worlds 8 \
  --out results/slurm_<jobid>/cross_play.json
```

`cross_play.json` holds the 15x15 pursuer win-rate and tracked-fraction matrices and the Bradley-Terry
`pursuer_elo` and `evader_elo` lists, in the order the runs were passed. Pass `--out` to put the file next to the other results; without it the file is written inside the first run's cell folder.


### 5. Rendering a matchup

```bash
uv run python scripts/render_crazyflow.py \
  --pursuer-run results/slurm_<jobid>/pfsp_p3_s3/2026-* \
  --evader-run  results/slurm_<jobid>/pfsp_p3_s3/2026-* \
  --mode video
```

Use the timestamped folder that contains `checkpoints/`. `--mode view` opens an interactive MuJoCo window instead of writing an mp4 to `results/renders/`.

## Conventions
- Drone index `0..P-1` = pursuers, index `P` = evader.
- Everything is batched over a leading world axis `W`.
- Game numbers only live in `GameConfig`. Experiments differ by config, not by code edits.
- Count compute as **env steps = worlds × policy steps** (one policy step = 50 ms = 25 Crazyflow physics ticks), including exploiter training.

## Data
The runs behind our paper's numbers are in the `data/` folder:

- `data/slurm_264049_20M`: the 20M-step grid (3 methods x 5 seeds), plus its `cross_play.json`
- `data/slurm_270169_40M`: the 40M-step league runs

Each run folder contains the model checkpoints, training metrics and evaluation results. Training videos are not included.

Because the checkpoints are included, you can re-run the evaluation and rendering steps (3 to 5 above) on these runs without retraining. Use the same commands, with `data/slurm_264049_20M` (or `data/slurm_270169_40M`) in place of `results/slurm_<jobid>` in `--runs`, `--pursuer-run` and `--evader-run`. Change the cross-play `--out` to a path under `results/` (for example `--out results/cross_play_replay.json`), otherwise it overwrites the paper's `cross_play.json`. `scripts/exploitability.py` writes into each run's `eval/` folder, so run it on a copy of the run folders.

## Limitations
- One team size, one environment, 5 seeds per method.
- Exploiter budgets are fixed; results may not hold for stronger exploiters.

## License and acknowledgments
Code is licensed under [Apache-2.0](LICENSE). Third-party libraries (Crazyflow, JAX,
MuJoCo) are listed in [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md). Compute provided by Empire AI.