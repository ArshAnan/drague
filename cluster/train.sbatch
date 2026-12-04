#!/bin/bash
# Empire AI: the method comparison grid as one Slurm job array.
#
# One array task = one paper cell = one (method, team size, seed), trained by scripts/train.py.
# The task index is decoded as  method-major, then team size, then seed:
#
#   task = (m * N_PURSUERS + p) * N_SEEDS + s
#
# so the array range must be 0 .. (#methods * #team sizes * #seeds - 1). With the defaults
# below that is 3 * 3 * 5 = 45 tasks: --array=0-44.
#
# ---------------------------------------------------------------------------------------------
# One-time setup on a login node (do NOT let 45 tasks run `uv sync` at once on shared storage):
#   curl -LsSf https://astral.sh/uv/install.sh | sh
#   uv sync --extra gpu --extra dev          # or --extra train --extra viz for a lighter env
#   uv run pytest -q
# Fill in PARTITION and ACCOUNT below:
#   sacctmgr show assoc user=$USER format=User,Account
#   sinfo
#
# Submit from the repo root:
#   sbatch cluster/train.sbatch                                   # full default grid, paper budget
#   METHODS="selfplay" PURSUERS="3" SEEDS=2 BUDGET=smoke \
#     sbatch --array=0-1 cluster/train.sbatch                     # 2-task smoke test
#   BUDGET=20000000 WORLDS=128 sbatch cluster/train.sbatch        # bigger budget
#   sbatch --gpus-per-node=1 cluster/train.sbatch                 # on GPU (also set JAX_PLATFORMS=cuda)
#
# Watch:  squeue -u $USER ;  tail -f slurm-<jobid>_<task>.out
# Collect one seed with: uv run python scripts/eval_matrix.py --runs results/slurm_<jobid>/p3_s0
# That writes results/slurm_<jobid>/p3_s0/cross_play.json next to selfplay/, pfsp/, and league/.
#
# Variables (export them or put them before `sbatch`; sbatch passes the environment through):
#   METHODS    space-separated, default "selfplay pfsp league"
#   PURSUERS   space-separated team sizes, default "2 3 4"
#   SEEDS      number of seeds, default 5 (seeds 0..SEEDS-1)
#   BUDGET     smoke | paper | an env-step count, default paper
#   WORLDS     parallel worlds; empty = train.py's default for that budget
#   VIDEO      first | all | none, default none (rendering costs CPU time on the cluster)
#   EXPLOIT    1 = measure exploitability with a fresh evader after training, 0 = skip. Default 1.
#   SCRIPTED   fraction of total env steps where the pursuer trains against idle/flee, default 0.25
#   EVADER_SPEED  evader max speed in m/s; empty keeps the GameConfig default of 1.3
#   JAX_PLATFORMS  cpu (default) or cuda
#   DRY_RUN    1 = print the command and exit
#
# Notes
# - CPU is the default. The point-mass env at tens to hundreds of worlds is too small to keep a
#   GPU busy; the laptop already runs 70-120k env steps/s on CPU (EXPERIMENTS.md, 2026-11-12).
#   Re-check this once the Crazyflow backend exists and W goes into the thousands.
# - There is no resume yet: a task that hits the walltime loses its run. Keep --time generous.
# - Each task writes to its own results folder, so parallel tasks never append to one shared
#   index.jsonl on the cluster filesystem.

#SBATCH --job-name=drague-train
#SBATCH --partition=PARTITION
#SBATCH --account=ACCOUNT
#SBATCH --array=0-44%20
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=slurm-%A_%a.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"

read -r -a methods <<< "${METHODS:-selfplay pfsp league}"
read -r -a pursuers <<< "${PURSUERS:-2 3 4}"
n_seeds="${SEEDS:-5}"
budget="${BUDGET:-paper}"
video="${VIDEO:-none}"
exploit="${EXPLOIT:-1}"
scripted="${SCRIPTED:-0.25}"
export JAX_PLATFORMS="${JAX_PLATFORMS:-cpu}"
# Keep JAX's thread pools inside the cores Slurm gave us.
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export PYTHONPATH="src${PYTHONPATH:+:$PYTHONPATH}"
export MPLBACKEND=Agg

task="${SLURM_ARRAY_TASK_ID:?run this as an array job (sbatch --array=...)}"
n_cells=$(( ${#methods[@]} * ${#pursuers[@]} * n_seeds ))
if (( task >= n_cells )); then
    echo "task $task is outside the grid (${n_cells} cells: ${#methods[@]} methods x ${#pursuers[@]} team sizes x ${n_seeds} seeds); nothing to do"
    exit 0
fi
seed=$(( task % n_seeds ))
p_idx=$(( (task / n_seeds) % ${#pursuers[@]} ))
m_idx=$(( task / (n_seeds * ${#pursuers[@]}) ))
method="${methods[$m_idx]}"
n_pursuers="${pursuers[$p_idx]}"

python=".venv/bin/python"
if [[ ! -x "$python" ]]; then
    echo "no $python: run 'uv sync --extra gpu --extra dev' on a login node first" >&2
    exit 1
fi

job="${SLURM_ARRAY_JOB_ID:-local}"
experiment="results/slurm_${job}/p${n_pursuers}_s${seed}"
cmd=("$python" scripts/train.py
     --method "$method" --n-pursuers "$n_pursuers" --seed "$seed"
     --budget "$budget" --video "$video" --experiment "$experiment"
     --scripted-fraction "$scripted")
if [[ -n "${WORLDS:-}" ]]; then cmd+=(--worlds "$WORLDS"); fi
if [[ -n "${EVADER_SPEED:-}" ]]; then cmd+=(--evader-max-speed "$EVADER_SPEED"); fi
if [[ "$exploit" == 1 ]]; then cmd+=(--exploitability); else cmd+=(--no-exploitability); fi

echo "task $task/$((n_cells - 1)): method=$method n_pursuers=$n_pursuers seed=$seed budget=$budget scripted=$scripted evader_speed=${EVADER_SPEED:-default}"
echo "host $(hostname)  commit $(git rev-parse --short HEAD 2>/dev/null || echo '?')$(git diff --quiet 2>/dev/null || echo ' (dirty)')  jax_platforms=$JAX_PLATFORMS"
echo "${cmd[*]}"
[[ "${DRY_RUN:-0}" == 1 ]] && exit 0

start=$(date +%s)
"${cmd[@]}"
echo "done in $(( $(date +%s) - start )) s"
