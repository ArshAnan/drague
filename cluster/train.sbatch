#!/bin/bash
# Empire AI (CPU nodes): the method comparison grid as one Slurm job array.
#
# One array task = one paper cell = one (method, team size, seed), trained by scripts/train.py.
# The task index is decoded as  method-major, then team size, then seed:
#
#   task = (m * N_PURSUERS + p) * N_SEEDS + s
#
# so the array range must be 0 .. (#methods * #team sizes * #seeds - 1). With the defaults
# below (3 methods x P = 3 x 5 seeds) that is 15 tasks: --array=0-14. Tasks past the end of the
# grid exit at once, so a too-large --array is harmless; a too-small one silently skips cells.
#
# ---------------------------------------------------------------------------------------------
# One-time setup on a login node (do NOT let every task run `uv sync` at once on shared storage):
#   curl -LsSf https://astral.sh/uv/install.sh | sh
#   uv sync --extra dev                      # CPU nodes. On GPU nodes: uv sync --extra gpu --extra dev
#   uv run pytest -q
# Fill in PARTITION and ACCOUNT below (or pass --partition/--account to sbatch):
#   sacctmgr show assoc user=$USER format=User,Account
#   sinfo
#
# Submit from the repo root:
#   BUDGET=smoke SEEDS=1 sbatch --array=0-2 cluster/train.sbatch    # smoke test: 1 seed per method, ~1 min each
#   sbatch cluster/train.sbatch                                     # the grid: 3 methods x P=3 x 5 seeds, 20M steps
#   SEEDS=8 sbatch --array=0-23 cluster/train.sbatch                # more seeds (update --array to match)
#   PURSUERS="2 3 4" sbatch --array=0-44 cluster/train.sbatch       # all team sizes
#   BACKEND=crazyflow METHODS=selfplay SEEDS=3 \
#     sbatch --array=0-2 --time=08:00:00 cluster/train.sbatch       # Crazyflow check (~2.7x slower on CPU)
#   DRY_RUN=1 SLURM_ARRAY_TASK_ID=0 bash cluster/train.sbatch       # print task 0's command locally
#
# Watch:  squeue -u $USER ;  tail -f slurm-<jobid>_<task>.out
# Collect: cat results/slurm_<jobid>/*/index.jsonl > results/slurm_<jobid>/index.jsonl
#
# Variables (export them or put them before `sbatch`; sbatch passes the environment through):
#   METHODS    space-separated, default "selfplay pfsp league"
#   PURSUERS   space-separated team sizes, default "3"
#   SEEDS      number of seeds, default 5 (seeds 0..SEEDS-1)
#   BUDGET     smoke | paper | an env-step count, default 20000000 (what every 11-27 run used)
#   WORLDS     parallel worlds, default 128 (what every 11-27 run used); empty = train.py's default
#   BACKEND    point_mass | crazyflow, default point_mass
#   VIDEO      first | all | none, default none (rendering costs CPU time on the cluster)
#   EXPLOIT    1 = measure exploitability with a fresh evader after training, 0 = skip. Default 1.
#   SCRIPTED   fraction of worlds with a scripted idle/flee evader while the pursuer learns, default 0.25
#   JAX_PLATFORMS  cpu (default) or cuda; cuda also needs --gpus-per-node=1 and the gpu extra
#   DRY_RUN    1 = print the command and exit
#
# Notes
# - Walltime: on the laptop a 20M point-mass run took ~23 min (~15k env steps/s, 3 in parallel)
#   plus the fresh exploiter, and Crazyflow is ~2.7x slower (EXPERIMENTS.md, 2026-11-27 and
#   2026-12-03). Cluster CPU cores may be slower than an M-series Mac, so --time leaves ~5x headroom
#   for point-mass. Check the smoke test's "done in N s" line and the first grid tasks before trusting it.
# - There is no resume: a task that hits the walltime loses its run. Keep --time generous.
# - Each task writes to its own results folder, so parallel tasks never append to one shared
#   index.jsonl on the cluster filesystem.

#SBATCH --job-name=drague-train
#SBATCH --partition=PARTITION
#SBATCH --account=ACCOUNT
#SBATCH --array=0-14
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=04:00:00
#SBATCH --output=slurm-%A_%a.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"

read -r -a methods <<< "${METHODS:-selfplay pfsp league}"
read -r -a pursuers <<< "${PURSUERS:-3}"
n_seeds="${SEEDS:-5}"
budget="${BUDGET:-20000000}"
worlds="${WORLDS-128}"
backend="${BACKEND:-point_mass}"
video="${VIDEO:-none}"
exploit="${EXPLOIT:-1}"
scripted="${SCRIPTED:-0.25}"
export JAX_PLATFORMS="${JAX_PLATFORMS:-cpu}"
case "$JAX_PLATFORMS" in
    cuda*|gpu*) device=gpu ;;
    *) device=cpu ;;
esac
case "$backend" in
    point_mass|crazyflow) ;;
    *) echo "BACKEND must be point_mass or crazyflow, got '$backend'" >&2; exit 1 ;;
esac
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
if [[ ! -x "$python" && "${DRY_RUN:-0}" != 1 ]]; then
    echo "no $python: run 'uv sync --extra dev' on a login node first" >&2
    exit 1
fi

job="${SLURM_ARRAY_JOB_ID:-local}"
results="results/slurm_${job}/${method}_p${n_pursuers}_s${seed}"
cmd=("$python" scripts/train.py
     --method "$method" --n-pursuers "$n_pursuers" --seed "$seed"
     --budget "$budget" --video "$video" --results "$results"
     --backend "$backend" --device "$device"
     --scripted-fraction "$scripted")
if [[ -n "$worlds" ]]; then cmd+=(--worlds "$worlds"); fi
if [[ "$exploit" == 1 ]]; then cmd+=(--exploitability); else cmd+=(--no-exploitability); fi

echo "task $task/$((n_cells - 1)): method=$method n_pursuers=$n_pursuers seed=$seed budget=$budget worlds=${worlds:-default} backend=$backend scripted=$scripted"
echo "host $(hostname)  commit $(git rev-parse --short HEAD 2>/dev/null || echo '?')$(git diff --quiet 2>/dev/null || echo ' (dirty)')  jax_platforms=$JAX_PLATFORMS cpus=${SLURM_CPUS_PER_TASK:-?}"
echo "${cmd[*]}"
[[ "${DRY_RUN:-0}" == 1 ]] && exit 0

start=$(date +%s)
"${cmd[@]}"
echo "done in $(( $(date +%s) - start )) s"
