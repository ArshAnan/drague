#!/bin/bash

set -euo pipefail
cd "$(dirname "$0")/.."

export METHODS="${METHODS:-selfplay pfsp league}" 
export PURSUERS="${PURSUERS:-3}"                    
export SEEDS="${SEEDS:-5}"                          
export BUDGET="${BUDGET:-20000000}"                 
export BACKEND="${BACKEND:-crazyflow}"             
export DEVICE="${DEVICE:-cpu}"                      
export SCRIPTED="${SCRIPTED:-0.25}"                 
export EXPLOIT="${EXPLOIT:-1}"                      
export VIDEO="${VIDEO:-none}"                      
export OUT="${OUT:-results/local}"                 
export EXTRA="${EXTRA:-}"                          
PARALLEL="${PARALLEL:-1}"                           
export DRY_RUN="${DRY_RUN:-0}"

if [[ -z "${WORLDS+x}" ]]; then
  if [[ "$BUDGET" =~ ^[0-9]+$ ]]; then WORLDS=128; else WORLDS=""; fi
fi
export WORLDS
run_cell() {
  local method=$1 p=$2 seed=$3
  local dir="$OUT/${method}_p${p}_s${seed}"
  if [[ -f "$dir/index.jsonl" ]]; then echo "skip $dir (already done)"; return 0; fi
  mkdir -p "$OUT/logs"
  local cmd=(uv run python scripts/train.py
    --method "$method" --n-pursuers "$p" --seed "$seed" --budget "$BUDGET"
    --backend "$BACKEND" --device "$DEVICE" --scripted-fraction "$SCRIPTED"
    --video "$VIDEO" --results "$dir")
  [[ -n "$WORLDS" ]] && cmd+=(--worlds "$WORLDS")
  if [[ "$EXPLOIT" == 1 ]]; then cmd+=(--exploitability); else cmd+=(--no-exploitability); fi
  # shellcheck disable=SC2206
  [[ -n "$EXTRA" ]] && cmd+=($EXTRA)
  echo "${cmd[*]}"
  [[ "$DRY_RUN" == 1 ]] && return 0
  if "${cmd[@]}" > "$OUT/logs/${method}_p${p}_s${seed}.log" 2>&1; then
    echo "done   $dir"
  else
    echo "FAILED $dir (see $OUT/logs/${method}_p${p}_s${seed}.log)"
  fi
}
export -f run_cell
for m in $METHODS; do
  for p in $PURSUERS; do
    for ((s = 0; s < SEEDS; s++)); do echo "$m $p $s"; done
  done
done | xargs -P "$PARALLEL" -L1 bash -c 'run_cell "$@"' _