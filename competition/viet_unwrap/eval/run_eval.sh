#!/usr/bin/env bash
# ONE eval command for the unwrap track: sample N items per seed from the held-out pool, generate with
# greedy decoding (base model, or base + LoRA adapter), score, and print one JSON report.
#
#   bash eval/run_eval.sh
#   MODEL=sail/Sailor2-8B-Chat ADAPTER=<hf repo or local path> bash eval/run_eval.sh
#
# Env: MODEL, ADAPTER, POOL (data/eval-pool.jsonl), N (300), SEEDS ("0 1 2"), OUT (eval/out),
#      BATCH (8), MAX_NEW_TOKENS (400), PYTHON (python3). No API keys; cached models run offline.
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"

MODEL=${MODEL:-sail/Sailor2-8B-Chat}
ADAPTER=${ADAPTER:-}
POOL=${POOL:-data/eval-pool.jsonl}
N=${N:-300}
SEEDS=${SEEDS:-"0 1 2"}
OUT=${OUT:-eval/out}

ARGS=(--model "$MODEL" --pool "$POOL" --n "$N" --seeds "$SEEDS" --out "$OUT")
if [ -n "$ADAPTER" ]; then
  ARGS+=(--adapter "$ADAPTER")
fi
exec "${PYTHON:-python3}" eval/run_eval.py "${ARGS[@]}"
