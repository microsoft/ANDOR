#!/usr/bin/env bash
# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PYTHON_BIN:-$(command -v python3)}"
SMOKE_ROOT="${SMOKE_ROOT:-$ROOT/results/smoke/jina-width-sweep}"
DATA="$SMOKE_ROOT/dataset"
KD="$SMOKE_ROOT/training-data"
MODE="${1:-all}"

case "$MODE" in
  prepare|single|multi|all) ;;
  *)
    echo "Usage: $0 [prepare|single|multi|all]" >&2
    exit 2
    ;;
esac

prepare_data() {
  if [[ ! -s "$DATA/COMPLETE" ]]; then
    : "${LIMIT_CORPUS:?Set LIMIT_CORPUS to the local released full LIMIT corpus JSONL}"
    "$PY" "$ROOT/datasets/generate_width_sweep.py" \
      --limit-corpus "$LIMIT_CORPUS" --smoke --out "$DATA" --seed 42
  fi
  if [[ ! -s "$KD/COMPLETE" ]]; then
    mkdir -p "$KD"
    "$PY" "$ROOT/training/build_kd_hardneg.py" \
      --queries "$DATA/mean_3_5/test/queries.jsonl" \
      --corpus "$DATA/corpus/documents.jsonl" \
      --qrels "$DATA/mean_3_5/test/qrels.tsv" \
      --output "$KD" \
      --text-field natural_text \
      --n-ways 8 \
      --num-positives 2 \
      --samples-per-query 1 \
      --neg-g1 3 \
      --neg-g2 2 \
      --neg-g3 1 \
      --neg-random 0 \
      --seed 42
    "$PY" - "$KD" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
rows = [json.loads(line) for line in (root / "train.jsonl").read_text().splitlines()]
assert len(rows) == 8
assert all(len(row["document_ids"]) == len(set(row["document_ids"])) == 8 for row in rows)
assert all(row["scores"] == [1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0] for row in rows)
PY
    printf 'validated\n' >"$KD/COMPLETE"
  fi
}

train() {
  local representation="$1"
  local output="$SMOKE_ROOT/checkpoints/jina-v4-$representation"
  env \
    PYTHON_BIN="$PY" \
    CUDA_VISIBLE_DEVICES="${GPU:-0}" \
    NPROC=1 \
    REPRESENTATION="$representation" \
    LOSS=multi_positive \
    NUM_POSITIVES=2 \
    CANDIDATES=8 \
    KD_DIR="$KD" \
    OUT="$output" \
    REBUILD_DATA=0 \
    QUERY_LENGTH="${QUERY_LENGTH:-64}" \
    DOCUMENT_LENGTH="${DOCUMENT_LENGTH:-64}" \
    BATCH_SIZE=1 \
    GRAD_ACCUM=1 \
    MAX_STEPS=1 \
    SAVE_EVERY=1 \
    LEARNING_RATE=1e-5 \
    WARMUP_STEPS=0 \
    bash "$ROOT/training/run_jina_finetune.sh"

  [[ -s "$output/COMPLETE" \
    && -s "$output/checkpoint-1/COMPLETE" \
    && -s "$output/checkpoint-1/retrieval_adapter.pt" \
    && -s "$output/checkpoint-1/training_state.pt" ]]
}

prepare_data
case "$MODE" in
  prepare) ;;
  single) train single ;;
  multi) train multi ;;
  all)
    train single
    train multi
    ;;
esac
