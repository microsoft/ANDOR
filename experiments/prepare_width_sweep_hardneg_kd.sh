#!/usr/bin/env bash
# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PYTHON_BIN:-$ROOT/.venv/bin/python}"
RESULTS="${RESULTS_ROOT:-$ROOT/results}"
DATA_ROOT="$RESULTS/output_andor/test_length_sweep"
MULTI_KD_ROOT="$RESULTS/fine-tuning/training-data/multi-positive-hardneg-width-sweep"
ONE_KD_ROOT="$RESULTS/fine-tuning/training-data/gte-moderncolbert-v1-one-positive-hardneg-width-sweep"
WIDTHS=(mean_5_5 mean_6_5 mean_7_5 mean_8_5 mean_9_5)

validate_kd() {
  local kd="$1" num_positives="$2"
  "$PY" - "$kd" "$num_positives" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
num_positives = int(sys.argv[2])
expected = {"queries.jsonl": 800, "corpus.jsonl": 50_000, "train.jsonl": 200_000}
for name, expected_rows in expected.items():
    with (root / name).open() as source:
        rows = sum(1 for line in source if line.strip())
    assert rows == expected_rows, (name, rows, expected_rows)

with (root / "train.jsonl").open() as source:
    for line in source:
        row = json.loads(line)
        document_ids = row["document_ids"]
        scores = row["scores"]
        assert len(document_ids) == len(set(document_ids)) == 32
        assert scores == [1.0] * num_positives + [0.0] * (32 - num_positives)
PY
}

prepare_width() {
  local width="$1" kd_root="$2" num_positives="$3" neg_random="$4"
  local kd="$kd_root/$width"
  local command=(
    env
    OMP_NUM_THREADS=1
    OPENBLAS_NUM_THREADS=1
    MKL_NUM_THREADS=1
    NUMEXPR_NUM_THREADS=1
    "$PY" "$ROOT/training/build_kd_hardneg.py"
    --queries "$DATA_ROOT/$width/train/queries_train.jsonl"
    --corpus "$DATA_ROOT/corpus/documents.jsonl"
    --qrels "$DATA_ROOT/$width/train/qrels_train.tsv"
    --output "$kd"
    --text-field natural_text
    --n-ways 32
    --num-positives "$num_positives"
    --samples-per-query 250
    --neg-g1 18
    --neg-g2 6
    --neg-g3 3
    --neg-random "$neg_random"
    --seed 42
  )

  if [[ "${DRY_RUN:-0}" == 1 ]]; then
    printf 'PREPARE %s: ' "$width"
    printf '%q ' "${command[@]}"
    printf '\n'
    return
  fi

  mkdir -p "$kd"
  (
    flock 9
    if [[ -s "$kd/COMPLETE" ]] && validate_kd "$kd" "$num_positives"; then
      echo "skip complete hard-negative KD $width ($num_positives positive)"
      exit 0
    fi
    rm -f "$kd/COMPLETE"
    "${command[@]}"
    validate_kd "$kd" "$num_positives"
    printf 'complete\n' >"$kd/COMPLETE.tmp"
    mv "$kd/COMPLETE.tmp" "$kd/COMPLETE"
  ) 9>"$kd/.build.lock"
}

prepare_family() {
  local kd_root="$1" num_positives="$2" neg_random="$3"
  local width pid status=0
  local pids=()

  for width in "${WIDTHS[@]}"; do
    prepare_width "$width" "$kd_root" "$num_positives" "$neg_random" &
    pids+=("$!")
  done
  for pid in "${pids[@]}"; do
    wait "$pid" || status=1
  done
  [[ "$status" -eq 0 ]]
}

main() {
  local width

  [[ -x "$PY" && -s "$DATA_ROOT/COMPLETE" ]]
  [[ -s "$DATA_ROOT/corpus/documents.jsonl" ]]
  for width in "${WIDTHS[@]}"; do
    [[ -s "$DATA_ROOT/$width/train/queries_train.jsonl" ]]
    [[ -s "$DATA_ROOT/$width/train/qrels_train.tsv" ]]
  done
  prepare_family "$MULTI_KD_ROOT" 2 3
  prepare_family "$ONE_KD_ROOT" 1 4
}

main "$@"
