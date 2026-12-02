#!/usr/bin/env bash
# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PYTHON_BIN:-$ROOT/.venv/bin/python}"
RESULTS="${RESULTS_ROOT:-$ROOT/results}"
WIDTH="${WIDTH:-mean_5_5}"
DATA="${DATA_ROOT:-$RESULTS/output_andor/test_length_sweep}"
LOSS="${LOSS:-multi_positive}"
REPRESENTATION="${REPRESENTATION:-joint}" # single | multi | joint
NUM_POSITIVES="${NUM_POSITIVES:-$([[ "$LOSS" == one_positive ]] && echo 1 || echo 2)}"
[[ "$LOSS" != one_positive || "$NUM_POSITIVES" == 1 ]] || {
  echo "one_positive requires NUM_POSITIVES=1" >&2
  exit 2
}
QUERIES="${QUERIES:-$DATA/$WIDTH/train/queries_train.jsonl}"
QRELS="${QRELS:-$DATA/$WIDTH/train/qrels_train.tsv}"
CORPUS="${CORPUS:-$DATA/corpus/documents.jsonl}"
KD_DIR="${KD_DIR:-$RESULTS/fine-tuning/training-data/jina_${WIDTH}_random_${LOSS}}"
OUT="${OUT:-$RESULTS/fine-tuning/checkpoints/jina_${REPRESENTATION}_${WIDTH}_${LOSS}}"
if [[ -s "$OUT/COMPLETE" ]]; then
  echo "skip complete $OUT"
  exit 0
fi
if [[ -n "${GPUS:-}" ]]; then
  export CUDA_VISIBLE_DEVICES="$GPUS"
  IFS=, read -ra visible <<< "$GPUS"
  visible_count="${#visible[@]}"
else
  visible_count="$(nvidia-smi -L 2>/dev/null | wc -l | tr -d ' ')"
fi
NPROC="${NPROC:-$visible_count}"
[[ "$NPROC" -gt 0 && "$NPROC" -le "$visible_count" ]] || {
  echo "NPROC=$NPROC exceeds visible GPUs=$visible_count" >&2
  exit 2
}

REBUILD_DATA="${REBUILD_DATA:-1}"
if [[ "$REBUILD_DATA" == 1 || ! -s "$KD_DIR/train.jsonl" ]]; then
  "$PY" "$ROOT/training/build_kd_training.py" \
    --queries "$QUERIES" \
    --corpus "$CORPUS" \
    --qrels "$QRELS" \
    --output "$KD_DIR" \
    --positives-per-sample "$NUM_POSITIVES" \
    --negatives-per-sample "$((32 - NUM_POSITIVES))" \
    --samples-per-query "${SAMPLES_PER_QUERY:-1}"
fi

resume_args=()
if [[ -n "${RESUME_FROM_CHECKPOINT:-}" ]]; then
  resume_args=(--resume-from-checkpoint "$RESUME_FROM_CHECKPOINT")
fi

"$PY" -m torch.distributed.run \
  --nproc_per_node="$NPROC" --master_port="${MASTER_PORT:-29840}" \
  "$ROOT/training/jina_finetune.py" \
  --mode "$REPRESENTATION" --loss "$LOSS" \
  --train-jsonl "$KD_DIR/train.jsonl" \
  --queries-jsonl "$KD_DIR/queries.jsonl" \
  --corpus-jsonl "$KD_DIR/corpus.jsonl" \
  --checkpoint "${MODEL:-jinaai/jina-embeddings-v4}" \
  --output "$OUT" \
  --query-length "${QUERY_LENGTH:-320}" \
  --document-length "${DOCUMENT_LENGTH:-256}" \
  --candidates "${CANDIDATES:-32}" \
  --num-positives "$NUM_POSITIVES" \
  --temperature "${TEMPERATURE:-0.02}" \
  --max-steps "${MAX_STEPS:--1}" \
  --save-every "${SAVE_EVERY:-0}" \
  --rolling-save-every "${ROLLING_SAVE_EVERY:-0}" \
  --learning-rate "${LEARNING_RATE:-1e-5}" \
  --weight-decay "${WEIGHT_DECAY:-0.01}" \
  --warmup-steps "${WARMUP_STEPS:-0}" \
  --batch-size "${BATCH_SIZE:-1}" \
  --grad-accum "${GRAD_ACCUM:-8}" \
  "${resume_args[@]}" \
  "$@"
