#!/usr/bin/env bash
# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
RESULTS="$ROOT/results"
WIDTH=mean_6_5
KD="$RESULTS/fine-tuning/training-data/jina-v4-joint-multi-positive-width-sweep/$WIDTH"
OUTPUT="$RESULTS/fine-tuning/checkpoints/jina-v4-joint-multi-positive-width-sweep/$WIDTH"
LOG="$RESULTS/width-sweep-experiments/logs/jina_resume_train_$WIDTH.log"
GPUS="${1:-${GPUS:-}}"

[[ -n "$GPUS" ]] || {
  echo "Usage: $0 GPU_ID,GPU_ID[,GPU_ID,GPU_ID]" >&2
  exit 2
}
IFS=, read -ra visible <<< "$GPUS"
NPROC="${#visible[@]}"
[[ "$NPROC" == 2 || "$NPROC" == 4 ]] || {
  echo "Specify exactly 2 or 4 GPUs." >&2
  exit 2
}
GRAD_ACCUM="$((32 / NPROC))"
[[ -s "$KD/COMPLETE" && -s "$KD/train.jsonl" ]]
printf 'Resume Jina width 6.5 on GPUs %s with accumulation %s\n' "$GPUS" "$GRAD_ACCUM"
[[ "${DRY_RUN:-0}" == 1 ]] && exit 0

mkdir -p "$(dirname "$LOG")" "$OUTPUT"
flock -n "$OUTPUT/.train.lock" env \
  CUDA_VISIBLE_DEVICES="$GPUS" GPUS="$GPUS" NPROC="$NPROC" MASTER_PORT=33401 \
  OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=true \
  REPRESENTATION=joint LOSS=multi_positive NUM_POSITIVES=2 \
  KD_DIR="$KD" OUT="$OUTPUT" REBUILD_DATA=0 \
  TEMPERATURE=0.05 LEARNING_RATE=3e-7 WEIGHT_DECAY=0.01 WARMUP_STEPS=313 \
  BATCH_SIZE=1 GRAD_ACCUM="$GRAD_ACCUM" MAX_STEPS=6250 \
  SAVE_EVERY=1000 ROLLING_SAVE_EVERY=20 \
  QUERY_LENGTH=320 DOCUMENT_LENGTH=512 RESUME_FROM_CHECKPOINT=latest \
  bash "$ROOT/training/run_jina_finetune.sh" --resume-world-size 1 \
  >"$LOG" 2>&1 || {
    echo "Jina width 6.5 failed or is still locked by the existing job." >&2
    exit 1
  }
