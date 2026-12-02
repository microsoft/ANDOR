#!/usr/bin/env bash
# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
RESULTS="$ROOT/results"
DATA_ROOT="$RESULTS/output_andor/test_length_sweep"
KD_ROOT="$RESULTS/fine-tuning/training-data/multi-positive-hardneg-width-sweep"
OUTPUT_ROOT="$RESULTS/fine-tuning/checkpoints/qwen3-embedding-0.6b-multi-positive-hardneg-width-sweep"
LOG_ROOT="$RESULTS/width-sweep-experiments/logs"
WIDTHS=(mean_5_5 mean_6_5 mean_7_5 mean_8_5 mean_9_5)
QWEN_PREFIX=$'Instruct: Given a shopping request that lists required product attributes, retrieve product descriptions that satisfy all of them.\nQuery: '

cpu_range() {
  local index="$1" total
  total="$(nproc)"
  printf '%d-%d' "$((index * total / 5))" "$(((index + 1) * total / 5 - 1))"
}

train_width() {
  local gpu="$1" width="$2"
  local dataset="$DATA_ROOT/$width"
  local output="$OUTPUT_ROOT/$width"

  mkdir -p "$output"
  flock "$output/.train.lock" taskset -c "$(cpu_range "$gpu")" env \
    CUDA_VISIBLE_DEVICES="$gpu" NPROC=1 MASTER_PORT="$((33700 + gpu))" \
    OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=true \
    MODEL_KIND=qwen MODEL=Qwen/Qwen3-Embedding-0.6B \
    LOSS=multi_positive NUM_POSITIVES=2 N_WAYS=32 \
    NEGATIVE_STRATEGY=hard SAMPLES_PER_QUERY=250 \
    QUERIES="$dataset/train/queries_train.jsonl" \
    QRELS="$dataset/train/qrels_train.tsv" \
    CORPUS="$DATA_ROOT/corpus/documents.jsonl" \
    KD_DIR="$KD_ROOT/$width" OUTPUT="$output" REBUILD_DATA=0 \
    BATCH_SIZE=8 GRAD_ACCUM=4 PRECISION=bf16 \
    LEARNING_RATE=3e-7 WEIGHT_DECAY=0.01 WARMUP_STEPS=313 \
    MAX_GRAD_NORM=64 MAX_STEPS=6250 \
    QUERY_LENGTH=320 DOCUMENT_LENGTH=512 \
    TEMPERATURE=0.05 NUM_WORKERS=0 \
    SAVE_STRATEGY=no SAVE_TOTAL_LIMIT=30 \
    MILESTONE_SAVE_STEPS=1000 ROLLING_SAVE_STEPS=20 \
    LOGGING_STEPS=20 QUERY_EXPANSION=1 GRADIENT_CHECKPOINTING=1 \
    bash "$ROOT/training/run_finetune.sh" \
      --resume-from-checkpoint latest \
      --query-prefix "$QWEN_PREFIX"
}

main() {
  local gpu width status=0
  local pids=()

  if [[ "${DRY_RUN:-0}" != 1 ]]; then
    [[ "$(nvidia-smi -L | wc -l)" -ge 5 ]] || {
      echo "This launcher requires at least 5 GPUs." >&2
      exit 2
    }
    bash "$ROOT/experiments/prepare_width_sweep_hardneg_kd.sh"
  fi

  mkdir -p "$LOG_ROOT" "$OUTPUT_ROOT"
  for gpu in "${!WIDTHS[@]}"; do
    width="${WIDTHS[$gpu]}"
    train_width "$gpu" "$width" \
      >"$LOG_ROOT/qwen06b_hardneg_train_$width.log" 2>&1 &
    pids+=("$!")
  done
  for gpu in "${pids[@]}"; do
    wait "$gpu" || status=1
  done
  [[ "$status" -eq 0 ]] || {
    echo "One or more hard-negative Qwen runs failed; rerun to resume." >&2
    exit 1
  }
  echo "All five hard-negative Qwen width-sweep runs completed."
}

main "$@"
