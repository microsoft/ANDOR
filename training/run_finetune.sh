#!/usr/bin/env bash
# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PYTHON_BIN:-$ROOT/.venv/bin/python}"
RESULTS="${RESULTS_ROOT:-$ROOT/results}"
MODEL_KIND="${MODEL_KIND:-qwen}" # qwen | qwen4b | snowflake | colbert | dense
LOSS="${LOSS:-multi_positive}"   # one_positive | multi_positive

case "$MODEL_KIND" in
  qwen)
    ARCHITECTURE=dense
    DEFAULT_MODEL=Qwen/Qwen3-Embedding-0.6B
    DEFAULT_BATCH=32
    DEFAULT_ACCUM=8
    DEFAULT_PRECISION=bf16
    ;;
  qwen4b)
    ARCHITECTURE=dense
    DEFAULT_MODEL=Qwen/Qwen3-Embedding-4B
    DEFAULT_BATCH=8
    DEFAULT_ACCUM=32
    DEFAULT_PRECISION=bf16
    ;;
  snowflake)
    ARCHITECTURE=dense
    DEFAULT_MODEL=Snowflake/snowflake-arctic-embed-l-v2.0
    DEFAULT_BATCH=32
    DEFAULT_ACCUM=8
    DEFAULT_PRECISION=bf16
    QUERY_PREFIX="${QUERY_PREFIX:-query: }"
    ;;
  colbert)
    ARCHITECTURE=colbert
    DEFAULT_MODEL=lightonai/GTE-ModernColBERT-v1
    DEFAULT_BATCH=1
    DEFAULT_ACCUM=32
    DEFAULT_PRECISION=fp16
    ;;
  dense)
    ARCHITECTURE=dense
    : "${MODEL:?MODEL is required when MODEL_KIND=dense}"
    DEFAULT_MODEL="$MODEL"
    DEFAULT_BATCH=32
    DEFAULT_ACCUM=8
    DEFAULT_PRECISION=bf16
    ;;
  *) echo "MODEL_KIND must be qwen, qwen4b, snowflake, colbert, or dense" >&2; exit 2 ;;
esac
case "$LOSS" in
  one_positive) NUM_POSITIVES="${NUM_POSITIVES:-1}" ;;
  multi_positive) NUM_POSITIVES="${NUM_POSITIVES:-2}" ;;
  *) echo "LOSS must be one_positive or multi_positive" >&2; exit 2 ;;
esac
[[ "$LOSS" != one_positive || "$NUM_POSITIVES" == 1 ]] || {
  echo "one_positive requires NUM_POSITIVES=1" >&2
  exit 2
}

MODEL="${MODEL:-$DEFAULT_MODEL}"
WIDTH="${WIDTH:-mean_5_5}"
TEXT_FIELD="${TEXT_FIELD:-natural_text}"
NEGATIVE_STRATEGY="${NEGATIVE_STRATEGY:-random}" # random | hard
SAMPLES_PER_QUERY="${SAMPLES_PER_QUERY:-1}"
EPOCHS="${EPOCHS:-1}"
N_WAYS="${N_WAYS:-32}"
NEGATIVES_PER_SAMPLE=$((N_WAYS - NUM_POSITIVES))

DATA="${DATA_ROOT:-$RESULTS/output_andor/test_length_sweep}"
QUERIES="${QUERIES:-$DATA/$WIDTH/train/queries_train.jsonl}"
QRELS="${QRELS:-$DATA/$WIDTH/train/qrels_train.tsv}"
CORPUS="${CORPUS:-$DATA/corpus/documents.jsonl}"
KD_DIR="${KD_DIR:-$RESULTS/fine-tuning/training-data/${MODEL_KIND}_${WIDTH}_${NEGATIVE_STRATEGY}_${LOSS}}"
OUTPUT="${OUTPUT:-$RESULTS/fine-tuning/checkpoints/${MODEL_KIND}_${WIDTH}_${LOSS}}"

BATCH_SIZE="${BATCH_SIZE:-$DEFAULT_BATCH}"
GRAD_ACCUM="${GRAD_ACCUM:-$DEFAULT_ACCUM}"
PRECISION="${PRECISION:-$DEFAULT_PRECISION}"
LEARNING_RATE="${LEARNING_RATE:-1e-6}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.01}"
WARMUP_STEPS="${WARMUP_STEPS:-0}"
MAX_GRAD_NORM="${MAX_GRAD_NORM:-1}"
MAX_STEPS="${MAX_STEPS:--1}"
QUERY_LENGTH="${QUERY_LENGTH:-320}"
DOCUMENT_LENGTH="${DOCUMENT_LENGTH:-256}"
QUERY_PREFIX="${QUERY_PREFIX:-}"
DOCUMENT_PREFIX="${DOCUMENT_PREFIX:-}"
TEMPERATURE="${TEMPERATURE:-0.05}"
NUM_WORKERS="${NUM_WORKERS:-4}"
SAVE_STRATEGY="${SAVE_STRATEGY:-epoch}"
SAVE_STEPS="${SAVE_STEPS:-100}"
SAVE_TOTAL_LIMIT="${SAVE_TOTAL_LIMIT:-2}"
MILESTONE_SAVE_STEPS="${MILESTONE_SAVE_STEPS:-0}"
ROLLING_SAVE_STEPS="${ROLLING_SAVE_STEPS:-0}"
LOGGING_STEPS="${LOGGING_STEPS:-10}"
QUERY_EXPANSION="${QUERY_EXPANSION:-1}"
GRADIENT_CHECKPOINTING="${GRADIENT_CHECKPOINTING:-1}"
REBUILD_DATA="${REBUILD_DATA:-1}"
DRY_RUN="${DRY_RUN:-0}"
if [[ -z "${NPROC:-}" ]]; then
  if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    IFS=, read -ra visible <<< "$CUDA_VISIBLE_DEVICES"
    NPROC="${#visible[@]}"
  else
    NPROC="$(nvidia-smi -L 2>/dev/null | wc -l | tr -d ' ')"
  fi
fi
[[ "$NPROC" -gt 0 ]] || NPROC=1
MASTER_PORT="${MASTER_PORT:-$((29500 + RANDOM % 1000))}"

mkdir -p "$KD_DIR" "$OUTPUT"
if [[ -s "$OUTPUT/COMPLETE" ]]; then
  echo "skip complete $OUTPUT"
  exit 0
fi

if [[ "$NEGATIVE_STRATEGY" == random ]]; then
  build=("$PY" "$ROOT/training/build_kd_training.py"
    --queries "$QUERIES" --corpus "$CORPUS" --qrels "$QRELS"
    --output "$KD_DIR" --text-field "$TEXT_FIELD"
    --positives-per-sample "$NUM_POSITIVES"
    --negatives-per-sample "$NEGATIVES_PER_SAMPLE"
    --samples-per-query "$SAMPLES_PER_QUERY")
elif [[ "$NEGATIVE_STRATEGY" == hard ]]; then
  [[ "$NEGATIVES_PER_SAMPLE" -ge 27 ]] || {
    echo "hard negatives require at least 27 negative slots" >&2
    exit 2
  }
  build=("$PY" "$ROOT/training/build_kd_hardneg.py"
    --queries "$QUERIES" --corpus "$CORPUS" --qrels "$QRELS"
    --output "$KD_DIR" --text-field "$TEXT_FIELD"
    --n-ways "$N_WAYS" --num-positives "$NUM_POSITIVES"
    --samples-per-query "$SAMPLES_PER_QUERY"
    --neg-g1 18 --neg-g2 6 --neg-g3 3
    --neg-random "$((NEGATIVES_PER_SAMPLE - 27))")
else
  echo "NEGATIVE_STRATEGY must be random or hard" >&2
  exit 2
fi

[[ "$GRADIENT_CHECKPOINTING" == 1 ]] \
  && checkpointing=(--gradient-checkpointing) \
  || checkpointing=(--no-gradient-checkpointing)
[[ "$QUERY_EXPANSION" == 1 ]] \
  && expansion=(--query-expansion) \
  || expansion=(--no-query-expansion)

train=("$PY" -m torch.distributed.run
  --nproc_per_node="$NPROC" --master_port="$MASTER_PORT"
  "$ROOT/training/finetune.py"
  --architecture "$ARCHITECTURE" --model "$MODEL" --loss "$LOSS"
  --train-jsonl "$KD_DIR/train.jsonl"
  --queries-jsonl "$KD_DIR/queries.jsonl"
  --corpus-jsonl "$KD_DIR/corpus.jsonl"
  --output "$OUTPUT"
  --query-length "$QUERY_LENGTH" --document-length "$DOCUMENT_LENGTH"
  --query-prefix "$QUERY_PREFIX" --document-prefix "$DOCUMENT_PREFIX"
  "${expansion[@]}"
  --candidates "$N_WAYS" --num-positives "$NUM_POSITIVES"
  --temperature "$TEMPERATURE"
  --epochs "$EPOCHS" --max-steps "$MAX_STEPS"
  --batch-size "$BATCH_SIZE" --grad-accum "$GRAD_ACCUM"
  --learning-rate "$LEARNING_RATE" --weight-decay "$WEIGHT_DECAY"
  --warmup-steps "$WARMUP_STEPS" --max-grad-norm "$MAX_GRAD_NORM"
  --num-workers "$NUM_WORKERS" --precision "$PRECISION"
  "${checkpointing[@]}"
  --save-strategy "$SAVE_STRATEGY" --save-steps "$SAVE_STEPS"
  --save-total-limit "$SAVE_TOTAL_LIMIT"
  --milestone-save-steps "$MILESTONE_SAVE_STEPS"
  --rolling-save-steps "$ROLLING_SAVE_STEPS"
  --logging-steps "$LOGGING_STEPS"
  "$@")

printf 'model=%s architecture=%s loss=%s rows/query=%s epochs=%s\n' \
  "$MODEL" "$ARCHITECTURE" "$LOSS" "$SAMPLES_PER_QUERY" "$EPOCHS"
if [[ "$DRY_RUN" == 1 ]]; then
  printf 'BUILD: '; printf '%q ' "${build[@]}"; printf '\n'
  printf 'TRAIN: '; printf '%q ' "${train[@]}"; printf '\n'
  exit
fi
[[ "$REBUILD_DATA" == 0 && -s "$KD_DIR/train.jsonl" ]] || "${build[@]}"
"${train[@]}"
