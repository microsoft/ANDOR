#!/usr/bin/env bash
# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
RESULTS="$ROOT/results"
DENSE="$RESULTS/output_andor/ranged_d11-15_a2-4_dense_train_avg176_test_exact2"
FINE="$RESULTS/fine-tuning"
ONE_POSITIVE_KD="$FINE/training-data/colbert/dense"
MULTI_POSITIVE_KD="$FINE/training-data/qwen/dense"
QWEN_PREFIX=$'Instruct: Given a shopping request that lists required product attributes, retrieve product descriptions that satisfy all of them.\nQuery: '

train_qwen() {
  local gpu="$1" cpus="$2" port="$3" loss="$4" positives="$5"
  local temperature="$6" doc_length="$7" slug="$8" kd="$9"
  local output="$FINE/checkpoints/$slug/dense"
  mkdir -p "$output"
  flock "$output/.train.lock" taskset -c "$cpus" env \
    CUDA_VISIBLE_DEVICES="$gpu" NPROC=1 MASTER_PORT="$port" OMP_NUM_THREADS=1 \
    TOKENIZERS_PARALLELISM=true MODEL_KIND=qwen LOSS="$loss" \
    NUM_POSITIVES="$positives" NEGATIVE_STRATEGY=hard SAMPLES_PER_QUERY=250 \
    QUERIES="$DENSE/train/queries_train.jsonl" \
    QRELS="$DENSE/train/qrels_train.tsv" \
    CORPUS="$DENSE/corpus/documents.jsonl" KD_DIR="$kd" \
    OUTPUT="$output" BATCH_SIZE=8 GRAD_ACCUM=4 PRECISION=bf16 \
    LEARNING_RATE=3e-7 WEIGHT_DECAY=0.01 WARMUP_STEPS=1000 \
    MAX_GRAD_NORM=64 QUERY_LENGTH=320 DOCUMENT_LENGTH="$doc_length" \
    TEMPERATURE="$temperature" NUM_WORKERS=0 SAVE_STRATEGY=steps SAVE_STEPS=1000 \
    SAVE_TOTAL_LIMIT=30 LOGGING_STEPS=20 GRADIENT_CHECKPOINTING=1 \
    QUERY_EXPANSION=1 REBUILD_DATA=0 \
    bash "$ROOT/training/run_finetune.sh" --resume-from-checkpoint latest \
    --query-prefix "$QWEN_PREFIX"
}

train_jina() {
  local gpu="$1" cpus="$2" port="$3" representation="$4" loss="$5"
  local positives="$6" temperature="$7" learning_rate="$8" doc_length="$9"
  local slug="${10}" kd="${11}"
  local output="$FINE/checkpoints/$slug/dense"
  mkdir -p "$output"
  flock "$output/.train.lock" taskset -c "$cpus" env \
    CUDA_VISIBLE_DEVICES="$gpu" GPUS="$gpu" NPROC=1 MASTER_PORT="$port" \
    OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=true \
    REPRESENTATION="$representation" LOSS="$loss" NUM_POSITIVES="$positives" \
    KD_DIR="$kd" OUT="$output" REBUILD_DATA=0 TEMPERATURE="$temperature" \
    LEARNING_RATE="$learning_rate" WEIGHT_DECAY=0.01 WARMUP_STEPS=313 \
    BATCH_SIZE=1 GRAD_ACCUM=32 SAVE_EVERY=1000 \
    QUERY_LENGTH=320 DOCUMENT_LENGTH="$doc_length" RESUME_FROM_CHECKPOINT=latest \
    bash "$ROOT/training/run_jina_finetune.sh"
}

wait_all() {
  local status=0 pid
  for pid in "$@"; do
    wait "$pid" || status=$?
  done
  return "$status"
}

eval_checkpoints() {
  local gpu="$1" cpus="$2" port="$3" slug="$4" encoder="$5"
  local doc_length="$6" encode_batch="$7" doc_chunk="$8" extra="$9"
  local eval_slug="${10:-$slug}"
  local output="$FINE/checkpoints/$slug/dense"
  local pattern="$output/checkpoint-*"
  [[ "$encoder" == dense ]] && pattern="$output/checkpoints/checkpoint-*"
  local checkpoint eval_output command guarded
  for checkpoint in $pattern; do
    [[ -d "$checkpoint" ]] || continue
    if [[ "$encoder" == dense ]]; then
      [[ -s "$checkpoint/trainer_state.json" ]] || continue
    else
      [[ -s "$checkpoint/COMPLETE" ]] || continue
    fi
    eval_output="$FINE/test-full-checkpoint-evaluations/$eval_slug/dense/$(basename "$checkpoint")"
    mkdir -p "$eval_output"
    printf -v command 'taskset -c %q env CUDA_VISIBLE_DEVICES=%q NPROC=1 MASTER_PORT=%q OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=true RESULTS_ROOT=%q bash %q --encoder %q --model %q --queries %q --corpus %q --qrels %q --text-field natural_text --query-length 320 --doc-length %q --encode-batch-size %q --doc-chunk-size %q --score-query-batch-size 64 --score-doc-batch-size 4096 --score-dtype fp32 --ks "1 2 5 10 50 100" --ranking-depth 0 --seed 0 --output %q %s' \
      "$cpus" "$gpu" "$port" "$RESULTS" "$ROOT/eval/run_eval.sh" "$encoder" "$checkpoint" \
      "$DENSE/test/queries.jsonl" "$DENSE/corpus/documents.jsonl" \
      "$DENSE/test/qrels.tsv" "$doc_length" "$encode_batch" "$doc_chunk" \
      "$eval_output" "$extra"
    printf -v guarded 'if [[ -s %q && -s %q ]]; then echo "skip complete %s"; else %s; fi' \
      "$eval_output/metrics.json" "$eval_output/rankings.csv" "$eval_output" "$command"
    flock "$eval_output/.eval.lock" bash -lc "$guarded"
  done
}

run_training_waves() {
  local pids=()

  train_qwen 0 0-26 30230 one_positive 1 1.0 256 \
    qwen-one-positive-q320-d256 "$ONE_POSITIVE_KD" \
    >"$FINE/logs/qwen_one_positive_q320_d256.log" 2>&1 & pids+=("$!")
  train_jina 3 27-53 30231 multi one_positive 1 1.0 1e-6 512 \
    jina-v4-mv-one-positive-q320-d512 "$ONE_POSITIVE_KD" \
    >"$FINE/logs/jina_v4_mv_one_positive_q320_d512.log" 2>&1 & pids+=("$!")
  train_jina 1 81-94 30232 single multi_positive 2 0.05 3e-7 256 \
    jina-v4-sv-multi-positive-q320-d256 "$MULTI_POSITIVE_KD" \
    >"$FINE/logs/jina_v4_sv_multi_positive_q320_d256.log" 2>&1 & pids+=("$!")
  train_jina 2 95-107 30233 single one_positive 1 1.0 3e-7 256 \
    jina-v4-sv-one-positive-q320-d256 "$ONE_POSITIVE_KD" \
    >"$FINE/logs/jina_v4_sv_one_positive_q320_d256.log" 2>&1 & pids+=("$!")
  wait_all "${pids[@]}"
  run_wave2
}

run_wave2() {
  local pids=()

  train_qwen 0 0-26 30234 one_positive 1 1.0 512 \
    qwen-one-positive-q320-d512 "$ONE_POSITIVE_KD" \
    >"$FINE/logs/qwen_one_positive_q320_d512.log" 2>&1 & pids+=("$!")
  train_qwen 2 27-53 30235 multi_positive 2 0.05 512 \
    qwen-multi-positive-q320-d512 "$MULTI_POSITIVE_KD" \
    >"$FINE/logs/qwen_multi_positive_q320_d512.log" 2>&1 & pids+=("$!")
  train_jina 1 54-80 30236 single multi_positive 2 0.05 3e-7 512 \
    jina-v4-sv-multi-positive-q320-d512 "$MULTI_POSITIVE_KD" \
    >"$FINE/logs/jina_v4_sv_multi_positive_q320_d512.log" 2>&1 & pids+=("$!")
  train_jina 3 81-107 30237 single one_positive 1 1.0 3e-7 512 \
    jina-v4-sv-one-positive-q320-d512 "$ONE_POSITIVE_KD" \
    >"$FINE/logs/jina_v4_sv_one_positive_q320_d512.log" 2>&1 & pids+=("$!")
  wait_all "${pids[@]}"
}

run_evaluation_waves() {
  local qwen_extra="--query-prefix $(printf %q "$QWEN_PREFIX")"
  local pids=()

  eval_checkpoints 0 0-26 30330 qwen-one-positive-q320-d256 dense 256 256 50000 "$qwen_extra" \
    >"$FINE/logs/qwen_one_positive_q320_d256_test.log" 2>&1 & pids+=("$!")
  eval_checkpoints 3 27-53 30331 jina-v4-mv-one-positive-q320-d512 jina_v4_mv 512 8 1000 "" \
    >"$FINE/logs/jina_v4_mv_one_positive_q320_d512_test.log" 2>&1 & pids+=("$!")
  eval_checkpoints 1 81-94 30332 jina-v4-sv-multi-positive-q320-d256 jina_v4_sv 256 8 1000 "" \
    >"$FINE/logs/jina_v4_sv_multi_positive_q320_d256_test.log" 2>&1 & pids+=("$!")
  eval_checkpoints 2 95-107 30333 jina-v4-sv-one-positive-q320-d256 jina_v4_sv 256 8 1000 "" \
    >"$FINE/logs/jina_v4_sv_one_positive_q320_d256_test.log" 2>&1 & pids+=("$!")
  wait_all "${pids[@]}"

  pids=()
  eval_checkpoints 0 0-26 30334 qwen-one-positive-q320-d512 dense 512 128 10000 "$qwen_extra" \
    >"$FINE/logs/qwen_one_positive_q320_d512_test.log" 2>&1 & pids+=("$!")
  eval_checkpoints 2 27-53 30335 qwen-multi-positive-q320-d512 dense 512 128 10000 "$qwen_extra" \
    >"$FINE/logs/qwen_multi_positive_q320_d512_test.log" 2>&1 & pids+=("$!")
  eval_checkpoints 1 54-80 30336 jina-v4-sv-multi-positive-q320-d512 jina_v4_sv 512 8 1000 "" \
    >"$FINE/logs/jina_v4_sv_multi_positive_q320_d512_test.log" 2>&1 & pids+=("$!")
  eval_checkpoints 3 81-107 30337 jina-v4-sv-one-positive-q320-d512 jina_v4_sv 512 8 1000 "" \
    >"$FINE/logs/jina_v4_sv_one_positive_q320_d512_test.log" 2>&1 & pids+=("$!")
  wait_all "${pids[@]}"
}

main() {
  mkdir -p "$FINE/logs"
  run_training_waves
  run_evaluation_waves
  export GPU_A=0 GPU_B=3
  source "$ROOT/experiments/run_zeroshot_then_finetune.sh" >/dev/null
  summarize_finetuning
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  if [[ "${1:-}" == wave2-training ]]; then
    mkdir -p "$FINE/logs"
    run_wave2
  else
    main "$@"
  fi
fi
