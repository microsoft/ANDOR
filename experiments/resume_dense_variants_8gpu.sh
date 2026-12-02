#!/usr/bin/env bash
# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
source "$ROOT/experiments/run_dense_objective_variants.sh"

[[ "$(nvidia-smi -L | wc -l)" -ge 8 ]] || {
  echo "This launcher requires at least 8 GPUs." >&2
  exit 2
}

cpu_range() {
  local index="$1" count="$2" total
  total="$(nproc)"
  printf '%d-%d' "$((index * total / count))" "$(((index + 1) * total / count - 1))"
}

run_pipelines() {
  local qwen_extra="--query-prefix $(printf %q "$QWEN_PREFIX")"
  local pids=()

  (
    train_jina 0 "$(cpu_range 0 8)" 30400 multi one_positive 1 1.0 1e-6 512 \
      jina-v4-mv-one-positive-q320-d512 "$ONE_POSITIVE_KD" \
      >>"$FINE/logs/jina_v4_mv_one_positive_q320_d512.log" 2>&1
    eval_checkpoints 0 "$(cpu_range 0 8)" 30500 jina-v4-mv-one-positive-q320-d512 jina_v4_mv 512 8 1000 "" \
      >>"$FINE/logs/jina_v4_mv_one_positive_q320_d512_test.log" 2>&1
  ) & pids+=("$!")
  (
    train_jina 1 "$(cpu_range 1 8)" 30401 single multi_positive 2 0.05 3e-7 256 \
      jina-v4-sv-multi-positive-q320-d256 "$MULTI_POSITIVE_KD" \
      >>"$FINE/logs/jina_v4_sv_multi_positive_q320_d256.log" 2>&1
    eval_checkpoints 1 "$(cpu_range 1 8)" 30501 jina-v4-sv-multi-positive-q320-d256 jina_v4_sv 256 8 1000 "" \
      >>"$FINE/logs/jina_v4_sv_multi_positive_q320_d256_test.log" 2>&1
  ) & pids+=("$!")
  (
    train_jina 2 "$(cpu_range 2 8)" 30402 single one_positive 1 1.0 3e-7 256 \
      jina-v4-sv-one-positive-q320-d256 "$ONE_POSITIVE_KD" \
      >>"$FINE/logs/jina_v4_sv_one_positive_q320_d256.log" 2>&1
    eval_checkpoints 2 "$(cpu_range 2 8)" 30502 jina-v4-sv-one-positive-q320-d256 jina_v4_sv 256 8 1000 "" \
      >>"$FINE/logs/jina_v4_sv_one_positive_q320_d256_test.log" 2>&1
  ) & pids+=("$!")
  (
    train_qwen 3 "$(cpu_range 3 8)" 30403 multi_positive 2 0.05 512 \
      qwen-multi-positive-q320-d512 "$MULTI_POSITIVE_KD" \
      >>"$FINE/logs/qwen_multi_positive_q320_d512.log" 2>&1
    eval_checkpoints 3 "$(cpu_range 3 8)" 30503 qwen-multi-positive-q320-d512 dense 512 128 10000 "$qwen_extra" \
      >>"$FINE/logs/qwen_multi_positive_q320_d512_test.log" 2>&1
    eval_checkpoints 3 "$(cpu_range 3 8)" 30504 qwen-one-positive-q320-d256 dense 256 256 50000 "$qwen_extra" \
      >>"$FINE/logs/qwen_one_positive_q320_d256_test.log" 2>&1
    eval_checkpoints 3 "$(cpu_range 3 8)" 30505 qwen-one-positive-q320-d512 dense 512 128 10000 "$qwen_extra" \
      >>"$FINE/logs/qwen_one_positive_q320_d512_test.log" 2>&1
  ) & pids+=("$!")
  (
    train_jina 4 "$(cpu_range 4 8)" 30404 single multi_positive 2 0.05 3e-7 512 \
      jina-v4-sv-multi-positive-q320-d512 "$MULTI_POSITIVE_KD" \
      >>"$FINE/logs/jina_v4_sv_multi_positive_q320_d512.log" 2>&1
    eval_checkpoints 4 "$(cpu_range 4 8)" 30506 jina-v4-sv-multi-positive-q320-d512 jina_v4_sv 512 8 1000 "" \
      >>"$FINE/logs/jina_v4_sv_multi_positive_q320_d512_test.log" 2>&1
  ) & pids+=("$!")
  (
    train_jina 5 "$(cpu_range 5 8)" 30405 single one_positive 1 1.0 3e-7 512 \
      jina-v4-sv-one-positive-q320-d512 "$ONE_POSITIVE_KD" \
      >>"$FINE/logs/jina_v4_sv_one_positive_q320_d512.log" 2>&1
    eval_checkpoints 5 "$(cpu_range 5 8)" 30507 jina-v4-sv-one-positive-q320-d512 jina_v4_sv 512 8 1000 "" \
      >>"$FINE/logs/jina_v4_sv_one_positive_q320_d512_test.log" 2>&1
  ) & pids+=("$!")
  (
    train_jina 6 "$(cpu_range 6 8)" 30406 joint multi_positive 2 0.05 3e-7 512 \
      jina-v4-joint-multi-positive-q320-d512 "$MULTI_POSITIVE_KD" \
      >>"$FINE/logs/jina_v4_joint_multi_positive_q320_d512.log" 2>&1
    eval_checkpoints 6 "$(cpu_range 6 8)" 30508 jina-v4-joint-multi-positive-q320-d512 jina_v4_sv 512 8 1000 "" \
      jina-v4-joint-multi-positive-q320-d512-sv \
      >>"$FINE/logs/jina_v4_joint_multi_positive_q320_d512_sv_test.log" 2>&1
    eval_checkpoints 6 "$(cpu_range 6 8)" 30509 jina-v4-joint-multi-positive-q320-d512 jina_v4_mv 512 8 1000 "" \
      jina-v4-joint-multi-positive-q320-d512-mv \
      >>"$FINE/logs/jina_v4_joint_multi_positive_q320_d512_mv_test.log" 2>&1
  ) & pids+=("$!")
  (
    train_jina 7 "$(cpu_range 7 8)" 30407 joint one_positive 1 1.0 3e-7 512 \
      jina-v4-joint-one-positive-q320-d512 "$ONE_POSITIVE_KD" \
      >>"$FINE/logs/jina_v4_joint_one_positive_q320_d512.log" 2>&1
    eval_checkpoints 7 "$(cpu_range 7 8)" 30510 jina-v4-joint-one-positive-q320-d512 jina_v4_sv 512 8 1000 "" \
      jina-v4-joint-one-positive-q320-d512-sv \
      >>"$FINE/logs/jina_v4_joint_one_positive_q320_d512_sv_test.log" 2>&1
    eval_checkpoints 7 "$(cpu_range 7 8)" 30511 jina-v4-joint-one-positive-q320-d512 jina_v4_mv 512 8 1000 "" \
      jina-v4-joint-one-positive-q320-d512-mv \
      >>"$FINE/logs/jina_v4_joint_one_positive_q320_d512_mv_test.log" 2>&1
  ) & pids+=("$!")
  wait_all "${pids[@]}"
}

mkdir -p "$FINE/logs"
run_pipelines
export GPU_A=0 GPU_B=7
source "$ROOT/experiments/run_zeroshot_then_finetune.sh" >/dev/null
summarize_finetuning
