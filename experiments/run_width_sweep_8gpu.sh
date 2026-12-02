#!/usr/bin/env bash
# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PYTHON_BIN:-$ROOT/.venv/bin/python}"
RESULTS="$ROOT/results"
SWEEP="$RESULTS/output_andor/test_length_sweep"
FINE="$RESULTS/fine-tuning"
ZERO="$RESULTS/zero-shot/width-sweep"
RUN="$RESULTS/width-sweep-experiments"
KD_ROOT="$FINE/training-data/jina-v4-joint-multi-positive-width-sweep"
CHECKPOINT_ROOT="$FINE/checkpoints/jina-v4-joint-multi-positive-width-sweep"
EVAL_ROOT="$FINE/test-full-checkpoint-evaluations/jina-v4-joint-multi-positive-width-sweep"
TRAIN_WIDTHS=(mean_5_5 mean_6_5 mean_7_5 mean_8_5 mean_9_5 mean_10_5 mean_11_5)
TEST_WIDTHS=(mean_3_5 mean_4_5 mean_5_5 mean_6_5 mean_7_5 mean_8_5 mean_9_5 mean_10_5 mean_11_5)
CHECKPOINT_STEPS=(1000 2000 3000 4000 5000 6000 6250)
QWEN_PREFIX=$'Instruct: Given a shopping request that lists required product attributes, retrieve product descriptions that satisfy all of them.\nQuery: '

cpu_range() {
  local index="$1" total
  total="$(nproc)"
  printf '%d-%d' "$((index * total / 8))" "$(((index + 1) * total / 8 - 1))"
}

validate_inputs() {
  [[ -x "$PY" && -s "$SWEEP/COMPLETE" && -s "$SWEEP/corpus/documents.jsonl" ]]
  local width
  for width in "${TEST_WIDTHS[@]}"; do
    [[ -s "$SWEEP/$width/test/queries.jsonl" && -s "$SWEEP/$width/test/qrels.tsv" ]]
  done
  for width in "${TRAIN_WIDTHS[@]}"; do
    [[ -s "$SWEEP/$width/train/queries_train.jsonl" && -s "$SWEEP/$width/train/qrels_train.tsv" ]]
  done
}

validate_kd() {
  local kd="$1"
  "$PY" - "$kd" <<'PY' || return
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
expected = {"queries.jsonl": 800, "corpus.jsonl": 50_000, "train.jsonl": 200_000}
for name, count in expected.items():
    with (root / name).open() as source:
        rows = sum(1 for line in source if json.loads(line) is not None)
    assert rows == count
PY
}

prepare_kd() {
  local width="$1" kd="$KD_ROOT/$width"
  mkdir -p "$kd"
  (
    flock 9
    if [[ -s "$kd/COMPLETE" ]] && validate_kd "$kd"; then
      echo "skip complete KD $width"
      exit 0
    fi
    rm -f "$kd/COMPLETE"
    "$PY" "$ROOT/training/build_kd_training.py" \
      --queries "$SWEEP/$width/train/queries_train.jsonl" \
      --corpus "$SWEEP/corpus/documents.jsonl" \
      --qrels "$SWEEP/$width/train/qrels_train.tsv" \
      --output "$kd" \
      --positives-per-sample 2 \
      --negatives-per-sample 30 \
      --samples-per-query 250 \
      --seed 42 || exit
    validate_kd "$kd" || exit
    printf 'complete\n' >"$kd/COMPLETE"
  ) 9>"$kd/.build.lock"
}

prepare_all_kd() {
  local width status=0
  for width in "${TRAIN_WIDTHS[@]}"; do
    prepare_kd "$width" || status=1
  done
  return "$status"
}

checkpoint_valid() {
  local checkpoint="$1"
  [[ -s "$checkpoint/COMPLETE" \
    && -s "$checkpoint/config.json" \
    && -s "$checkpoint/retrieval_adapter.pt" \
    && -s "$checkpoint/training_state.pt" ]]
}

training_complete() {
  local output="$1" step
  [[ -s "$output/COMPLETE" ]] || return
  for step in "${CHECKPOINT_STEPS[@]}"; do
    checkpoint_valid "$output/checkpoint-$step" || return
  done
}

repair_resume_checkpoint() {
  local output="$1" previous="" step
  for step in "${CHECKPOINT_STEPS[@]}"; do
    if ! checkpoint_valid "$output/checkpoint-$step"; then
      printf '%s' "$previous"
      return
    fi
    previous="$output/checkpoint-$step"
  done
  printf '%s' "$previous"
}

invalidate_checkpoints_after() {
  local output="$1" resume="$2" width="$3" resume_step=0 step rolling marker
  if [[ -n "$resume" ]]; then
    resume_step="${resume##*-}"
  fi
  for step in "${CHECKPOINT_STEPS[@]}"; do
    if (( step > resume_step )); then
      rm -f "$output/checkpoint-$step/COMPLETE"
      for marker in "$EVAL_ROOT/$width"/*/*/"checkpoint-$step"/COMPLETE; do
        [[ -e "$marker" ]] || continue
        rm -f "$marker"
      done
    fi
  done
  for rolling in "$output"/checkpoint-rolling-*; do
    [[ -d "$rolling" ]] || continue
    rm -f "$rolling/COMPLETE"
  done
}

train_width() {
  local gpu="$1" cpus="$2" width="$3"
  local output="$CHECKPOINT_ROOT/$width" resume=latest
  mkdir -p "$output"
  (
    flock 9
    if training_complete "$output"; then
      echo "skip complete training $width"
      exit 0
    fi
    if [[ -s "$output/COMPLETE" ]]; then
      resume="$(repair_resume_checkpoint "$output")"
      invalidate_checkpoints_after "$output" "$resume" "$width"
      rm -f "$output/COMPLETE"
      echo "repair training $width from ${resume:-base model}"
    fi
    taskset -c "$cpus" env \
      CUDA_VISIBLE_DEVICES="$gpu" GPUS="$gpu" NPROC=1 MASTER_PORT="$((31000 + gpu))" \
      OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=true \
      REPRESENTATION=joint LOSS=multi_positive NUM_POSITIVES=2 \
      KD_DIR="$KD_ROOT/$width" OUT="$output" REBUILD_DATA=0 \
      TEMPERATURE=0.05 LEARNING_RATE=3e-7 WEIGHT_DECAY=0.01 WARMUP_STEPS=313 \
      BATCH_SIZE=1 GRAD_ACCUM=32 MAX_STEPS=6250 \
      SAVE_EVERY=1000 ROLLING_SAVE_EVERY=20 \
      QUERY_LENGTH=320 DOCUMENT_LENGTH=512 RESUME_FROM_CHECKPOINT="$resume" \
      bash "$ROOT/training/run_jina_finetune.sh"
    training_complete "$output"
  ) 9>"$output/.train.lock"
}

validate_evaluation_outputs() {
  local output="$1"
  "$PY" - "$output" <<'PY' || return
import json
import sys
from pathlib import Path

output = Path(sys.argv[1])
metrics = json.loads((output / "metrics.json").read_text())
assert all(key in metrics for key in ("recall@2", "recall@10", "recall@100"))
rankings = output / "rankings.csv"
assert rankings.stat().st_size > 0
with rankings.open() as source:
    assert source.readline().rstrip("\n") == "query_id,rank,document_id,score"
PY
}

validate_evaluation() {
  local output="$1"
  validate_evaluation_outputs "$output" || return
  "$PY" - "$output" <<'PY' || return
import json
import sys
from pathlib import Path

output = Path(sys.argv[1])
marker = json.loads((output / "COMPLETE").read_text())
rankings = output / "rankings.csv"
assert marker == {
    "ranking_rows": 50_000_001,
    "ranking_bytes": rankings.stat().st_size,
}
PY
}

finalize_evaluation() {
  local output="$1" rows bytes
  validate_evaluation_outputs "$output" || return
  rows="$(wc -l < "$output/rankings.csv")"
  [[ "$rows" -eq 50000001 ]] || return
  bytes="$(stat -c %s "$output/rankings.csv")"
  printf '{"ranking_rows":50000001,"ranking_bytes":%s}\n' "$bytes" >"$output/COMPLETE"
}

eval_one() {
  local gpu="$1" cpus="$2" train_width="$3" head="$4" test_width="$5" step="$6"
  local encoder="jina_v4_$head"
  local checkpoint="$CHECKPOINT_ROOT/$train_width/checkpoint-$step"
  local output="$EVAL_ROOT/$train_width/$head/$test_width/checkpoint-$step"
  mkdir -p "$output"
  (
    flock 9
    if [[ -s "$output/COMPLETE" ]]; then
      if validate_evaluation "$output"; then
        echo "skip complete evaluation $train_width $head $test_width step=$step"
        exit 0
      fi
      rm -f "$output/COMPLETE"
    fi
    taskset -c "$cpus" env \
      CUDA_VISIBLE_DEVICES="$gpu" NPROC=1 MASTER_PORT="$((32000 + gpu))" \
      OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=true RESULTS_ROOT="$RESULTS" \
      bash "$ROOT/eval/run_eval.sh" \
      --encoder "$encoder" \
      --model "$checkpoint" \
      --queries "$SWEEP/$test_width/test/queries.jsonl" \
      --corpus "$SWEEP/corpus/documents.jsonl" \
      --qrels "$SWEEP/$test_width/test/qrels.tsv" \
      --text-field natural_text \
      --query-length 320 \
      --doc-length 512 \
      --encode-batch-size 8 \
      --doc-chunk-size 1000 \
      --score-query-batch-size 64 \
      --score-doc-batch-size 4096 \
      --score-dtype fp32 \
      --ks "1 2 5 10 50 100" \
      --ranking-depth 0 \
      --seed 0 \
      --output "$output" || exit
    finalize_evaluation "$output" || exit
  ) 9>"$output/.eval.lock"
}

training_pipeline() {
  local gpu="$1" width="$2" cpus status=0 step head test_width
  cpus="$(cpu_range "$gpu")"
  prepare_kd "$width" || return
  train_width "$gpu" "$cpus" "$width" || return
  for step in "${CHECKPOINT_STEPS[@]}"; do
    [[ -s "$CHECKPOINT_ROOT/$width/checkpoint-$step/COMPLETE" ]] || {
      echo "missing checkpoint $width step=$step" >&2
      status=1
      continue
    }
    for head in sv mv; do
      for test_width in "${TEST_WIDTHS[@]}"; do
        eval_one "$gpu" "$cpus" "$width" "$head" "$test_width" "$step" || status=1
      done
    done
  done
  return "$status"
}

zero_eval() {
  local family="$1" slug="$2" encoder="$3" model="$4"
  local encode_batch="$5" doc_chunk="$6" doc_length="$7"
  shift 7
  local test_width output cpus
  cpus="$(cpu_range 7)"
  for test_width in "${TEST_WIDTHS[@]}"; do
    output="$ZERO/models/$family/$slug/$test_width"
    mkdir -p "$output"
    (
      flock 9
      if [[ -s "$output/COMPLETE" ]]; then
        if validate_evaluation "$output"; then
          echo "skip complete zero-shot $slug $test_width"
          exit 0
        fi
        rm -f "$output/COMPLETE"
      fi
      taskset -c "$cpus" env \
        CUDA_VISIBLE_DEVICES=7 NPROC=1 MASTER_PORT=32007 \
        OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=true RESULTS_ROOT="$RESULTS" \
        bash "$ROOT/eval/run_eval.sh" \
        --encoder "$encoder" \
        --model "$model" \
        --queries "$SWEEP/$test_width/test/queries.jsonl" \
        --corpus "$SWEEP/corpus/documents.jsonl" \
        --qrels "$SWEEP/$test_width/test/qrels.tsv" \
        --text-field natural_text \
        --query-length 320 \
        --doc-length "$doc_length" \
        --encode-batch-size "$encode_batch" \
        --doc-chunk-size "$doc_chunk" \
        --score-query-batch-size 64 \
        --score-doc-batch-size 4096 \
        --score-dtype fp32 \
        --ks "1 2 5 10 50 100" \
        --ranking-depth 0 \
        --seed 0 \
        --output "$output" \
        "$@" || exit
      finalize_evaluation "$output" || exit
    ) 9>"$output/.eval.lock" || return
  done
}

zero_shot_pipeline() {
  local status=0
  zero_eval single-vector qwen3-embedding-0.6b dense Qwen/Qwen3-Embedding-0.6B \
    256 50000 256 --query-prefix "$QWEN_PREFIX" || status=1
  zero_eval single-vector qwen3-embedding-4b dense Qwen/Qwen3-Embedding-4B \
    64 10000 256 --query-prefix "$QWEN_PREFIX" || status=1
  zero_eval single-vector snowflake-arctic-embed-l-v2 dense \
    Snowflake/snowflake-arctic-embed-l-v2.0 256 50000 256 \
    --query-prefix "query: " || status=1
  zero_eval single-vector jina-embeddings-v4-sv jina_v4_sv \
    jinaai/jina-embeddings-v4 8 1000 256 || status=1
  zero_eval multi-vector gte-moderncolbert-v1 colbert \
    lightonai/GTE-ModernColBERT-v1 64 2000 256 || status=1
  zero_eval multi-vector jina-embeddings-v4-mv jina_v4_mv \
    jinaai/jina-embeddings-v4 8 1000 256 || status=1
  return "$status"
}

summarize_results() {
  "$PY" - "$ZERO" "$EVAL_ROOT" <<'PY'
import json
import sys
from pathlib import Path

zero, fine = map(Path, sys.argv[1:])
zero_lines = [
    "# Width-sweep zero-shot results", "",
    "| Family | Model | Test width | R@2 | R@10 | R@100 |",
    "|---|---|---:|---:|---:|---:|",
]
for path in sorted(zero.glob("models/*/*/*/metrics.json")):
    family, model, width = path.parts[-4:-1]
    metrics = json.loads(path.read_text())
    zero_lines.append(
        f"| {family} | {model} | {width} | {metrics['recall@2']:.6f} | "
        f"{metrics['recall@10']:.6f} | {metrics['recall@100']:.6f} |"
    )
zero.mkdir(parents=True, exist_ok=True)
(zero / "RESULTS.md").write_text("\n".join(zero_lines) + "\n")

fine_lines = [
    "# Jina joint width-sweep results", "",
    "| Train width | Head | Test width | Checkpoint | R@2 | R@10 | R@100 |",
    "|---|---|---|---:|---:|---:|---:|",
]
for path in sorted(fine.glob("*/*/*/checkpoint-*/metrics.json")):
    train_width, head, test_width, checkpoint = path.parts[-5:-1]
    metrics = json.loads(path.read_text())
    fine_lines.append(
        f"| {train_width} | {head} | {test_width} | {checkpoint} | "
        f"{metrics['recall@2']:.6f} | {metrics['recall@10']:.6f} | "
        f"{metrics['recall@100']:.6f} |"
    )
fine.mkdir(parents=True, exist_ok=True)
(fine / "RESULTS.md").write_text("\n".join(fine_lines) + "\n")
PY
}

verify_complete() {
  local missing=0 width step head test_width family slug family_slug output
  for width in "${TRAIN_WIDTHS[@]}"; do
    training_complete "$CHECKPOINT_ROOT/$width" || missing=$((missing + 1))
    for step in "${CHECKPOINT_STEPS[@]}"; do
      for head in sv mv; do
        for test_width in "${TEST_WIDTHS[@]}"; do
          output="$EVAL_ROOT/$width/$head/$test_width/checkpoint-$step"
          if [[ ! -s "$output/COMPLETE" ]] || ! validate_evaluation "$output" >/dev/null 2>&1; then
            missing=$((missing + 1))
          fi
        done
      done
    done
  done
  for family_slug in \
    single-vector/qwen3-embedding-0.6b \
    single-vector/qwen3-embedding-4b \
    single-vector/snowflake-arctic-embed-l-v2 \
    single-vector/jina-embeddings-v4-sv \
    multi-vector/gte-moderncolbert-v1 \
    multi-vector/jina-embeddings-v4-mv
  do
    family="${family_slug%/*}"
    slug="${family_slug#*/}"
    for test_width in "${TEST_WIDTHS[@]}"; do
      output="$ZERO/models/$family/$slug/$test_width"
      if [[ ! -s "$output/COMPLETE" ]] || ! validate_evaluation "$output" >/dev/null 2>&1; then
        missing=$((missing + 1))
      fi
    done
  done
  [[ "$missing" -eq 0 ]] || {
    echo "$missing required artifacts are missing." >&2
    return 1
  }
  printf 'complete\n' >"$RUN/COMPLETE"
}

wait_all() {
  local status=0 pid
  for pid in "$@"; do
    wait "$pid" || status=1
  done
  return "$status"
}

describe() {
  cat <<EOF
Seven GPU pipelines:
  GPUs 0-6: Jina v4 joint multi-positive InfoNCE, train widths 5.5-11.5.
  Each run: 200,000 rows, 6,250 steps, q320/d512, LR 3e-7, batch 1 x accum 32.
  Milestones: 1,000-6,000 and 6,250; rotating recovery checkpoint every 20 steps.
  After training: 7 checkpoints x 2 heads x 9 test widths per GPU.
GPU 7:
  6 zero-shot model/head settings x 9 test widths = 54 evaluations.
All evaluations save full 50,000-document rankings.
Expected total evaluations: 936; estimated ranking storage: about 1.8 TiB.
EOF
}

main() {
  validate_inputs
  describe
  if [[ "${DRY_RUN:-0}" == 1 ]]; then
    exit 0
  fi
  if [[ "${PREPARE_ONLY:-0}" == 1 ]]; then
    prepare_all_kd
    echo "All seven KD datasets are complete."
    exit 0
  fi
  [[ "$(nvidia-smi -L | wc -l)" -ge 8 ]] || {
    echo "This launcher requires at least 8 GPUs." >&2
    exit 2
  }

  mkdir -p "$RUN/logs" "$ZERO/models" "$EVAL_ROOT"
  rm -f "$RUN/COMPLETE"
  local pids=() gpu status=0
  for gpu in "${!TRAIN_WIDTHS[@]}"; do
    training_pipeline "$gpu" "${TRAIN_WIDTHS[$gpu]}" \
      >"$RUN/logs/train_${TRAIN_WIDTHS[$gpu]}.log" 2>&1 &
    pids+=("$!")
  done
  zero_shot_pipeline >"$RUN/logs/zero_shot.log" 2>&1 &
  pids+=("$!")

  wait_all "${pids[@]}" || status=1
  summarize_results
  verify_complete || status=1
  [[ "$status" -eq 0 ]] || {
    echo "The batch finished with incomplete work; rerun to resume and fill gaps." >&2
    exit 1
  }
  echo "All width-sweep training and evaluation work completed."
}

main "$@"
