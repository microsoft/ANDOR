#!/usr/bin/env bash
# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PYTHON_BIN:-$ROOT/.venv/bin/python}"
RESULTS="$ROOT/results"
SWEEP="$RESULTS/output_andor/test_length_sweep"
CHECKPOINTS="$RESULTS/fine-tuning/checkpoints"
EVALUATIONS="$RESULTS/fine-tuning/test-full-checkpoint-evaluations"
LOG_ROOT="$RESULTS/width-sweep-experiments/logs/checkpoint-eval-30gpu"

TRAIN_WIDTHS=(mean_5_5 mean_6_5 mean_7_5 mean_8_5 mean_9_5)
TEST_WIDTHS=(mean_3_5 mean_4_5 mean_5_5 mean_6_5 mean_7_5 mean_8_5 mean_9_5 mean_10_5 mean_11_5)
CHECKPOINT_STEPS=(1000 2000 3000 4000 5000 6000 6250)
QWEN_PREFIX=$'Instruct: Given a shopping request that lists required product attributes, retrieve product descriptions that satisfy all of them.\nQuery: '

TOTAL_WORKERS=30
WORKER_OFFSET="${WORKER_OFFSET:?Set WORKER_OFFSET to 0, 8, 16, or 24}"
GPU_IDS="${GPU_IDS:?Set GPU_IDS to the local comma-separated GPU IDs}"
MIN_FREE_GB="${MIN_FREE_GB:-200}"

IFS=, read -r -a GPUS <<<"$GPU_IDS"
case "$WORKER_OFFSET" in
  0|8|16) EXPECTED_GPUS=8 ;;
  24) EXPECTED_GPUS=6 ;;
  *) echo "WORKER_OFFSET must be 0, 8, 16, or 24." >&2; exit 2 ;;
esac
[[ "${#GPUS[@]}" -eq "$EXPECTED_GPUS" ]] || {
  echo "WORKER_OFFSET=$WORKER_OFFSET requires $EXPECTED_GPUS GPU IDs." >&2
  exit 2
}
declare -A SEEN_GPUS=()
for gpu in "${GPUS[@]}"; do
  [[ "$gpu" =~ ^[0-9]+$ && -z "${SEEN_GPUS[$gpu]:-}" ]] || {
    echo "GPU_IDS must contain unique non-negative integers." >&2
    exit 2
  }
  SEEN_GPUS[$gpu]=1
done

cpu_range() {
  local index="$1" count="$2" total
  total="$(nproc)"
  printf '%d-%d' "$((index * total / count))" "$(((index + 1) * total / count - 1))"
}

checkpoint_path() {
  local family="$1" train_width="$2" step="$3"
  case "$family" in
    jina_*)
      printf '%s/jina-v4-joint-multi-positive-width-sweep/%s/checkpoint-%s' \
        "$CHECKPOINTS" "$train_width" "$step"
      ;;
    qwen)
      printf '%s/qwen3-embedding-0.6b-multi-positive-width-sweep/%s/checkpoints/checkpoint-%s' \
        "$CHECKPOINTS" "$train_width" "$step"
      ;;
    colbert)
      printf '%s/gte-moderncolbert-v1-multi-positive-width-sweep/%s/checkpoints/checkpoint-%s' \
        "$CHECKPOINTS" "$train_width" "$step"
      ;;
    snowflake)
      printf '%s/snowflake-arctic-embed-l-v2-multi-positive-width-sweep/%s/checkpoints/checkpoint-%s' \
        "$CHECKPOINTS" "$train_width" "$step"
      ;;
  esac
}

checkpoint_valid() {
  local family="$1" checkpoint="$2"
  if [[ "$family" == jina_* ]]; then
    [[ -s "$checkpoint/COMPLETE" \
      && -s "$checkpoint/config.json" \
      && -s "$checkpoint/retrieval_adapter.pt" \
      && -s "$checkpoint/training_state.pt" ]]
  else
    [[ -s "$checkpoint/config.json" \
      && -s "$checkpoint/model.safetensors" \
      && -s "$checkpoint/trainer_state.json" ]]
  fi
}

family_settings() {
  local family="$1"
  EXTRA_ARGS=()
  QUERY_PREFIX=
  case "$family" in
    jina_sv)
      SLUG=jina-v4-joint-multi-positive-width-sweep
      HEAD=sv
      ENCODER=jina_v4_sv
      ENCODE_BATCH=8
      DOC_CHUNK=1000
      ;;
    jina_mv)
      SLUG=jina-v4-joint-multi-positive-width-sweep
      HEAD=mv
      ENCODER=jina_v4_mv
      ENCODE_BATCH=8
      DOC_CHUNK=1000
      ;;
    qwen)
      SLUG=qwen3-embedding-0.6b-multi-positive-width-sweep
      HEAD=sv
      ENCODER=dense
      ENCODE_BATCH=128
      DOC_CHUNK=10000
      QUERY_PREFIX="$QWEN_PREFIX"
      EXTRA_ARGS=(--query-prefix "$QUERY_PREFIX")
      ;;
    colbert)
      SLUG=gte-moderncolbert-v1-multi-positive-width-sweep
      HEAD=mv
      ENCODER=colbert
      ENCODE_BATCH=64
      DOC_CHUNK=2000
      ;;
    snowflake)
      SLUG=snowflake-arctic-embed-l-v2-multi-positive-width-sweep
      HEAD=sv
      ENCODER=dense
      ENCODE_BATCH=128
      DOC_CHUNK=10000
      QUERY_PREFIX="query: "
      EXTRA_ARGS=(--query-prefix "$QUERY_PREFIX")
      ;;
  esac
}

validate_evaluation() {
  local output="$1" requested_depth="$2" encoder="$3" checkpoint="$4"
  local queries="$5" qrels="$6" encode_batch="$7" doc_chunk="$8" query_prefix="$9"
  local marker="${10:-$output/COMPLETE}"
  "$PY" - "$output" "$requested_depth" "$encoder" "$checkpoint" \
    "$queries" "$SWEEP/corpus/documents.jsonl" "$qrels" \
    "$encode_batch" "$doc_chunk" "$query_prefix" "$marker" <<'PY'
import json
import sys
from pathlib import Path

output = Path(sys.argv[1])
requested_depth = int(sys.argv[2])
def require(condition, message):
    if not condition:
        raise ValueError(message)

expected = {
    "encoder": sys.argv[3],
    "model": sys.argv[4],
    "queries": sys.argv[5],
    "corpus": sys.argv[6],
    "qrels": sys.argv[7],
    "encode_batch_size": int(sys.argv[8]),
    "doc_chunk_size": int(sys.argv[9]),
    "query_prefix": sys.argv[10],
    "document_prefix": "",
    "text_field": "natural_text",
    "query_length": 320,
    "doc_length": 512,
    "query_expansion": True,
    "score_query_batch_size": 64,
    "score_doc_batch_size": 4096,
    "score_dtype": "fp32",
    "world_size": 1,
    "ks": [1, 2, 5, 10, 50, 100],
}
metrics = json.loads((output / "metrics.json").read_text())
require(
    all(key in metrics for key in ("recall@2", "recall@10", "recall@100")),
    "missing required metrics",
)
config = json.loads((output / "run_config.json").read_text())
for key, value in expected.items():
    require(config[key] == value, (key, config[key], value))
marker = json.loads(Path(sys.argv[11]).read_text())
rankings = output / "rankings.csv"
with rankings.open() as source:
    require(
        source.readline().rstrip("\n") == "query_id,rank,document_id,score",
        "invalid rankings header",
    )

allowed = {(0, 50_000_001)}
if requested_depth == 100:
    allowed.add((100, 100_001))
actual = (int(config["ranking_depth"]), int(marker["ranking_rows"]))
require(actual in allowed, (actual, allowed))
require(
    marker["ranking_bytes"] == rankings.stat().st_size,
    "ranking byte count mismatch",
)
PY
}

finalize_evaluation() {
  local output="$1" depth="$2" encoder="$3" checkpoint="$4"
  local queries="$5" qrels="$6" encode_batch="$7" doc_chunk="$8" query_prefix="$9"
  local expected_rows rows bytes
  if [[ "$depth" -eq 0 ]]; then
    expected_rows=50000001
  else
    expected_rows=100001
  fi
  [[ -s "$output/metrics.json" \
    && -s "$output/run_config.json" \
    && -s "$output/rankings.csv" ]] || return 1
  rows="$(wc -l <"$output/rankings.csv")" || return 1
  [[ "$rows" -eq "$expected_rows" ]] || return 1
  bytes="$(stat -c %s "$output/rankings.csv")" || return 1
  printf '{"ranking_rows":%s,"ranking_bytes":%s}\n' \
    "$expected_rows" "$bytes" >"$output/COMPLETE.tmp"
  if ! validate_evaluation "$output" "$depth" "$encoder" "$checkpoint" \
    "$queries" "$qrels" "$encode_batch" "$doc_chunk" "$query_prefix" \
    "$output/COMPLETE.tmp"; then
    rm -f "$output/COMPLETE.tmp"
    return 1
  fi
  mv "$output/COMPLETE.tmp" "$output/COMPLETE"
}

check_full_ranking_space() {
  local available minimum
  available="$(df --output=avail -B1 "$RESULTS" | tail -1)"
  minimum="$((MIN_FREE_GB * 1024 * 1024 * 1024))"
  if (( available < minimum )); then
    echo "Refusing full ranking with less than ${MIN_FREE_GB} GiB free." >&2
    return 1
  fi
}

eval_one() {
  local gpu="$1" cpus="$2" global_slot="$3" family="$4"
  local train_width="$5" test_width="$6" step="$7" step_index="$8"
  local checkpoint output depth port queries qrels
  family_settings "$family"
  checkpoint="$(checkpoint_path "$family" "$train_width" "$step")"
  checkpoint_valid "$family" "$checkpoint" || {
    echo "Invalid checkpoint: $checkpoint" >&2
    return 1
  }

  output="$EVALUATIONS/$SLUG/$train_width/$HEAD/$test_width/checkpoint-$step"
  queries="$SWEEP/$test_width/test/queries.jsonl"
  qrels="$SWEEP/$test_width/test/qrels.tsv"
  depth=100
  [[ "$step" -eq 6250 ]] && depth=0
  port="$((35000 + global_slot * 10 + step_index))"
  mkdir -p "$output"

  (
    flock 9
    if [[ -s "$output/COMPLETE" ]] && validate_evaluation \
      "$output" "$depth" "$ENCODER" "$checkpoint" "$queries" "$qrels" \
      "$ENCODE_BATCH" "$DOC_CHUNK" "$QUERY_PREFIX"; then
      echo "skip $family $train_width $test_width checkpoint-$step"
      exit 0
    fi
    rm -f "$output/COMPLETE"
    if [[ "$depth" -eq 0 ]] && ! check_full_ranking_space; then
      exit 1
    fi

    echo "start $family $train_width $test_width checkpoint-$step gpu=$gpu"
    if ! taskset -c "$cpus" env \
      CUDA_VISIBLE_DEVICES="$gpu" NPROC=1 MASTER_PORT="$port" \
      OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=true RESULTS_ROOT="$RESULTS" \
      bash "$ROOT/eval/run_eval.sh" \
      --encoder "$ENCODER" \
      --model "$checkpoint" \
      --queries "$queries" \
      --corpus "$SWEEP/corpus/documents.jsonl" \
      --qrels "$qrels" \
      --text-field natural_text \
      --query-length 320 \
      --doc-length 512 \
      --query-expansion \
      --encode-batch-size "$ENCODE_BATCH" \
      --doc-chunk-size "$DOC_CHUNK" \
      --score-query-batch-size 64 \
      --score-doc-batch-size 4096 \
      --score-dtype fp32 \
      --ks "1 2 5 10 50 100" \
      --ranking-depth "$depth" \
      --seed 0 \
      --output "$output" \
      "${EXTRA_ARGS[@]}" >"$output/eval.log" 2>&1; then
      rm -f "$output/COMPLETE"
      exit 1
    fi
    if ! finalize_evaluation "$output" "$depth" "$ENCODER" "$checkpoint" \
      "$queries" "$qrels" "$ENCODE_BATCH" "$DOC_CHUNK" "$QUERY_PREFIX"; then
      rm -f "$output/COMPLETE"
      exit 1
    fi
    echo "done $family $train_width $test_width checkpoint-$step"
  ) 9>"$output/.eval.lock"
}

run_lane() {
  local gpu="$1" cpus="$2" global_slot="$3" lane="$4"
  local family train_width test_width step status=0 index=0
  local pids=()
  IFS='|' read -r family train_width test_width <<<"$lane"
  echo "lane $family $train_width $test_width gpu=$gpu"
  for step in "${CHECKPOINT_STEPS[@]}"; do
    eval_one "$gpu" "$cpus" "$global_slot" "$family" \
      "$train_width" "$test_width" "$step" "$index" &
    pids+=("$!")
    ((index += 1))
  done
  for index in "${pids[@]}"; do
    wait "$index" || status=1
  done
  return "$status"
}

build_lanes() {
  local family train_width test_width
  LANES=()
  for family in jina_sv jina_mv qwen colbert snowflake; do
    for train_width in "${TRAIN_WIDTHS[@]}"; do
      for test_width in "${TEST_WIDTHS[@]}"; do
        LANES+=("$family|$train_width|$test_width")
      done
    done
  done
  [[ "${#LANES[@]}" -eq 225 ]]
}

worker() {
  local gpu="$1" local_index="$2" global_slot="$3" cpus lane_index status=0
  cpus="$(cpu_range "$local_index" "${#GPUS[@]}")"
  for ((lane_index = global_slot; lane_index < ${#LANES[@]}; lane_index += TOTAL_WORKERS)); do
    run_lane "$gpu" "$cpus" "$global_slot" "${LANES[$lane_index]}" || status=1
  done
  return "$status"
}

main() {
  local width index gpu global_slot status=0
  local pids=()
  if [[ ! -x "$PY" ]]; then
    echo "Python executable is missing: $PY" >&2
    exit 2
  fi
  if [[ ! -s "$SWEEP/COMPLETE" || ! -s "$SWEEP/corpus/documents.jsonl" ]]; then
    echo "Width-sweep dataset is incomplete: $SWEEP" >&2
    exit 2
  fi
  for width in "${TEST_WIDTHS[@]}"; do
    if [[ ! -s "$SWEEP/$width/test/queries.jsonl" \
      || ! -s "$SWEEP/$width/test/qrels.tsv" ]]; then
      echo "Missing test inputs for $width" >&2
      exit 2
    fi
  done
  mkdir -p "$LOG_ROOT"
  build_lanes

  echo "workers=${#GPUS[@]} offset=$WORKER_OFFSET total_workers=$TOTAL_WORKERS"
  for index in "${!GPUS[@]}"; do
    gpu="${GPUS[$index]}"
    global_slot="$((WORKER_OFFSET + index))"
    worker "$gpu" "$index" "$global_slot" \
      >"$LOG_ROOT/worker-$global_slot.log" 2>&1 &
    pids+=("$!")
  done
  for index in "${pids[@]}"; do
    wait "$index" || status=1
  done
  [[ "$status" -eq 0 ]] || {
    echo "One or more evaluation lanes failed; rerun the same batch to resume." >&2
    exit 1
  }
  echo "Evaluation batch offset=$WORKER_OFFSET completed."
}

main "$@"
