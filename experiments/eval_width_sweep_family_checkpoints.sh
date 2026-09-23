#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PYTHON_BIN:-$ROOT/.venv/bin/python}"
RESULTS="${RESULTS_ROOT:-$ROOT/results}"
SWEEP="$RESULTS/output_andor/test_length_sweep"
CHECKPOINTS="$RESULTS/fine-tuning/checkpoints"
EVALUATIONS="$RESULTS/fine-tuning/test-full-checkpoint-evaluations"

EVAL_FAMILY="${EVAL_FAMILY:?Set EVAL_FAMILY}"
GPU_IDS="${GPU_IDS:?Set GPU_IDS to comma-separated local GPU IDs}"
SAVE_RANKINGS="${SAVE_RANKINGS:-0}"
DRY_RUN="${DRY_RUN:-0}"
SHARE_TEST_WIDTHS="${SHARE_TEST_WIDTHS:-0}"
JINA_SLUG="${JINA_SLUG:-jina-v4-joint-multi-positive-hardneg-width-sweep}"
CHECKPOINT_STEPS_CSV="${CHECKPOINT_STEPS_CSV:-1000,2000,3000,4000,5000,6000,6250}"
REQUIRE_COMPLETE_TRAIN_WIDTHS="${REQUIRE_COMPLETE_TRAIN_WIDTHS:-0}"
TRAIN_WIDTHS=(mean_5_5 mean_6_5 mean_7_5 mean_8_5 mean_9_5)
TEST_WIDTHS=(mean_3_5 mean_4_5 mean_5_5 mean_6_5 mean_7_5 mean_8_5 mean_9_5 mean_10_5 mean_11_5)
QWEN_PREFIX=$'Instruct: Given a shopping request that lists required product attributes, retrieve product descriptions that satisfy all of them.\nQuery: '

IFS=, read -r -a GPUS <<<"$GPU_IDS"
IFS=, read -r -a CHECKPOINT_STEPS <<<"$CHECKPOINT_STEPS_CSV"
case "$EVAL_FAMILY" in
  qwen|snowflake|colbert|jina_sv|jina_mv) ;;
  *)
    echo "EVAL_FAMILY must be qwen, snowflake, colbert, jina_sv, or jina_mv." >&2
    exit 2
    ;;
esac
[[ "${#GPUS[@]}" -ge 1 && "${#GPUS[@]}" -le "${#TRAIN_WIDTHS[@]}" ]] || {
  echo "$EVAL_FAMILY evaluation requires between 1 and ${#TRAIN_WIDTHS[@]} GPUs." >&2
  exit 2
}
for step in "${CHECKPOINT_STEPS[@]}"; do
  [[ "$step" =~ ^[1-9][0-9]*$ ]] || {
    echo "CHECKPOINT_STEPS_CSV must contain positive integers." >&2
    exit 2
  }
done
[[ "$REQUIRE_COMPLETE_TRAIN_WIDTHS" == 0 \
  || "$REQUIRE_COMPLETE_TRAIN_WIDTHS" == 1 ]] || {
  echo "REQUIRE_COMPLETE_TRAIN_WIDTHS must be 0 or 1." >&2
  exit 2
}
if [[ "$REQUIRE_COMPLETE_TRAIN_WIDTHS" == 1 \
  && "$EVAL_FAMILY" != jina_sv && "$EVAL_FAMILY" != jina_mv ]]; then
  echo "REQUIRE_COMPLETE_TRAIN_WIDTHS is only supported for Jina evaluation." >&2
  exit 2
fi
if [[ -z "${TEST_CONCURRENCY:-}" ]]; then
  case "$EVAL_FAMILY" in
    colbert) TEST_CONCURRENCY=4 ;;
    jina_sv|jina_mv) TEST_CONCURRENCY=1 ;;
    *) TEST_CONCURRENCY="${#TEST_WIDTHS[@]}" ;;
  esac
fi
[[ "$TEST_CONCURRENCY" =~ ^[1-9][0-9]*$ \
  && "$TEST_CONCURRENCY" -le "${#TEST_WIDTHS[@]}" ]] || {
  echo "TEST_CONCURRENCY must be between 1 and ${#TEST_WIDTHS[@]}." >&2
  exit 2
}
[[ "$SAVE_RANKINGS" == 0 || "$SAVE_RANKINGS" == 1 ]] || {
  echo "SAVE_RANKINGS must be 0 or 1." >&2
  exit 2
}
[[ "$SHARE_TEST_WIDTHS" == 0 || "$SHARE_TEST_WIDTHS" == 1 ]] || {
  echo "SHARE_TEST_WIDTHS must be 0 or 1." >&2
  exit 2
}
if [[ "$SHARE_TEST_WIDTHS" == 1 && "$EVAL_FAMILY" != colbert ]]; then
  echo "SHARE_TEST_WIDTHS is only supported for ColBERT evaluation." >&2
  exit 2
fi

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

set_worker() {
  local index="$1"
  SCORE_QUERY_BATCH=64
  SCORE_DOC_BATCH=4096
  if [[ "$EVAL_FAMILY" == jina_sv || "$EVAL_FAMILY" == jina_mv ]]; then
    HEAD="${EVAL_FAMILY#jina_}"
    ENCODER="jina_v4_$HEAD"
    TRAIN_WIDTH="${TRAIN_WIDTHS[$index]}"
    SLUG="$JINA_SLUG"
    ENCODE_BATCH=8
    DOC_CHUNK=1000
    [[ "$EVAL_FAMILY" == jina_mv ]] && SCORE_DOC_BATCH=128
    EXTRA_ARGS=()
    return
  fi

  HEAD=sv
  TRAIN_WIDTH="${TRAIN_WIDTHS[$index]}"
  EXTRA_ARGS=()
  case "$EVAL_FAMILY" in
    qwen)
      SLUG=qwen3-embedding-0.6b-multi-positive-hardneg-width-sweep
      ENCODER=dense
      ENCODE_BATCH=128
      DOC_CHUNK=10000
      EXTRA_ARGS=(--query-prefix "$QWEN_PREFIX")
      ;;
    snowflake)
      SLUG=snowflake-arctic-embed-l-v2-multi-positive-hardneg-width-sweep
      ENCODER=dense
      ENCODE_BATCH=128
      DOC_CHUNK=10000
      EXTRA_ARGS=(--query-prefix "query: ")
      ;;
    colbert)
      SLUG=gte-moderncolbert-v1-one-positive-hardneg-normalized-width-sweep
      HEAD=mv
      ENCODER=colbert
      ENCODE_BATCH=64
      DOC_CHUNK=2000
      ;;
  esac
}

warm_jina_cache() {
  echo "Preparing the Jina v4 base-model cache before concurrent evaluation."
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    PYTHONPATH="$ROOT/models" "$PY" - <<'PY'
from huggingface_hub import snapshot_download
from jina import BASE_MODEL

snapshot_download(BASE_MODEL, local_files_only=True)
PY
}

checkpoint_path() {
  local train_width="$1" step="$2"
  case "$EVAL_FAMILY" in
    jina_sv|jina_mv)
      printf '%s/%s/%s/checkpoint-%s' \
        "$CHECKPOINTS" "$JINA_SLUG" "$train_width" "$step"
      ;;
    qwen)
      printf '%s/qwen3-embedding-0.6b-multi-positive-hardneg-width-sweep/%s/checkpoints/checkpoint-%s' \
        "$CHECKPOINTS" "$train_width" "$step"
      ;;
    snowflake)
      printf '%s/snowflake-arctic-embed-l-v2-multi-positive-hardneg-width-sweep/%s/checkpoints/checkpoint-%s' \
        "$CHECKPOINTS" "$train_width" "$step"
      ;;
    colbert)
      printf '%s/gte-moderncolbert-v1-one-positive-hardneg-normalized-width-sweep/%s/checkpoints/checkpoint-%s' \
        "$CHECKPOINTS" "$train_width" "$step"
      ;;
  esac
}

checkpoint_valid() {
  local checkpoint="$1"
  if [[ "$EVAL_FAMILY" == jina_sv || "$EVAL_FAMILY" == jina_mv ]]; then
    [[ -s "$checkpoint/COMPLETE" \
      && -s "$checkpoint/config.json" \
      && -s "$checkpoint/retrieval_adapter.pt" \
      && -s "$checkpoint/training_state.pt" ]]
  else
    [[ -s "$checkpoint/COMPLETE" \
      && -s "$checkpoint/config.json" \
      && -s "$checkpoint/model.safetensors" \
      && -s "$checkpoint/trainer_state.json" ]]
  fi
}

preflight_training_widths() {
  local train_width step checkpoint output_root
  for train_width in "${TRAIN_WIDTHS[@]}"; do
    output_root="$CHECKPOINTS/$JINA_SLUG/$train_width"
    if [[ ! -s "$output_root/COMPLETE" ]]; then
      echo "Incomplete training output: $output_root" >&2
      return 1
    fi
    for step in "${CHECKPOINT_STEPS[@]}"; do
      checkpoint="$(checkpoint_path "$train_width" "$step")"
      if ! checkpoint_valid "$checkpoint"; then
        echo "Invalid or incomplete checkpoint: $checkpoint" >&2
        return 1
      fi
    done
  done
}

validate_evaluation() {
  local output="$1" checkpoint="$2" queries="$3" qrels="$4" depth="$5"
  local marker="${6:-$output/COMPLETE}"
  local query_prefix=
  [[ "$EVAL_FAMILY" == qwen ]] && query_prefix="$QWEN_PREFIX"
  [[ "$EVAL_FAMILY" == snowflake ]] && query_prefix="query: "
  "$PY" - "$output" "$ENCODER" "$checkpoint" "$queries" \
    "$SWEEP/corpus/documents.jsonl" "$qrels" "$ENCODE_BATCH" "$DOC_CHUNK" \
    "$query_prefix" "$SAVE_RANKINGS" "$depth" "$marker" \
    "$SCORE_QUERY_BATCH" "$SCORE_DOC_BATCH" <<'PY'
import json
import sys
from pathlib import Path

output = Path(sys.argv[1])
save_rankings = bool(int(sys.argv[10]))
ranking_depth = int(sys.argv[11])
expected = {
    "encoder": sys.argv[2],
    "model": sys.argv[3],
    "queries": sys.argv[4],
    "corpus": sys.argv[5],
    "qrels": sys.argv[6],
    "encode_batch_size": int(sys.argv[7]),
    "doc_chunk_size": int(sys.argv[8]),
    "query_prefix": sys.argv[9],
    "document_prefix": "",
    "text_field": "natural_text",
    "query_length": 320,
    "doc_length": 512,
    "query_expansion": True,
    "score_query_batch_size": int(sys.argv[13]),
    "score_doc_batch_size": int(sys.argv[14]),
    "score_dtype": "fp32",
    "world_size": 1,
    "ks": [1, 2, 5, 10, 50, 100],
    "save_rankings": save_rankings,
    "ranking_depth": ranking_depth,
}
metrics = json.loads((output / "metrics.json").read_text())
for key in ("recall@2", "recall@10", "recall@100", "ndcg@100", "mrr"):
    if key not in metrics:
        raise ValueError(f"missing metric {key}")
config = json.loads((output / "run_config.json").read_text())
for key, value in expected.items():
    actual = config.get(key)
    if key == "score_doc_batch_size" and value == 128 and actual == 4096:
        continue
    if actual != value:
        raise ValueError((key, actual, value))
if not (output / "recall_metrics.csv").is_file():
    raise ValueError("missing recall_metrics.csv")
marker = json.loads(Path(sys.argv[12]).read_text())
if save_rankings:
    rankings = output / "rankings.csv"
    if not rankings.is_file() or not (output / "top_k.jsonl").is_file():
        raise ValueError("missing requested ranking artifacts")
    expected_rows = 50_000_001 if ranking_depth == 0 else 100_001
    if marker != {
        "save_rankings": True,
        "ranking_rows": expected_rows,
        "ranking_bytes": rankings.stat().st_size,
    }:
        raise ValueError(marker)
else:
    for name in ("rankings.csv", "top_k.jsonl", "rank-results"):
        if (output / name).exists():
            raise ValueError(f"unexpected ranking artifact: {name}")
    if marker != {"save_rankings": False}:
        raise ValueError(marker)
PY
}

finalize_evaluation() {
  local output="$1" checkpoint="$2" queries="$3" qrels="$4" depth="$5"
  local rows bytes
  if [[ "$SAVE_RANKINGS" == 1 ]]; then
    rows="$(wc -l <"$output/rankings.csv")"
    bytes="$(stat -c %s "$output/rankings.csv")"
    printf '{"save_rankings":true,"ranking_rows":%s,"ranking_bytes":%s}\n' \
      "$rows" "$bytes" >"$output/COMPLETE.tmp"
  else
    printf '{"save_rankings":false}\n' >"$output/COMPLETE.tmp"
  fi
  if ! validate_evaluation \
    "$output" "$checkpoint" "$queries" "$qrels" "$depth" \
    "$output/COMPLETE.tmp"; then
    rm -f "$output/COMPLETE.tmp"
    return 1
  fi
  mv "$output/COMPLETE.tmp" "$output/COMPLETE"
}

eval_one() {
  local gpu="$1" cpus="$2" train_width="$3" step="$4" test_width="$5"
  local checkpoint output queries qrels depth
  local ranking_args=() model_env=()
  checkpoint="$(checkpoint_path "$train_width" "$step")"
  output="$EVALUATIONS/$SLUG/$train_width/$HEAD/$test_width/checkpoint-$step"
  queries="$SWEEP/$test_width/test/queries.jsonl"
  qrels="$SWEEP/$test_width/test/qrels.tsv"
  depth=100
  [[ "$SAVE_RANKINGS" == 1 && "$step" -eq 6250 ]] && depth=0
  if [[ "$SAVE_RANKINGS" == 1 ]]; then
    ranking_args=(--save-rankings --ranking-depth "$depth")
  else
    ranking_args=(--no-save-rankings --ranking-depth "$depth")
  fi
  if [[ "$EVAL_FAMILY" == jina_sv || "$EVAL_FAMILY" == jina_mv ]]; then
    model_env=(HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1)
  fi
  if [[ "$DRY_RUN" == 1 ]]; then
    echo "dry-run $EVAL_FAMILY $HEAD $train_width $test_width checkpoint-$step gpu=$gpu save_rankings=$SAVE_RANKINGS depth=$depth"
    return
  fi
  mkdir -p "$output"

  (
    flock 9
    if [[ -s "$output/COMPLETE" ]] \
      && validate_evaluation \
        "$output" "$checkpoint" "$queries" "$qrels" "$depth"; then
      echo "skip $EVAL_FAMILY $HEAD $train_width $test_width checkpoint-$step"
      exit 0
    fi
    rm -f "$output/COMPLETE" "$output/rankings.csv" "$output/top_k.jsonl"
    rm -rf "$output/rank-results"
    echo "start $EVAL_FAMILY $HEAD $train_width $test_width checkpoint-$step gpu=$gpu"
    if ! taskset -c "$cpus" env \
      CUDA_VISIBLE_DEVICES="$gpu" NPROC=1 \
      OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=true RESULTS_ROOT="$RESULTS" \
      "${model_env[@]}" \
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
      --score-query-batch-size "$SCORE_QUERY_BATCH" \
      --score-doc-batch-size "$SCORE_DOC_BATCH" \
      --score-dtype fp32 \
      --ks "1 2 5 10 50 100" \
      "${ranking_args[@]}" \
      --seed 0 \
      --output "$output" \
      "${EXTRA_ARGS[@]}" >"$output/eval.log" 2>&1; then
      exit 1
    fi
    finalize_evaluation "$output" "$checkpoint" "$queries" "$qrels" "$depth"
    echo "done $EVAL_FAMILY $HEAD $train_width $test_width checkpoint-$step"
  ) 9>"$output/.eval.lock"
}

run_checkpoint() {
  local gpu="$1" cpus="$2" train_width="$3" step="$4"
  local offset index test_width pid status=0
  local pids
  local checkpoint
  checkpoint="$(checkpoint_path "$train_width" "$step")"
  checkpoint_valid "$checkpoint" || {
    echo "Invalid or incomplete checkpoint: $checkpoint" >&2
    return 1
  }
  for ((offset = 0; offset < ${#TEST_WIDTHS[@]}; offset += TEST_CONCURRENCY)); do
    pids=()
    for ((index = offset;
      index < offset + TEST_CONCURRENCY && index < ${#TEST_WIDTHS[@]};
      index++)); do
      test_width="${TEST_WIDTHS[$index]}"
      eval_one "$gpu" "$cpus" "$train_width" "$step" "$test_width" &
      pids+=("$!")
    done
    for pid in "${pids[@]}"; do
      wait "$pid" || status=1
    done
    [[ "$status" -eq 0 ]] || return 1
  done
}

run_shared_checkpoint() {
  local train_width="$1" step="$2"
  local index gpu_index gpu cpus test_width pid status=0
  local pids=()
  local checkpoint
  checkpoint="$(checkpoint_path "$train_width" "$step")"
  checkpoint_valid "$checkpoint" || {
    echo "Invalid or incomplete checkpoint: $checkpoint" >&2
    return 1
  }
  for index in "${!TEST_WIDTHS[@]}"; do
    gpu_index="$((index % ${#GPUS[@]}))"
    gpu="${GPUS[$gpu_index]}"
    cpus="$(cpu_range "$gpu_index" "${#GPUS[@]}")"
    test_width="${TEST_WIDTHS[$index]}"
    eval_one "$gpu" "$cpus" "$train_width" "$step" "$test_width" &
    pids+=("$!")
  done
  for pid in "${pids[@]}"; do
    wait "$pid" || status=1
  done
  return "$status"
}

shared_worker() {
  local width_index step checkpoint
  for width_index in "${!TRAIN_WIDTHS[@]}"; do
    set_worker "$width_index"
    for step in "${CHECKPOINT_STEPS[@]}"; do
      checkpoint="$(checkpoint_path "$TRAIN_WIDTH" "$step")"
      if ! checkpoint_valid "$checkpoint"; then
        if [[ "$REQUIRE_COMPLETE_TRAIN_WIDTHS" == 1 ]]; then
          echo "Invalid or incomplete checkpoint: $checkpoint" >&2
          return 1
        fi
        echo "skip unavailable $EVAL_FAMILY $HEAD $TRAIN_WIDTH checkpoint-$step"
        continue
      fi
      echo "shared checkpoint wave $EVAL_FAMILY $HEAD $TRAIN_WIDTH checkpoint-$step"
      run_shared_checkpoint "$TRAIN_WIDTH" "$step" || return
    done
  done
}

worker() {
  local gpu="$1" index="$2" cpus width_index step checkpoint
  cpus="$(cpu_range "$index" "${#GPUS[@]}")"
  for ((width_index = index;
    width_index < ${#TRAIN_WIDTHS[@]};
    width_index += ${#GPUS[@]})); do
    set_worker "$width_index"
    for step in "${CHECKPOINT_STEPS[@]}"; do
      checkpoint="$(checkpoint_path "$TRAIN_WIDTH" "$step")"
      if ! checkpoint_valid "$checkpoint"; then
        if [[ "$REQUIRE_COMPLETE_TRAIN_WIDTHS" == 1 ]]; then
          echo "Invalid or incomplete checkpoint: $checkpoint" >&2
          return 1
        fi
        echo "skip unavailable $EVAL_FAMILY $HEAD $TRAIN_WIDTH checkpoint-$step"
        continue
      fi
      echo "checkpoint wave $EVAL_FAMILY $HEAD $TRAIN_WIDTH checkpoint-$step"
      run_checkpoint "$gpu" "$cpus" "$TRAIN_WIDTH" "$step" || return
    done
  done
}

main() {
  local width index gpu pid status=0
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
  if [[ "$REQUIRE_COMPLETE_TRAIN_WIDTHS" == 1 ]]; then
    preflight_training_widths
  fi

  if [[ "$DRY_RUN" != 1 \
    && ( "$EVAL_FAMILY" == jina_sv || "$EVAL_FAMILY" == jina_mv ) ]]; then
    warm_jina_cache
  fi

  if [[ "$SHARE_TEST_WIDTHS" == 1 ]]; then
    set_worker 0
    log_root="${EVAL_LOG_ROOT:-$RESULTS/width-sweep-experiments/logs/checkpoint-eval-$SLUG-$HEAD}"
    mkdir -p "$log_root"
    if ! shared_worker >"$log_root/shared-worker.log" 2>&1; then
      echo "$EVAL_FAMILY shared evaluation worker failed; rerun to resume." >&2
      exit 1
    fi
    echo "$EVAL_FAMILY checkpoint evaluations completed."
    return
  fi

  for index in "${!GPUS[@]}"; do
    gpu="${GPUS[$index]}"
    set_worker "$index"
    log_root="${EVAL_LOG_ROOT:-$RESULTS/width-sweep-experiments/logs/checkpoint-eval-$SLUG-$HEAD}"
    mkdir -p "$log_root"
    worker "$gpu" "$index" >"$log_root/worker-$index.log" 2>&1 &
    pids+=("$!")
  done
  for pid in "${pids[@]}"; do
    wait "$pid" || status=1
  done
  [[ "$status" -eq 0 ]] || {
    echo "One or more $EVAL_FAMILY evaluation workers failed; rerun to resume." >&2
    exit 1
  }
  echo "$EVAL_FAMILY checkpoint evaluations completed."
}

main "$@"
