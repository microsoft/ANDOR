#!/usr/bin/env bash
# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PYTHON_BIN:-$ROOT/.venv/bin/python}"
RESULTS="$ROOT/results"
ZERO="$RESULTS/zero-shot"
FINE="$RESULTS/fine-tuning"
SPARSE="$RESULTS/output_andor/ranged_d11-15_a2-4_sparse_exact2"
DENSE="$RESULTS/output_andor/ranged_d11-15_a2-4_dense_train_avg176_test_exact2"
QWEN_PREFIX=$'Instruct: Given a shopping request that lists required product attributes, retrieve product descriptions that satisfy all of them.\nQuery: '

readarray -t FREE_GPUS < <(
  nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits |
    awk -F, '$2 + 0 < 1024 {gsub(/ /, "", $1); print $1}' |
    head -n 2
)
[[ "${#FREE_GPUS[@]}" -eq 2 || ( -n "${GPU_A:-}" && -n "${GPU_B:-}" ) ]] || {
  echo "Two GPUs with less than 1 GiB allocated memory are required." >&2
  exit 2
}
GPU_A="${GPU_A:-${FREE_GPUS[0]}}"
GPU_B="${GPU_B:-${FREE_GPUS[1]}}"
readarray -t AVAILABLE_CPUS < <(
  "$PY" -c 'import os; print(*sorted(os.sched_getaffinity(0)), sep="\n")'
)
CPU_PER_JOB="${CPU_PER_JOB:-$(( (${#AVAILABLE_CPUS[@]} - 4) / 2 ))}"
CPUSET_A="$(IFS=,; echo "${AVAILABLE_CPUS[*]:0:CPU_PER_JOB}")"
CPUSET_B="$(IFS=,; echo "${AVAILABLE_CPUS[*]:CPU_PER_JOB:CPU_PER_JOB}")"
TRAIN_WORKERS="${TRAIN_WORKERS:-0}"

mkdir -p "$ZERO/models" "$ZERO/logs" "$FINE/logs"
printf 'gpu_a=%s cpus_a=%s gpu_b=%s cpus_b=%s\n' "$GPU_A" "$CPUSET_A" "$GPU_B" "$CPUSET_B"

run_pair() {
  local command_a="$1" log_a="$2" command_b="$3" log_b="$4"
  local pid_a pid_b status=0
  bash -lc "$command_a" >>"$log_a" 2>&1 & pid_a=$!
  bash -lc "$command_b" >>"$log_b" 2>&1 & pid_b=$!
  wait "$pid_a" || status=$?
  wait "$pid_b" || status=$?
  return "$status"
}

eval_command() {
  local gpu="$1" cpuset="$2" dataset="$3" output="$4" encoder="$5" model="$6"
  local encode_batch="$7" doc_chunk="$8" doc_length="$9" extra="${10}"
  if [[ -s "$output/metrics.json" && -s "$output/rankings.csv" ]]; then
    printf 'echo "skip complete %q"' "$output"
    return
  fi
  printf 'taskset -c %q env CUDA_VISIBLE_DEVICES=%q NPROC=1 OMP_NUM_THREADS=%q TOKENIZERS_PARALLELISM=true RESULTS_ROOT=%q bash %q --encoder %q --model %q --queries %q --corpus %q --qrels %q --text-field natural_text --query-length 320 --doc-length %q --encode-batch-size %q --doc-chunk-size %q --score-query-batch-size 64 --score-doc-batch-size 4096 --score-dtype fp32 --ks "1 2 5 10 50 100" --ranking-depth 0 --seed 0 --output %q %s' \
    "$cpuset" "$gpu" "$CPU_PER_JOB" "$RESULTS" "$ROOT/eval/run_eval.sh" "$encoder" "$model" \
    "$dataset/test/queries.jsonl" "$dataset/corpus/documents.jsonl" \
    "$dataset/test/qrels.tsv" "$doc_length" "$encode_batch" "$doc_chunk" \
    "$output" "$extra"
}

run_zero_shot_model() {
  local family="$1" slug="$2" encoder="$3" model="$4"
  local encode_batch="$5" doc_chunk="$6" doc_length="$7" extra="$8"
  local sparse_out="$ZERO/models/$family/$slug/sparse"
  local dense_out="$ZERO/models/$family/$slug/dense"
  mkdir -p "$sparse_out" "$dense_out"
  run_pair \
    "$(eval_command "$GPU_A" "$CPUSET_A" "$SPARSE" "$sparse_out" "$encoder" "$model" "$encode_batch" "$doc_chunk" "$doc_length" "$extra")" \
    "$ZERO/logs/${slug}_sparse.log" \
    "$(eval_command "$GPU_B" "$CPUSET_B" "$DENSE" "$dense_out" "$encoder" "$model" "$encode_batch" "$doc_chunk" "$doc_length" "$extra")" \
    "$ZERO/logs/${slug}_dense.log"
}

summarize_zero_shot() {
  "$PY" - "$ZERO" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
groups = (("single-vector", "Single-vector"), ("multi-vector", "Multi-vector"))
lines = ["# Zero-shot results", ""]
for family, title in groups:
    lines += [f"## {title}", "", "| Model | Dataset | R@1 | R@10 | R@100 | nDCG@10 | MRR |", "|---|---|---:|---:|---:|---:|---:|"]
    for metrics_path in sorted((root / "models" / family).glob("*/*/metrics.json")):
        metrics = json.loads(metrics_path.read_text())
        model, dataset = metrics_path.parts[-3:-1]
        lines.append(
            f"| {model} | {dataset} | {metrics['recall@1']:.6f} | "
            f"{metrics['recall@10']:.6f} | {metrics['recall@100']:.6f} | "
            f"{metrics['ndcg@10']:.6f} | {metrics['mrr']:.6f} |"
        )
    lines.append("")
(root / "RESULTS.md").write_text("\n".join(lines) + "\n")
PY
}

train_command() {
  local gpu="$1" cpuset="$2" model_kind="$3" loss="$4" dataset="$5" rows="$6"
  local kd_dir="$7" output="$8" batch="$9" accum="${10}" lr="${11}"
  local weight_decay="${12}" warmup="${13}" grad_norm="${14}"
  local precision="${15}" doc_length="${16}" workers="${17}" extra="${18}"
  local launch guarded
  printf -v launch 'taskset -c %q env CUDA_VISIBLE_DEVICES=%q NPROC=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=true MODEL_KIND=%q LOSS=%q NEGATIVE_STRATEGY=hard SAMPLES_PER_QUERY=%q QUERIES=%q QRELS=%q CORPUS=%q KD_DIR=%q OUTPUT=%q BATCH_SIZE=%q GRAD_ACCUM=%q PRECISION=%q LEARNING_RATE=%q WEIGHT_DECAY=%q WARMUP_STEPS=%q MAX_GRAD_NORM=%q QUERY_LENGTH=320 DOCUMENT_LENGTH=%q TEMPERATURE=%q NUM_WORKERS=%q SAVE_STRATEGY=steps SAVE_STEPS=500 SAVE_TOTAL_LIMIT=30 LOGGING_STEPS=20 GRADIENT_CHECKPOINTING=%q QUERY_EXPANSION=1 REBUILD_DATA=0 bash %q --resume-from-checkpoint latest %s' \
    "$cpuset" "$gpu" "$model_kind" "$loss" "$rows" \
    "$dataset/train/queries_train.jsonl" "$dataset/train/qrels_train.tsv" \
    "$dataset/corpus/documents.jsonl" "$kd_dir" "$output" "$batch" "$accum" \
    "$precision" "$lr" "$weight_decay" "$warmup" "$grad_norm" "$doc_length" \
    "$([[ "$model_kind" == qwen ]] && echo 0.05 || echo 1.0)" "$workers" \
    "$([[ "$model_kind" == qwen ]] && echo 1 || echo 0)" \
    "$ROOT/training/run_finetune.sh" "$extra"
  printf -v guarded 'if [[ -s %q ]]; then echo "skip complete %s"; else %s; fi' \
    "$output/COMPLETE" "$output" "$launch"
  printf 'flock %q bash -lc %q' "$output/.train.lock" "$guarded"
}

run_training_wave() {
  local dataset_name="$1" dataset="$2" rows="$3" qwen_warmup="$4" colbert_warmup="$5"
  local qwen_kd="$FINE/training-data/qwen/$dataset_name"
  local colbert_kd="$FINE/training-data/colbert/$dataset_name"
  local qwen_out="$FINE/checkpoints/qwen/$dataset_name"
  local colbert_out="$FINE/checkpoints/colbert/$dataset_name"
  mkdir -p "$qwen_kd" "$colbert_kd" "$qwen_out" "$colbert_out"
  run_pair \
    "$(train_command "$GPU_A" "$CPUSET_A" qwen multi_positive "$dataset" "$rows" "$qwen_kd" "$qwen_out" 8 4 3e-7 0.01 "$qwen_warmup" 64 bf16 256 "$TRAIN_WORKERS" "--query-prefix $(printf %q "$QWEN_PREFIX")")" \
    "$FINE/logs/qwen_${dataset_name}.log" \
    "$(train_command "$GPU_B" "$CPUSET_B" colbert one_positive "$dataset" "$rows" "$colbert_kd" "$colbert_out" 1 32 1e-6 0.0 "$colbert_warmup" 1 fp16 512 "$TRAIN_WORKERS" "--no-normalize-colbert-scores")" \
    "$FINE/logs/colbert_${dataset_name}.log"
}

checkpoint_eval_command() {
  local gpu="$1" cpuset="$2" model_kind="$3" model="$4" dataset="$5" output="$6" ranking_depth="$7"
  local encoder=dense doc_length=256 extra launch guarded
  if [[ "$model_kind" == colbert ]]; then
    encoder=colbert
    doc_length=512
    extra=""
  else
    extra="--query-prefix $(printf %q "$QWEN_PREFIX")"
  fi
  mkdir -p "$output"
  printf -v launch 'taskset -c %q env CUDA_VISIBLE_DEVICES=%q NPROC=1 OMP_NUM_THREADS=%q TOKENIZERS_PARALLELISM=true RESULTS_ROOT=%q bash %q --encoder %q --model %q --queries %q --corpus %q --qrels %q --text-field natural_text --query-length 320 --doc-length %q --encode-batch-size %q --doc-chunk-size %q --score-query-batch-size 64 --score-doc-batch-size 4096 --score-dtype fp32 --ks "1 2 5 10 50 100" --ranking-depth %q --seed 0 --output %q %s' \
    "$cpuset" "$gpu" "$CPU_PER_JOB" "$RESULTS" "$ROOT/eval/run_eval.sh" "$encoder" "$model" \
    "$dataset/test/queries.jsonl" "$dataset/corpus/documents.jsonl" \
    "$dataset/test/qrels.tsv" "$doc_length" \
    "$([[ "$model_kind" == qwen ]] && echo 256 || echo 64)" \
    "$([[ "$model_kind" == qwen ]] && echo 50000 || echo 2000)" \
    "$ranking_depth" "$output" "$extra"
  printf -v guarded 'if [[ -s %q && -s %q ]]; then echo "skip complete %s"; else %s; fi' \
    "$output/metrics.json" "$output/rankings.csv" "$output" "$launch"
  printf 'flock %q bash -lc %q' "$output/.eval.lock" "$guarded"
}

evaluate_test_checkpoints() {
  local gpu="$1" cpuset="$2" model_kind="$3" dataset_name="$4" dataset="$5"
  local checkpoint_root eval_root
  checkpoint_root="$FINE/checkpoints/$model_kind/$dataset_name"
  eval_root="$FINE/test-full-checkpoint-evaluations/$model_kind/$dataset_name"
  mkdir -p "$eval_root"
  for checkpoint in "$checkpoint_root"/checkpoints/checkpoint-*; do
    [[ -s "$checkpoint/trainer_state.json" ]] || continue
    bash -lc "$(checkpoint_eval_command "$gpu" "$cpuset" "$model_kind" "$checkpoint" "$dataset" "$eval_root/$(basename "$checkpoint")" 0)"
  done
}

evaluate_training_wave() {
  local dataset_name="$1" dataset="$2"
  evaluate_test_checkpoints "$GPU_A" "$CPUSET_A" qwen "$dataset_name" "$dataset" >"$FINE/logs/qwen_${dataset_name}_test_checkpoints.log" 2>&1 &
  local pid_a=$!
  evaluate_test_checkpoints "$GPU_B" "$CPUSET_B" colbert "$dataset_name" "$dataset" >"$FINE/logs/colbert_${dataset_name}_test_checkpoints.log" 2>&1 &
  local pid_b=$! status=0
  wait "$pid_a" || status=$?
  wait "$pid_b" || status=$?
  return "$status"
}

summarize_finetuning() {
  "$PY" - "$FINE" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
lines = [
    "# Fine-tuning results", "",
    "| Model | Dataset | Checkpoint | Test R@1 | Test R@10 | Test R@100 | Test nDCG@10 | Test MRR |",
    "|---|---|---|---:|---:|---:|---:|---:|",
]
for metrics_path in sorted(root.glob("test-full-checkpoint-evaluations/*/*/*/metrics.json")):
    model, dataset, checkpoint = metrics_path.parts[-4:-1]
    metrics = json.loads(metrics_path.read_text())
    lines.append(
        f"| {model} | {dataset} | {checkpoint} | {metrics['recall@1']:.6f} | "
        f"{metrics['recall@10']:.6f} | "
        f"{metrics['recall@100']:.6f} | {metrics['ndcg@10']:.6f} | {metrics['mrr']:.6f} |"
    )
(root / "RESULTS.md").write_text("\n".join(lines) + "\n")
PY
}

main() {
  run_zero_shot_model single-vector qwen3-embedding-0.6b dense Qwen/Qwen3-Embedding-0.6B 256 50000 256 "--query-prefix $(printf %q "$QWEN_PREFIX")"
  run_zero_shot_model single-vector qwen3-embedding-4b dense Qwen/Qwen3-Embedding-4B 64 10000 256 "--query-prefix $(printf %q "$QWEN_PREFIX")"
  run_zero_shot_model single-vector snowflake-arctic-embed-l-v2 dense Snowflake/snowflake-arctic-embed-l-v2.0 256 50000 256 "--query-prefix 'query: '"
  run_zero_shot_model single-vector jina-embeddings-v4-sv jina_v4_sv jinaai/jina-embeddings-v4 8 1000 256 ""
  run_zero_shot_model multi-vector gte-moderncolbert-v1 colbert lightonai/GTE-ModernColBERT-v1 64 2000 256 ""
  run_zero_shot_model multi-vector jina-embeddings-v4-mv jina_v4_mv jinaai/jina-embeddings-v4 8 1000 256 ""
  summarize_zero_shot

  run_training_wave sparse "$SPARSE" 500 1000 625
  evaluate_training_wave sparse "$SPARSE"
  run_training_wave dense "$DENSE" 250 1000 313
  evaluate_training_wave dense "$DENSE"
  summarize_finetuning

  echo "All zero-shot and fine-tuning work completed."
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  main "$@"
fi
