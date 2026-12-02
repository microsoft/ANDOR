#!/usr/bin/env bash
# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.
# One-stop streaming retrieval eval entrypoint for ANDOR experiments.
#
# Given a BEIR-style dataset (queries.jsonl, corpus/documents.jsonl, qrels.tsv) and
# a model, computes recall@K + nDCG@K (graded) + MRR over the FULL corpus on N GPUs
# WITHOUT storing any embeddings: the corpus is sharded across ranks and streamed in
# chunks (encode -> score -> running ranking -> discard). Supports both scoring
# regimes via --encoder:
#   dense    single-vector dot product (Qwen, Jina-SV, any SentenceTransformer)
#   colbert  multi-vector MaxSim       (GTE-ModernColBERT, any PyLate checkpoint)
#   jina_v4_sv single-vector dot product (official Jina v4 retrieval output)
#   jina_v4_mv multi-vector MaxSim       (official Jina v4 retrieval output)
#   jina_mv  multi-vector MaxSim       (generic single-vector token embeddings)
#
# The ANDOR dataset has no plain `text` field; select which field to
# embed with --text-field (natural_text | structured_text | compact_text).
#
# Example:
#   bash run_eval.sh --encoder dense --model Qwen/Qwen3-Embedding-0.6B \
#     --text-field natural_text \
#     --queries DATASET/test/queries.jsonl --corpus DATASET/corpus/documents.jsonl \
#     --qrels DATASET/test/qrels.tsv \
#     --output <run>
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

PYTHON_BIN="${PYTHON_BIN:-$ROOT/.venv/bin/python}"
# Launch via the repository-local Python instead of a torchrun shebang.
TORCHRUN_BIN="${TORCHRUN_BIN:-}"
if [[ -n "${TORCHRUN_BIN}" ]]; then
  LAUNCHER=("${TORCHRUN_BIN}")
else
  LAUNCHER=("${PYTHON_BIN}" -m torch.distributed.run)
fi

RESULTS_ROOT="${RESULTS_ROOT:-$ROOT/eval/results}"

# ---- Defaults (override via flags or env) ----
ENCODER=""
MODEL=""
QUERIES=""
CORPUS=""
QRELS=""
OUTPUT=""
TEXT_FIELD="${TEXT_FIELD:-natural_text}"

NPROC="${NPROC:-$(nvidia-smi -L 2>/dev/null | wc -l | tr -d ' ')}"
if [[ -z "${NPROC}" || "${NPROC}" -eq 0 ]]; then NPROC=1; fi
MASTER_PORT="${MASTER_PORT:-$((29500 + RANDOM % 1000))}"
CUDA_DEVICES="${CUDA_VISIBLE_DEVICES:-}"

QUERY_LENGTH="${QUERY_LENGTH:-320}"
DOC_LENGTH="${DOC_LENGTH:-256}"
QUERY_EXPANSION="${QUERY_EXPANSION:-1}"
QUERY_PREFIX="${QUERY_PREFIX:-}"
DOCUMENT_PREFIX="${DOCUMENT_PREFIX:-}"
NORMALIZE_TOKENS="${NORMALIZE_TOKENS:-0}"
ENCODE_BATCH_SIZE="${ENCODE_BATCH_SIZE:-256}"
DOC_CHUNK_SIZE="${DOC_CHUNK_SIZE:-50000}"
SCORE_QUERY_BATCH_SIZE="${SCORE_QUERY_BATCH_SIZE:-64}"
SCORE_DOC_BATCH_SIZE="${SCORE_DOC_BATCH_SIZE:-4096}"
SCORE_DTYPE="${SCORE_DTYPE:-fp32}"
TRUST_REMOTE_CODE="${TRUST_REMOTE_CODE:-0}"
KS="${KS:-1 2 5 10 50 100}"
MAX_GPU_MEMORY_GB="${MAX_GPU_MEMORY_GB:-0}"
EVAL_SEED="${EVAL_SEED:-0}"
RANKING_DEPTH="${RANKING_DEPTH:-0}"
SAVE_RANKINGS="${SAVE_RANKINGS:-1}"

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

usage() {
  cat <<EOF
Usage: bash $(basename "$0") --encoder {dense|colbert|jina_v4_sv|jina_v4_mv|jina_mv} --model M \\
         --queries Q.jsonl --corpus C.jsonl --qrels QRELS.tsv --output DIR [options]

Required:
  --encoder {dense|colbert|jina_v4_sv|jina_v4_mv|jina_mv}
  --model MODEL_OR_DIR
  --queries / --corpus / --qrels / --output

Options (defaults in []):
  --query-length N            [${QUERY_LENGTH}]
  --doc-length N              [${DOC_LENGTH}]
  --query-expansion / --no-query-expansion [enabled]
  --text-field NAME           JSONL field to embed [${TEXT_FIELD}] (natural_text|structured_text|compact_text; empty=BEIR title+text)
  --query-prefix TEXT         [empty]
  --document-prefix TEXT      [empty]
  --normalize-tokens          (jina_mv) L2-normalize token embeddings
  --encode-batch-size N       [${ENCODE_BATCH_SIZE}]
  --doc-chunk-size N          [${DOC_CHUNK_SIZE}]
  --score-query-batch-size N  [${SCORE_QUERY_BATCH_SIZE}]
  --score-doc-batch-size N    [${SCORE_DOC_BATCH_SIZE}]
  --score-dtype fp32|fp16|bf16 [${SCORE_DTYPE}]
  --trust-remote-code
  --nproc N                   [auto-detected GPUs]
  --master-port PORT          [random]
  --ks "K ..."                [${KS}]
  --ranking-depth N           Ordered docs/query saved to CSV [0 = full corpus]
  --save-rankings / --no-save-rankings [enabled]
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --encoder) ENCODER="$2"; shift 2 ;;
    --model) MODEL="$2"; shift 2 ;;
    --queries) QUERIES="$2"; shift 2 ;;
    --corpus) CORPUS="$2"; shift 2 ;;
    --qrels) QRELS="$2"; shift 2 ;;
    --output) OUTPUT="$2"; shift 2 ;;
    --text-field) TEXT_FIELD="$2"; shift 2 ;;
    --query-length) QUERY_LENGTH="$2"; shift 2 ;;
    --doc-length) DOC_LENGTH="$2"; shift 2 ;;
    --query-expansion) QUERY_EXPANSION=1; shift ;;
    --no-query-expansion) QUERY_EXPANSION=0; shift ;;
    --query-prefix) QUERY_PREFIX="$2"; shift 2 ;;
    --document-prefix) DOCUMENT_PREFIX="$2"; shift 2 ;;
    --normalize-tokens) NORMALIZE_TOKENS=1; shift ;;
    --encode-batch-size) ENCODE_BATCH_SIZE="$2"; shift 2 ;;
    --doc-chunk-size) DOC_CHUNK_SIZE="$2"; shift 2 ;;
    --score-query-batch-size) SCORE_QUERY_BATCH_SIZE="$2"; shift 2 ;;
    --score-doc-batch-size) SCORE_DOC_BATCH_SIZE="$2"; shift 2 ;;
    --score-dtype) SCORE_DTYPE="$2"; shift 2 ;;
    --trust-remote-code) TRUST_REMOTE_CODE=1; shift ;;
    --nproc|--nproc-per-node) NPROC="$2"; shift 2 ;;
    --master-port|--master_port) MASTER_PORT="$2"; shift 2 ;;
    --ks) KS="$2"; shift 2 ;;
    --ranking-depth) RANKING_DEPTH="$2"; shift 2 ;;
    --save-rankings) SAVE_RANKINGS=1; shift ;;
    --no-save-rankings) SAVE_RANKINGS=0; shift ;;
    --max-gpu-memory-gb) MAX_GPU_MEMORY_GB="$2"; shift 2 ;;
    --seed) EVAL_SEED="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; usage; exit 1 ;;
  esac
done

if [[ -z "$ENCODER" || -z "$MODEL" || -z "$QUERIES" || -z "$CORPUS" || -z "$QRELS" || -z "$OUTPUT" ]]; then
  echo "Missing required argument." >&2
  usage
  exit 1
fi

if [[ -n "$CUDA_DEVICES" ]]; then
  export CUDA_VISIBLE_DEVICES="$CUDA_DEVICES"
fi

# Keep all ANDOR outputs under the results root: a relative --output
# is resolved beneath RESULTS_ROOT; an absolute path is used as-is.
if [[ "$OUTPUT" != /* ]]; then
  OUTPUT="${RESULTS_ROOT%/}/${OUTPUT}"
fi

mkdir -p "$OUTPUT"

read -r -a ks_array <<< "$KS"

if [[ "$NPROC" -eq 1 ]]; then
  launch=(env RANK=0 WORLD_SIZE=1 LOCAL_RANK=0 "${PYTHON_BIN}")
else
  launch=(
    "${LAUNCHER[@]}" --nproc_per_node="${NPROC}" --master_port="${MASTER_PORT}"
  )
fi

cmd=(
  "${launch[@]}"
  "${SCRIPT_DIR}/eval_recall.py"
  --encoder "${ENCODER}"
  --model "${MODEL}"
  --queries "${QUERIES}"
  --corpus "${CORPUS}"
  --qrels "${QRELS}"
  --output "${OUTPUT}"
  --text-field "${TEXT_FIELD}"
  --query-length "${QUERY_LENGTH}"
  --doc-length "${DOC_LENGTH}"
  --query-prefix "${QUERY_PREFIX}"
  --document-prefix "${DOCUMENT_PREFIX}"
  --encode-batch-size "${ENCODE_BATCH_SIZE}"
  --doc-chunk-size "${DOC_CHUNK_SIZE}"
  --score-query-batch-size "${SCORE_QUERY_BATCH_SIZE}"
  --score-doc-batch-size "${SCORE_DOC_BATCH_SIZE}"
  --score-dtype "${SCORE_DTYPE}"
  --ks "${ks_array[@]}"
  --ranking-depth "${RANKING_DEPTH}"
  --max-gpu-memory-gb "${MAX_GPU_MEMORY_GB}"
  --seed "${EVAL_SEED}"
)

if [[ "${QUERY_EXPANSION}" == "1" ]]; then
  cmd+=(--query-expansion)
else
  cmd+=(--no-query-expansion)
fi
if [[ "${NORMALIZE_TOKENS}" == "1" ]]; then
  cmd+=(--normalize-tokens)
fi
if [[ "${TRUST_REMOTE_CODE}" == "1" ]]; then
  cmd+=(--trust-remote-code)
fi
if [[ "${SAVE_RANKINGS}" == "1" ]]; then
  cmd+=(--save-rankings)
else
  cmd+=(--no-save-rankings)
fi

echo "════════════════════════════════════════════════════════════════"
echo " ANDOR streaming eval (no embedding storage)"
echo " Encoder:    ${ENCODER}"
echo " Model:      ${MODEL}"
echo " Text field: ${TEXT_FIELD:-<title+text>}"
echo " Queries:    ${QUERIES}"
echo " Corpus:     ${CORPUS}"
echo " Qrels:      ${QRELS}"
echo " Output:     ${OUTPUT}"
echo " Ranking:    $([[ "$SAVE_RANKINGS" == 0 ]] && echo metrics-only || { [[ "$RANKING_DEPTH" == 0 ]] && echo full-corpus || echo "top ${RANKING_DEPTH}"; })"
echo " GPUs:       ${NPROC}"
echo "════════════════════════════════════════════════════════════════"

"${cmd[@]}"

echo "==> Done. Metrics in ${OUTPUT}/metrics.json"
