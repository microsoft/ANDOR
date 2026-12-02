#!/usr/bin/env bash
# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="${API_PYTHON:-${PYTHON_BIN:-$ROOT/.venv/bin/python}}"
DATA="$ROOT/results/output_andor/test_length_sweep"
OUTPUT="${OUTPUT_ROOT:-$ROOT/results/embeddings/width-sweep}"
PROVIDERS="${PROVIDERS:-openai cohere}"
TEST_WIDTHS=(mean_3_5 mean_4_5 mean_5_5 mean_6_5 mean_7_5 mean_8_5 mean_9_5 mean_10_5 mean_11_5)

validate_inputs() {
  [[ "$("$PY" -c 'import sys; print(sys.version_info >= (3, 10))')" == True ]]
  [[ "$(wc -l < "$DATA/corpus/documents.jsonl")" -eq 50000 ]]
  local width
  for width in "${TEST_WIDTHS[@]}"; do
    [[ "$(wc -l < "$DATA/$width/test/queries.jsonl")" -eq 1000 ]]
  done
}

embed_openai() {
  local source="$1" output="$2"
  OPENAI_MODEL="${OPENAI_MODEL:-text-embedding-3-large}" \
    "$PY" "$ROOT/models/openai_embedding.py" \
    --input-jsonl "$source" \
    --output-dir "$output" \
    --text-field natural_text \
    --batch-size 64
}

embed_cohere() {
  local source="$1" output="$2" input_type="$3"
  AZURE_INFERENCE_MODEL=embed-v-4-0 \
    "$PY" "$ROOT/models/cohere_embedding.py" \
    jsonl "$source" "$output" \
    --text-field natural_text \
    --input-type "$input_type" \
    --batch-size 96 \
    --request-delay 5
}

validate_inputs
for provider in $PROVIDERS; do
  case "$provider" in
    openai)
      embed_openai \
        "$DATA/corpus/documents.jsonl" \
        "$OUTPUT/openai-text-embedding-3-large-1/corpus"
      for width in "${TEST_WIDTHS[@]}"; do
        embed_openai \
          "$DATA/$width/test/queries.jsonl" \
          "$OUTPUT/openai-text-embedding-3-large-1/test/$width"
      done
      ;;
    cohere)
      embed_cohere \
        "$DATA/corpus/documents.jsonl" \
        "$OUTPUT/cohere-embed-v4/corpus" \
        document
      for width in "${TEST_WIDTHS[@]}"; do
        embed_cohere \
          "$DATA/$width/test/queries.jsonl" \
          "$OUTPUT/cohere-embed-v4/test/$width" \
          query
      done
      ;;
    *)
      echo "Unknown provider: $provider" >&2
      exit 2
      ;;
  esac
done
