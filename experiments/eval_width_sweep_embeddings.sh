#!/usr/bin/env bash
# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PYTHON_BIN:-$ROOT/.venv/bin/python}"
RESULTS="${RESULTS_ROOT:-$ROOT/results}"
PROVIDER="${1:-}"
TEST_WIDTHS=(mean_3_5 mean_4_5 mean_5_5 mean_6_5 mean_7_5 mean_8_5 mean_9_5 mean_10_5 mean_11_5)

case "$PROVIDER" in
  openai)
    SLUG=openai-text-embedding-3-large-1
    TITLE="OpenAI text-embedding-3-large"
    ;;
  cohere)
    SLUG=cohere-embed-v4
    TITLE="Cohere Embed v4"
    ;;
  *)
    echo "Usage: $0 openai|cohere" >&2
    exit 2
    ;;
esac

DATA="$RESULTS/output_andor/test_length_sweep"
EMBEDDINGS="$RESULTS/embeddings/width-sweep/$SLUG"
OUTPUT="$RESULTS/zero-shot/width-sweep/models/single-vector/$SLUG"

pids=()
for width in "${TEST_WIDTHS[@]}"; do
  mkdir -p "$OUTPUT/$width"
  CUDA_VISIBLE_DEVICES="${GPU:-7}" "$PY" "$ROOT/eval/precomputed_embeddings.py" \
    --corpus-embeddings "$EMBEDDINGS/corpus" \
    --query-embeddings "$EMBEDDINGS/test/$width" \
    --qrels "$DATA/$width/test/qrels.tsv" \
    --output "$OUTPUT/$width" \
    >"$OUTPUT/$width/eval.log" 2>&1 &
  pids+=("$!")
done

status=0
for pid in "${pids[@]}"; do
  wait "$pid" || status=1
done
[[ "$status" -eq 0 ]] || exit 1

"$PY" - "$OUTPUT" "$TITLE" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
lines = [
    f"# {sys.argv[2]} width-sweep results",
    "",
    "| Test width | R@2 | R@10 | R@100 |",
    "|---:|---:|---:|---:|",
]
for output in sorted(root.glob("mean_*")):
    metrics = json.loads((output / "metrics.json").read_text())
    width = output.name.removeprefix("mean_").replace("_", ".")
    lines.append(
        f"| {width} | {metrics['recall@2']:.6f} | "
        f"{metrics['recall@10']:.6f} | {metrics['recall@100']:.6f} |"
    )
(root / "RESULTS.md").write_text("\n".join(lines) + "\n")
PY
