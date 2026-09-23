#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PYTHON_BIN:-$ROOT/.venv/bin/python}"
RESULTS="${RESULTS_ROOT:-$ROOT/results}"
GIT_SHA="$(git -C "$ROOT" rev-parse HEAD)"
REPRESENTATION="${1:-}"
WIDTH="${2:-}"
GPUS="${3:-${GPUS:-}}"

[[ "$REPRESENTATION" == single || "$REPRESENTATION" == multi \
  || "$REPRESENTATION" == joint ]] || {
  echo "Usage: $0 single|multi|joint mean_{5,6,7,8,9}_5 GPU_ID[,GPU_ID...]" >&2
  exit 2
}
case "$WIDTH" in
  mean_5_5) WIDTH_INDEX=0 ;;
  mean_6_5) WIDTH_INDEX=1 ;;
  mean_7_5) WIDTH_INDEX=2 ;;
  mean_8_5) WIDTH_INDEX=3 ;;
  mean_9_5) WIDTH_INDEX=4 ;;
  *)
    echo "Width must be mean_5_5 through mean_9_5." >&2
    exit 2
    ;;
esac
[[ -n "$GPUS" ]] || {
  echo "Specify a comma-separated GPU list." >&2
  exit 2
}

IFS=, read -ra VISIBLE_GPUS <<<"$GPUS"
NPROC="${#VISIBLE_GPUS[@]}"
[[ "$NPROC" == 1 || "$NPROC" == 2 || "$NPROC" == 4 ]] || {
  echo "Specify exactly 1, 2, or 4 GPUs." >&2
  exit 2
}
((32 % NPROC == 0))
GRAD_ACCUM="$((32 / NPROC))"

case "$REPRESENTATION" in
  single)
    LOSS=multi_positive
    NUM_POSITIVES=2
    TEMPERATURE=0.05
    LEARNING_RATE=3e-7
    DOCUMENT_LENGTH=512
    KD_ROOT="$RESULTS/fine-tuning/training-data/multi-positive-hardneg-width-sweep"
    SLUG=jina-v4-sv-multi-positive-hardneg-q320-d512-width-sweep
    PORT_OFFSET=0
    ;;
  multi)
    LOSS=one_positive
    NUM_POSITIVES=1
    TEMPERATURE="${MV_TEMPERATURE:-0.003125}"
    LEARNING_RATE="${MV_LEARNING_RATE:-1e-6}"
    DOCUMENT_LENGTH=512
    KD_ROOT="$RESULTS/fine-tuning/training-data/gte-moderncolbert-v1-one-positive-hardneg-width-sweep"
    SLUG="${MV_SLUG:-jina-v4-mv-one-positive-hardneg-q320-d512-width-sweep-t003125}"
    PORT_OFFSET=10
    ;;
  joint)
    LOSS=multi_positive
    NUM_POSITIVES=2
    TEMPERATURE=0.05
    LEARNING_RATE=3e-7
    DOCUMENT_LENGTH=512
    KD_ROOT="$RESULTS/fine-tuning/training-data/multi-positive-hardneg-width-sweep"
    SLUG=jina-v4-joint-multi-positive-hardneg-width-sweep
    PORT_OFFSET=20
    ;;
esac

KD="$KD_ROOT/$WIDTH"
OUTPUT="$RESULTS/fine-tuning/checkpoints/$SLUG/$WIDTH"
LOG="$RESULTS/width-sweep-experiments/logs/${SLUG}_${WIDTH}.log"
MASTER_PORT="${MASTER_PORT:-$((34200 + PORT_OFFSET + WIDTH_INDEX))}"

describe() {
  cat <<EOF
representation=$REPRESENTATION
width=$WIDTH
git_sha=$GIT_SHA
gpus=$GPUS
world_size=$NPROC
loss=$LOSS
num_positives=$NUM_POSITIVES
candidates=32
temperature=$TEMPERATURE
learning_rate=$LEARNING_RATE
weight_decay=0.01
warmup_steps=313
batch_size_per_gpu=1
gradient_accumulation=$GRAD_ACCUM
effective_global_batch_size=32
max_steps=6250
query_length=320
document_length=$DOCUMENT_LENGTH
precision=bf16
optimizer=AdamW
scheduler=linear
save_every=1000
rolling_save_every=20
kd_dir=$KD
output=$OUTPUT
log=$LOG
EOF
}

describe
[[ "${DRY_RUN:-0}" == 1 ]] && exit 0

[[ -x "$PY" ]] || {
  echo "Python executable is missing: $PY" >&2
  exit 2
}
for file in queries.jsonl corpus.jsonl train.jsonl; do
  [[ -s "$KD/$file" ]] || {
    echo "Missing training data: $KD/$file" >&2
    exit 2
  }
done

"$PY" - "$KD" "$NUM_POSITIVES" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
num_positives = int(sys.argv[2])
expected = {"queries.jsonl": 800, "corpus.jsonl": 50_000, "train.jsonl": 200_000}
for name in ("queries.jsonl", "corpus.jsonl"):
    with (root / name).open() as source:
        actual = sum(1 for line in source if line.strip())
    if actual != expected[name]:
        raise ValueError(f"{name}: expected {expected[name]} rows, found {actual}")

expected_scores = [1.0] * num_positives + [0.0] * (32 - num_positives)
rows = 0
with (root / "train.jsonl").open() as source:
    for rows, line in enumerate(source, start=1):
        row = json.loads(line)
        document_ids = row["document_ids"]
        if len(document_ids) != 32 or len(set(document_ids)) != 32:
            raise ValueError(f"train row {rows}: candidates are not 32 unique IDs")
        if row["scores"] != expected_scores:
            raise ValueError(f"train row {rows}: invalid positive layout")
if rows != expected["train.jsonl"]:
    raise ValueError(
        f"train.jsonl: expected {expected['train.jsonl']} rows, found {rows}"
    )
PY

if [[ -s "$OUTPUT/COMPLETE" ]]; then
  echo "skip complete $OUTPUT"
  exit 0
fi

mkdir -p "$(dirname "$LOG")" "$OUTPUT"
exec 9>"$OUTPUT/.train.lock"
flock -n 9 || {
  echo "Training output is already locked: $OUTPUT" >&2
  exit 1
}

"$PY" - "$OUTPUT/training_config.json" \
  "$REPRESENTATION" "$WIDTH" "$LOSS" "$NUM_POSITIVES" \
  "$TEMPERATURE" "$LEARNING_RATE" "$DOCUMENT_LENGTH" "$KD" "$GIT_SHA" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
config = {
    "model": "jinaai/jina-embeddings-v4",
    "git_sha": sys.argv[10],
    "representation": sys.argv[2],
    "width": sys.argv[3],
    "loss": sys.argv[4],
    "num_positives": int(sys.argv[5]),
    "candidates": 32,
    "temperature": float(sys.argv[6]),
    "learning_rate": float(sys.argv[7]),
    "weight_decay": 0.01,
    "warmup_steps": 313,
    "batch_size_per_gpu": 1,
    "effective_global_batch_size": 32,
    "max_steps": 6250,
    "query_length": 320,
    "document_length": int(sys.argv[8]),
    "precision": "bf16",
    "optimizer": "AdamW",
    "scheduler": "linear",
    "save_every": 1000,
    "rolling_save_every": 20,
    "training_data": sys.argv[9],
}
if path.exists() and json.loads(path.read_text()) == config:
    raise SystemExit
assert not any(path.parent.glob("checkpoint-*"))
temporary = path.with_suffix(".tmp")
temporary.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n")
temporary.replace(path)
PY

{
  echo "Preparing the Jina v4 base-model cache before distributed training."
  PYTHONPATH="$ROOT/models" "$PY" - <<'PY'
from huggingface_hub import snapshot_download
from jina import BASE_MODEL

snapshot_download(BASE_MODEL, local_files_only=True)
PY
} >>"$LOG" 2>&1

env \
  HF_HUB_OFFLINE=1 \
  CUDA_VISIBLE_DEVICES="$GPUS" \
  GPUS="$GPUS" \
  NPROC="$NPROC" \
  MASTER_PORT="$MASTER_PORT" \
  OMP_NUM_THREADS=1 \
  TOKENIZERS_PARALLELISM=true \
  REPRESENTATION="$REPRESENTATION" \
  LOSS="$LOSS" \
  NUM_POSITIVES="$NUM_POSITIVES" \
  CANDIDATES=32 \
  KD_DIR="$KD" \
  OUT="$OUTPUT" \
  REBUILD_DATA=0 \
  TEMPERATURE="$TEMPERATURE" \
  LEARNING_RATE="$LEARNING_RATE" \
  WEIGHT_DECAY=0.01 \
  WARMUP_STEPS=313 \
  BATCH_SIZE=1 \
  GRAD_ACCUM="$GRAD_ACCUM" \
  MAX_STEPS=6250 \
  SAVE_EVERY=1000 \
  ROLLING_SAVE_EVERY=20 \
  QUERY_LENGTH=320 \
  DOCUMENT_LENGTH="$DOCUMENT_LENGTH" \
  RESUME_FROM_CHECKPOINT=latest \
  bash "$ROOT/training/run_jina_finetune.sh" \
  >>"$LOG" 2>&1

[[ -s "$OUTPUT/COMPLETE" \
  && -s "$OUTPUT/checkpoint-6250/COMPLETE" \
  && -s "$OUTPUT/checkpoint-6250/retrieval_adapter.pt" \
  && -s "$OUTPUT/checkpoint-6250/training_state.pt" ]]
