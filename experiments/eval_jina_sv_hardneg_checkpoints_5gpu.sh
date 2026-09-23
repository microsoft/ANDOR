#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
EVAL_FAMILY=jina_sv exec bash "$ROOT/experiments/eval_width_sweep_family_checkpoints.sh" "$@"
