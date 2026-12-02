#!/usr/bin/env bash
# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
JINA_SLUG=jina-v4-mv-one-positive-hardneg-q320-d512-width-sweep-t003125 \
  CHECKPOINT_STEPS_CSV=6250 \
  REQUIRE_COMPLETE_TRAIN_WIDTHS=1 \
  EVAL_FAMILY=jina_mv \
  exec bash "$ROOT/experiments/eval_width_sweep_family_checkpoints.sh" "$@"
