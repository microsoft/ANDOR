#!/usr/bin/env bash
# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
JINA_SLUG=jina-v4-sv-multi-positive-hardneg-q320-d512-width-sweep \
  EVAL_FAMILY=jina_sv \
  exec bash "$ROOT/experiments/eval_width_sweep_family_checkpoints.sh" "$@"
