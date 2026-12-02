#!/usr/bin/env bash
# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
EVAL_FAMILY=jina_mv exec bash "$ROOT/experiments/eval_width_sweep_family_checkpoints.sh" "$@"
