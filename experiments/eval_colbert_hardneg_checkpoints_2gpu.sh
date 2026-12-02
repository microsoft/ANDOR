#!/usr/bin/env bash
# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SHARE_TEST_WIDTHS=1 EVAL_FAMILY=colbert \
  exec bash "$ROOT/experiments/eval_width_sweep_family_checkpoints.sh" "$@"
