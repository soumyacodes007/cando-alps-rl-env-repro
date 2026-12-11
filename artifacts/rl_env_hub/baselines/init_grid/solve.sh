#!/usr/bin/env bash
set -euo pipefail
# Trivial geometric heuristic baseline (flow-blind regular grid, expected CS ~ 0.12).
python3 -m cando_harness.tools_cli init-grid /app/instance.json /workspace/solution.json
