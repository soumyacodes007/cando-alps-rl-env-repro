#!/usr/bin/env bash
set -euo pipefail
# Harbor uploads only the solution directory during the oracle step (tests/ arrives at verify time).
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cp "${SCRIPT_DIR}/ground_truth.json" /workspace/solution.json
