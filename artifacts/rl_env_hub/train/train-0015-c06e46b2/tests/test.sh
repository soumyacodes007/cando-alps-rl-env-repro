#!/usr/bin/env bash
set -euo pipefail
mkdir -p /logs/verifier
# Drop anything pre-placed in the verifier log dir (e.g. a forged reward.json, or a directory named
# reward.txt meant to crash the write) before scoring; symlinks are removed, not followed.
find /logs/verifier -mindepth 1 -maxdepth 1 -exec rm -rf {} +
cd /tests
# -I ignores PYTHONPATH, the current directory and user site-packages, so nothing the agent
# wrote under /app or /workspace can be imported. The instance comes from /tests, not /app.
python3 -I /tests/verify.py \
  --instance /tests/instance.json \
  --solution /workspace/solution.json \
  --gt /tests/ground_truth.json \
  --reward-txt /logs/verifier/reward.txt \
  --reward-json /logs/verifier/reward.json
