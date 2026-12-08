#!/usr/bin/env bash
# Evaluate SimpleVLN on INSIGHT-Bench.
#
#   bash scripts/setup_simplevln_env.sh          # once: Python 3.11 + vLLM 0.18.0
#   MODEL_PATH=/path/to/SimpleVLN_Qwen35_9B_RL bash scripts/eval_simplevln.sh
#
# Upstream: https://github.com/simplevln/SimpleVLN
# The policy serves the weights from a vLLM child process on a second port,
# PORT+3 (CHILD_PORT moves it). Add MAX_EPISODES=5 for a smoke run. See
# scripts/eval_common.sh for every knob.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/eval_common.sh"

POLICY=simplevln
MODEL_PYTHON_DEFAULT="$EVAL_DIR/envs/simplevln/bin/python"
# The GPU share (gpu_memory_utilization 0.45), the sampling and the seeds live in
# the policy's own defaults. Override any with POLICY_OPTS="--opt key=value".
MODEL_ENV="HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1"
insight_bench_main
