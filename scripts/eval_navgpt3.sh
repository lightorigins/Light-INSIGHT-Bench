#!/usr/bin/env bash
# Evaluate NavGPT-3 (VLA only, its four native views) on INSIGHT-Bench.
#
#   MODEL_PATH=/path/to/checkpoints/NavGPT3-8B \
#   MODEL_PYTHON=/path/to/envs/navgpt3/bin/python \
#   bash scripts/eval_navgpt3.sh
#
# The model environment is NavGPT-3's own VLA environment, with `navgpt`
# importable; scripts/setup_navgpt3_env.sh builds it (MODEL_PYTHON then defaults
# to it) and prints the weight download:
#   hf download Metacognition-AI/NavGPT3-8B --local-dir checkpoints/NavGPT3-8B
# A clone that is not installed into MODEL_PYTHON can be named with UPSTREAM_REPO
# instead; it goes on the model's PYTHONPATH.
#
# Upstream: https://github.com/metacognitionai/NavGPT-3
# Add MAX_EPISODES=5 for a smoke run. See scripts/eval_common.sh for every knob.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/eval_common.sh"

POLICY=navgpt3
MODEL_PYTHON_DEFAULT="$EVAL_DIR/envs/navgpt3/bin/python"
UPSTREAM_PYTHONPATH="${UPSTREAM_REPO:-}"
MODEL_ENV="HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1"
# The camera layout, the seed and the frame cache live in the policy's own
# defaults. Override any with POLICY_OPTS="--opt seed=...".
insight_bench_main
