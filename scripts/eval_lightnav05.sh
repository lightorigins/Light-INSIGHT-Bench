#!/usr/bin/env bash
# Evaluate LightNav-0.5 on INSIGHT-Bench.
#
#   MODEL_PATH=/path/to/checkpoints/LightNav-0.5 \
#   MODEL_PYTHON=/path/to/LightNav-0.5/.venv/bin/python \
#   bash scripts/eval_lightnav05.sh
#
# The model environment is LightNav-0.5's own virtualenv, built by its repository:
#   git clone https://github.com/lightorigins/LightNav-0.5 && cd LightNav-0.5
#   python3.11 -m venv .venv && . .venv/bin/activate && pip install -e ".[vllm]"
#   hf download LightOriginsHQ/LightNav-0.5 --local-dir checkpoints/LightNav-0.5
#
# Add MAX_EPISODES=5 for a smoke run. See scripts/eval_common.sh for every knob.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/eval_common.sh"

POLICY=lightnav05
# The GPU share and the inference cadence (execute_chunk, default 3) live in the
# policy's own defaults. Override either with POLICY_OPTS="--opt execute_chunk=1".
insight_bench_main
