#!/usr/bin/env bash
# SimpleVLN -- a native multimodal LLM (Qwen3-VL / Qwen3.5 backbones) that reads
# a sampled visual history plus the current frame and answers with words:
# "move forward 75 cm, turn left 30 degrees". Paper: https://arxiv.org/abs/2610.23203
#
# This environment pins Python 3.11 and vLLM 0.18.0 (upstream's
# eval/requirements-vllm.txt), which brings its own torch (2.10.0, cu128), with
# transformers 4.57.6 -- the versions the published INSIGHT-Bench run used.
# Upstream: https://github.com/simplevln/SimpleVLN @ 89b72a59c8f7feb805c0918e43dd5bfbdd7c48cc
#
# Nothing of upstream's code is imported: the prompt, the history sampling and
# the reply parser of SimpleVLN_Agent.act (eval/vln/eval.py) are transcribed into
# policies/simplevln, so this script clones nothing. The policy starts
# `vllm serve` from this same virtualenv as a child process.
#
# Pitfalls a first run would otherwise hit:
#   * vLLM's ZMQ ipc socket path must fit in 107 bytes, so the child's TMPDIR is
#     /tmp/svln whatever yours is. Move it with --opt child_tmpdir=<short path>.
#   * The 9B checkpoint is stored in float32 (about 38 GB on disk) and served in
#     bfloat16. gpu_memory_utilization 0.45 is the share the published run used;
#     Isaac Sim needs about 13 GB of the same card beside it.
#   * The SFT checkpoints (SimpleVLN_*_SFT) ship processor metadata in the newer
#     transformers layout, which this transformers does not read; this policy
#     does not convert it. The published run's RL checkpoint needed no conversion.
#
# Idempotent: with the venv already in place this does nothing.
set -euo pipefail

EVAL_DIR="${EVAL_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"

# Caches default under $EVAL_DIR so a machine with a small root disk works; any
# of these already set in your environment is used as it stands.
export UV_CACHE_DIR="${UV_CACHE_DIR:-$EVAL_DIR/.cache/uv}"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$EVAL_DIR/.cache/pip}"
export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-$EVAL_DIR/.cache/uv-python}"
export HF_HOME="${HF_HOME:-$EVAL_DIR/.cache/hf}"
export TMPDIR="${TMPDIR:-$EVAL_DIR/.cache/tmp}"
export UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-600}"
mkdir -p "$UV_CACHE_DIR" "$PIP_CACHE_DIR" "$UV_PYTHON_INSTALL_DIR" "$HF_HOME" "$TMPDIR"

ENV_DIR="$EVAL_DIR/envs/simplevln"
CKPT_DIR="$EVAL_DIR/checkpoints/SimpleVLN_Qwen35_9B_RL"
READY="$ENV_DIR/.insight_env_ready"

UV="${UV:-$(command -v uv || true)}"
if [ -z "$UV" ]; then
    echo "uv not found. Install it (https://docs.astral.sh/uv/) or set UV=/path/to/uv." >&2
    exit 1
fi

if [ -f "$READY" ]; then
    echo "[simplevln] venv already built at $ENV_DIR -- nothing to do"
else
    echo "[simplevln] building the venv at $ENV_DIR (Python 3.11)"
    [ -x "$ENV_DIR/bin/python" ] || "$UV" venv --python 3.11 "$ENV_DIR"
    "$UV" pip install --python "$ENV_DIR/bin/python" \
        "vllm==0.18.0" "transformers==4.57.6" "pillow" "numpy"
    touch "$READY"
fi

echo "[simplevln] env $ENV_DIR"

cat <<EOF

Weights are yours to fetch -- this script never downloads them. The published
INSIGHT-Bench run used the Qwen3.5-9B checkpoint after RL:

  hf download honglyhly/SimpleVLN_Qwen35_9B_RL --local-dir "$CKPT_DIR"

(The other checkpoints are listed in upstream's README; the RL ones are
honglyhly/SimpleVLN_Qwen3VL_4B_RL, _Qwen3VL_8B_RL and _Qwen35_4B_RL.)

Then run:

  MODEL_PATH=$CKPT_DIR bash scripts/eval_simplevln.sh
EOF
