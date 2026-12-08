#!/usr/bin/env bash
# NavGPT-3 (Metacognition) -- a Qwen3-VL-8B VLA that answers eight cumulative
# body-frame poses per step from a multi-view RGB history. Only its VLA runs
# here; the NavGPT-3 planner is not part of this baseline.
# Upstream: https://github.com/metacognitionai/NavGPT-3 @ f71232985b8a2edd2e2b57cc751f679c2f2b51b7
#
# This environment is the upstream README's own VLA environment: Python 3.11,
# torch 2.6.0 / torchvision 0.21.0 from the cu124 index, then
# requirements-vla.txt (transformers is pinned to 5.18.0 there -- the model
# classes subclass Qwen3-VL and break on other versions), then the clone itself,
# editable and without dependencies, so `navgpt.vla` imports from MODEL_PYTHON.
#
# Licences: the source is Apache-2.0, with navgpt/vla/{api,navigation,images}.py
# under MIT (see the clone's NOTICE). The NavGPT3-4B / NavGPT3-8B weights are AGPL-3.0.
#
# Pitfalls a first run would otherwise hit:
#   * The pyproject's own dependencies are the planner's (agent SDKs and so on),
#     not the VLA's. The clone is therefore installed with --no-deps.
#   * flash-attn is not needed. The policy asks for SDPA attention explicitly.
#   * The PyTorch CDN stalls on some networks. UV_HTTP_TIMEOUT is raised to 600s
#     and re-running is safe: uv resumes from its cache one wheel at a time.
#
# Idempotent: with the venv and the clone already in place this does nothing.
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

ENV_DIR="$EVAL_DIR/envs/navgpt3"
REPO_DIR="$EVAL_DIR/third_party/navgpt3"
CKPT_DIR="$EVAL_DIR/checkpoints/NavGPT3-8B"
UPSTREAM_URL="https://github.com/metacognitionai/NavGPT-3.git"
UPSTREAM_COMMIT="f71232985b8a2edd2e2b57cc751f679c2f2b51b7"
READY="$ENV_DIR/.insight_env_ready"

UV="${UV:-$(command -v uv || true)}"
if [ -z "$UV" ]; then
    echo "uv not found. Install it (https://docs.astral.sh/uv/) or set UV=/path/to/uv." >&2
    exit 1
fi

# --- 1. upstream code, at the pinned commit ---------------------------------
if [ "$(git -C "$REPO_DIR" rev-parse HEAD 2>/dev/null || true)" = "$UPSTREAM_COMMIT" ]; then
    echo "[navgpt3] upstream already at $UPSTREAM_COMMIT in $REPO_DIR -- nothing to do"
else
    echo "[navgpt3] cloning $UPSTREAM_URL @ $UPSTREAM_COMMIT"
    rm -rf "$REPO_DIR"
    mkdir -p "$(dirname "$REPO_DIR")"
    git init -q "$REPO_DIR"
    git -C "$REPO_DIR" remote add origin "$UPSTREAM_URL"
    # Shallow fetch of just the pinned object; full history only if the server
    # refuses fetch-by-sha.
    git -C "$REPO_DIR" fetch -q --depth 1 origin "$UPSTREAM_COMMIT" \
        || git -C "$REPO_DIR" fetch -q origin
    git -C "$REPO_DIR" checkout -q "$UPSTREAM_COMMIT"
fi

# --- 2. the virtualenv ------------------------------------------------------
if [ -f "$READY" ]; then
    echo "[navgpt3] venv already built at $ENV_DIR -- nothing to do"
else
    echo "[navgpt3] building the venv at $ENV_DIR (Python 3.11)"
    [ -x "$ENV_DIR/bin/python" ] || "$UV" venv --python 3.11 "$ENV_DIR"
    "$UV" pip install --python "$ENV_DIR/bin/python" \
        --index-url https://download.pytorch.org/whl/cu124 \
        torch==2.6.0 torchvision==0.21.0
    "$UV" pip install --python "$ENV_DIR/bin/python" -r "$REPO_DIR/requirements-vla.txt"
    "$UV" pip install --python "$ENV_DIR/bin/python" --no-deps --editable "$REPO_DIR"
    touch "$READY"
fi

echo "[navgpt3] env $ENV_DIR"
echo "[navgpt3] code $REPO_DIR"

cat <<EOF

Weights are yours to fetch -- this script never downloads them. They are
AGPL-3.0; read the licence on the model page before you do:

  hf download Metacognition-AI/NavGPT3-8B --local-dir "$CKPT_DIR"

Then run:

  MODEL_PATH=$CKPT_DIR bash scripts/eval_navgpt3.sh
EOF
