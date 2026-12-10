#!/usr/bin/env bash
set -euo pipefail

# Lean, login-free Qwen Code launcher wired directly to local Qwen4-35B-A3B llama-server.
# Uses --bare + --exclude-tools to slash startup prompt bloat by >60% (~3.5K vs ~10.7K tokens).

PORT="${PORT:-8081}"
BASE_URL="${OPENAI_BASE_URL:-http://127.0.0.1:${PORT}/v1}"
MODEL="${OPENAI_MODEL:-qwen4-35b-a3b}"
QWEN_BIN="${QWEN_BIN:-$(command -v qwen || echo "${HOME}/.local/bin/qwen")}"

if [[ ! -x "${QWEN_BIN}" ]]; then
    echo "[run_qwen_code] ERROR: qwen binary not found. Install with: npm install -g @qwen-code/qwen-code@latest" >&2
    exit 1
fi

export NO_PROXY="127.0.0.1,localhost"
export no_proxy="127.0.0.1,localhost"
export OPENAI_API_KEY="local"
export OPENAI_BASE_URL="${BASE_URL}"
export OPENAI_MODEL="${MODEL}"

exec "${QWEN_BIN}" \
    --auth-type openai \
    --openai-api-key local \
    --openai-base-url "${BASE_URL}" \
    -m "${MODEL}" \
    --bare \
    --advisor off \
    --workflow-mode off \
    --exclude-tools notebook_edit get_goal update_goal \
    "$@"
