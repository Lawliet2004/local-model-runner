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

if [[ -z "${QWEN_CODE_CONTEXT_WINDOW:-}" ]]; then
    DETECTED_CTX="$(curl -s --max-time 1 "${BASE_URL}/models" 2>/dev/null | python3 -c '
import json, sys
try:
    d = json.load(sys.stdin)
    ctx = (d.get("data") or [{}])[0].get("meta", {}).get("n_ctx")
    if isinstance(ctx, int) and ctx > 0:
        print(ctx)
except Exception:
    pass
' || true)"
    export QWEN_CODE_CONTEXT_WINDOW="${DETECTED_CTX:-65536}"
fi

# Sync Qwen Code's local catalog cache (~/.qwen/model-registry.json) to the server's actual n_ctx
# (otherwise models.dev caches 991,808 for qwen4-35b-a3b and --bare ignores settings.json).
export QWEN_CODE_MODELS_DEV_REFRESH="${QWEN_CODE_MODELS_DEV_REFRESH:-0}"
python3 - "${MODEL}" "${QWEN_CODE_CONTEXT_WINDOW}" "${HOME}/.qwen/model-registry.json" <<'PY' 2>/dev/null || true
import datetime, json, os, sys
model_id, ctx_s, reg_path = sys.argv[1], sys.argv[2], sys.argv[3]
if not os.path.exists(reg_path) or not ctx_s.isdigit():
    sys.exit(0)
ctx = int(ctx_s)
with open(reg_path, "r", encoding="utf-8") as f:
    data = json.load(f)
models = data.setdefault("models", {})
entry = models.setdefault(model_id, {"context": ctx, "output": 32768})
entry["context"] = ctx
entry["output"] = min(int(entry.get("output") or 32768), ctx)
data["fetchedAt"] = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000Z")
tmp = reg_path + ".tmp"
with open(tmp, "w", encoding="utf-8") as f:
    json.dump(data, f, indent=2)
os.replace(tmp, reg_path)
PY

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
