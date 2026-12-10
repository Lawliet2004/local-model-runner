#!/usr/bin/env bash
set -euo pipefail

# Production launcher for Niko1221/Strata (q4_lite sm_86 native CUDA engine)
# serving Qwen4-35B-A3B GSQ-RCO-IQ2_S at up to 131K context on 4 GB VRAM + 16 GB RAM.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

PORT="${PORT:-8081}"
HOST="${HOST:-127.0.0.1}"
CONFIG="${CONFIG:-${PROJECT_ROOT}/configs/strata_iq2s_128k_turbo.json}"
PY_BIN="${PROJECT_ROOT}/.venv-strata/bin/python"
STRATA_BIN="${PROJECT_ROOT}/engine/strata/engine/build-q4lite/strata"

if [[ ! -x "${STRATA_BIN}" ]]; then
    echo "[launch_strata] ERROR: ${STRATA_BIN} not found. Build Strata q4_lite first." >&2
    exit 1
fi
if [[ ! -f "${CONFIG}" ]]; then
    echo "[launch_strata] ERROR: Config not found: ${CONFIG}" >&2
    exit 1
fi

export NO_PROXY="127.0.0.1,localhost"
export no_proxy="127.0.0.1,localhost"
export PYTHONPATH="${PROJECT_ROOT}/engine/strata/terminal${PYTHONPATH:+:${PYTHONPATH}}"

if [[ -d "${PROJECT_ROOT}/.cuda-toolkit" ]]; then
    export LD_LIBRARY_PATH="${PROJECT_ROOT}/.cuda-toolkit/cuda_root/lib64:${PROJECT_ROOT}/.cuda-toolkit/gcc14/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
fi

exec "${PY_BIN}" -m serve.server \
    --engine strata \
    --config "${CONFIG}" \
    --host "${HOST}" \
    --port "${PORT}" \
    --no-api-key \
    "$@"
