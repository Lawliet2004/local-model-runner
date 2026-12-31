#!/usr/bin/env bash
set -euo pipefail

# Production launcher for Niko1221/Strata (q4_lite sm_86 native CUDA engine)
# serving Qwen4-35B-A3B GSQ-RCO-IQ2_S at up to 131K context on 4 GB VRAM + 16 GB RAM.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

PORT="${PORT:-8081}"
HOST="${HOST:-127.0.0.1}"
PROFILE="${PROFILE:-131k}"
MODE="${MODE:-exact}"
case "${MODE}" in
    exact)
        export STRATA_ROUTE_TAIL_SKIP="${STRATA_ROUTE_TAIL_SKIP:-0}"
        export STRATA_ROUTE_TAIL_SKIP_SSD="${STRATA_ROUTE_TAIL_SKIP_SSD:-0}"
        export STRATA_ROUTE_PRIOR="${STRATA_ROUTE_PRIOR:-0}"
        ;;
    ssd-fast)
        export STRATA_ROUTE_TAIL_SKIP="${STRATA_ROUTE_TAIL_SKIP:-3}"
        export STRATA_ROUTE_TAIL_SKIP_SSD="${STRATA_ROUTE_TAIL_SKIP_SSD:-1}"
        export STRATA_ROUTE_PRIOR="${STRATA_ROUTE_PRIOR:-0}"
        ;;
    fast)
        export STRATA_ROUTE_TAIL_SKIP="${STRATA_ROUTE_TAIL_SKIP:-4}"
        export STRATA_ROUTE_TAIL_SKIP_SSD="${STRATA_ROUTE_TAIL_SKIP_SSD:-0}"
        export STRATA_ROUTE_PRIOR="${STRATA_ROUTE_PRIOR:-0}"
        ;;
    turbo)
        export STRATA_ROUTE_TAIL_SKIP="${STRATA_ROUTE_TAIL_SKIP:-3}"
        export STRATA_ROUTE_TAIL_SKIP_SSD="${STRATA_ROUTE_TAIL_SKIP_SSD:-0}"
        export STRATA_ROUTE_PRIOR="${STRATA_ROUTE_PRIOR:-1.0}"
        ;;
    *)
        echo "[launch_strata] ERROR: Unknown MODE=${MODE} (supported: exact, ssd-fast, fast, turbo)" >&2
        exit 1
        ;;
esac
if [[ -z "${CONFIG:-}" ]]; then
    case "${PROFILE}" in
        131k|128k)
            CONFIG="${PROJECT_ROOT}/configs/strata_udiq2xs_131k_peak.json"
            ;;
        131k-recall|recall)  # k8v4 KV: higher precision, slower; q4_0 also recalled 3/3 at 129K with MODE=exact
            CONFIG="${PROJECT_ROOT}/configs/strata_iq2s_131k_recall.json"
            ;;
        262k|256k)
            CONFIG="${PROJECT_ROOT}/configs/strata_iq2s_262k_peak.json"
            ;;
        *)
            echo "[launch_strata] ERROR: Unknown PROFILE=${PROFILE} (supported: 131k, 131k-recall, 262k)" >&2
            exit 1
            ;;
    esac
fi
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

SLOT_SAVE_PATH="${SLOT_SAVE_PATH:-${HOME}/.pi/agent/strata-slots}"
mkdir -p "${SLOT_SAVE_PATH}"

# Say why the RAM tier will be small, if it will be. Never blocks the launch unless PREFLIGHT=strict.
case "${PREFLIGHT:-warn}" in
    off) ;;
    strict) python3 "${SCRIPT_DIR}/preflight.py" --strict ;;
    *) python3 "${SCRIPT_DIR}/preflight.py" --quiet || true ;;
esac

exec "${PY_BIN}" -m serve.server \
    --engine strata \
    --config "${CONFIG}" \
    --host "${HOST}" \
    --port "${PORT}" \
    --slot-save-path "${SLOT_SAVE_PATH}" \
    --no-api-key \
    "$@"
