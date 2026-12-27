#!/usr/bin/env bash
set -euo pipefail

# Production launcher for patched freriadoc/Avalon (CUDA sm_86 banded-slab MoE cache +
# compute-buffer borrowing + KV-tail expert preloading [patches/03..05]).
# Serves Qwen4-35B-A3B GSQ-RCO-IQ2_S at 35-49.5 tok/s (64K ctx) on 4 GB RTX 2050 + 16 GB DDR5.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

MODEL_PATH="${1:-${PROJECT_ROOT}/models/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf}"
PROFILE="${2:-${PROFILE:-turbo}}"
MODE="${MODE:-}"
shift $(( $# >= 2 ? 2 : $# )) || true

PORT="${PORT:-8081}"
HOST="${HOST:-127.0.0.1}"
THREADS="${THREADS:-4}"
HOSTED_THREADS="${HOSTED_THREADS:-}"
CTX_SIZE="${CTX_SIZE:-65536}"
# Keep ubatch=256: shrinks borrowed CUDA compute buffer from 110.3 MiB to 39.9 MiB so it always fits
# inside the ~106 MiB slab gap next to the MTP draft loan + prefetch zones (100% OOM-proof multi-turn).
UBATCH_SIZE="${UBATCH_SIZE:-256}"
BATCH_SIZE="${BATCH_SIZE:-2048}"
KV_K="${KV_K:-q8_0}"
KV_V="${KV_V:-q4_0}"
DRAFT_MAX="${DRAFT_MAX:-}"
REASONING_EFFORT="${REASONING_EFFORT:-low}"
REASONING_BUDGET="${REASONING_BUDGET:-2048}"
if [[ "${LLAMA_ARG_REASONING:-on}" == "off" ]]; then
    REASONING_EFFORT=none
    REASONING_BUDGET=0
fi
SLOT_SAVE_PATH="${SLOT_SAVE_PATH:-${HOME}/.pi/agent/avalon-slots}"
mkdir -p "${SLOT_SAVE_PATH}"
USE_FRSPEC="${USE_FRSPEC:-1}"
TAIL_SKIP="${TAIL_SKIP:-}"
CPU_OVERLAP="${CPU_OVERLAP:-0}"
# Reserve 260 MiB (granted=435 MiB): drops prefetch zones from 2 -> 0 so the entire ~435 MiB
# banded slab is contiguous for GGML_SCHED_BORROW_COMPUTE=1 (eliminates 106 MiB gap OOM past 31K ctx!).
MOE_RESERVE_MB="${MOE_RESERVE_MB:-260}"
BAND_MB="${BAND_MB:-16}"
# Keep RING_PREFILL=0: enabling ring prefetch carves 2x110 MiB holes into the 445 MiB banded slab,
# fragmenting it below the 110 MiB contiguous borrow needed by GGML_SCHED_BORROW_COMPUTE=1 on 4 GB VRAM.
RING_PREFILL="${RING_PREFILL:-0}"

SERVER_BIN="${PROJECT_ROOT}/engine/avalon/build/bin/llama-server"
MTP_GGUF="${PROJECT_ROOT}/models/qwen4-iq2s-mtp-blk40-shared.gguf"
DRAFT_VOCAB="${PROJECT_ROOT}/engine/avalon/data/draft-vocab/en.bin"
PROFILE_BIN="${PROFILE_BIN:-${PROJECT_ROOT}/models/moe-cache-ranking.bin}"

if [[ ! -x "${SERVER_BIN}" ]]; then
    echo "[launch_avalon] ERROR: ${SERVER_BIN} not found. Build Avalon first (see docs/BUILD.md)." >&2
    exit 1
fi

case "${PROFILE}" in
    exact|64k|balanced|persistent)
        CTX_SIZE=65536
        if [[ "${MODE}" == "turbo" ]]; then
            TAIL_SKIP="${TAIL_SKIP:-6}"
            DRAFT_MAX="${DRAFT_MAX:-5}"
            HOSTED_THREADS="${HOSTED_THREADS:-6}"
        elif [[ "${MODE}" == "fast" ]]; then
            TAIL_SKIP="${TAIL_SKIP:-7}"
            DRAFT_MAX="${DRAFT_MAX:-5}"
            HOSTED_THREADS="${HOSTED_THREADS:-6}"
        else
            TAIL_SKIP="${TAIL_SKIP:-0}"
            DRAFT_MAX="${DRAFT_MAX:-5}"
            HOSTED_THREADS="${HOSTED_THREADS:-8}"
        fi
        ;;
    turbo)
        # KL 0.0126 tail-skip=7 + MTP K=5 + 1,080 preloaded GPU experts (~38-42 tok/s @ 64K)
        CTX_SIZE=65536
        TAIL_SKIP="${TAIL_SKIP:-7}"
        DRAFT_MAX="${DRAFT_MAX:-5}"
        HOSTED_THREADS="${HOSTED_THREADS:-6}"
        ;;
    max-speed)
        # Aggressive tail-skip=6 + MTP K=5 + dedicated MMV (~40 tok/s warm, 49.5 tok/s peak @ 64K)
        CTX_SIZE=65536
        TAIL_SKIP="${TAIL_SKIP:-6}"
        DRAFT_MAX="${DRAFT_MAX:-5}"
        HOSTED_THREADS="${HOSTED_THREADS:-6}"
        ;;
    32k)
        CTX_SIZE=32768
        TAIL_SKIP="${TAIL_SKIP:-7}"
        DRAFT_MAX="${DRAFT_MAX:-5}"
        HOSTED_THREADS="${HOSTED_THREADS:-6}"
        MOE_RESERVE_MB="${MOE_RESERVE_MB:-240}"
        ;;
    *)
        TAIL_SKIP="${TAIL_SKIP:-7}"
        DRAFT_MAX="${DRAFT_MAX:-5}"
        HOSTED_THREADS="${HOSTED_THREADS:-6}"
        ;;
esac

if [[ -d "${PROJECT_ROOT}/.cuda-toolkit" ]]; then
    export LD_LIBRARY_PATH="${PROJECT_ROOT}/.cuda-toolkit/cuda_root/lib64:${PROJECT_ROOT}/.cuda-toolkit/gcc14/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
fi

export NO_PROXY="127.0.0.1,localhost"
export no_proxy="127.0.0.1,localhost"

# Banded slab (all 18 mixed-quant shapes) + compute buffer borrowing (+~220 MiB VRAM experts!)
export GGML_MOE_CACHE_BAND_MB="${BAND_MB}"
export GGML_SCHED_BORROW_COMPUTE="${GGML_SCHED_BORROW_COMPUTE:-1}"
export GGML_CUDA_MOE_CACHE_MODE="${MOE_CACHE_MODE:-on}"
export GGML_CUDA_MOE_CACHE_MIN_EXPERT_KB="${MOE_MIN_EXPERT_KB:-128}"
export GGML_CUDA_MOE_CACHE_RESERVE_MB="${MOE_RESERVE_MB}"
export GGML_CUDA_MOE_TAIL_SKIP="${TAIL_SKIP}"
export GGML_CUDA_MOE_HOSTED_THREADS="${HOSTED_THREADS}"
export GGML_CUDA_MOE_CACHE_DEDICATED_MMV="${DEDICATED_MMV:-1}"
export GGML_CUDA_MOE_CACHE_DOWN_DEDICATED_MMV="${DEDICATED_MMV:-1}"
export GGML_CUDA_MOE_RING_PREFILL="${RING_PREFILL}"
export LLAMA_MTP_TOP_K="${LLAMA_MTP_TOP_K:-1024}"

# Keep host Linux page cache maximized (~7.5 GiB) for CPU miss compute instead of locking RAM arena
export GGML_CUDA_MOE_ARENA_MB="${GGML_CUDA_MOE_ARENA_MB:-0}"
export GGML_CUDA_MOE_PIN="${GGML_CUDA_MOE_PIN:-0}"

# Preload ALL ~1,080 hottest Zipf experts into BOTH base banded slab and KV-lent slots (patches/05)
if [[ -f "${PROFILE_BIN}" ]]; then
    export GGML_CUDA_MOE_CACHE_PRELOAD="${PROFILE_BIN}"
    export GGML_CUDA_MOE_CACHE_PRELOAD_KV="${PRELOAD_KV:-1}"
    export GGML_CUDA_MOE_CACHE_PRELOAD_FREE="${PRELOAD_FREE:-0}"
fi

SPEC_ARGS=(--spec-type "ngram-simple,draft-mtp" --spec-draft-n-max "${DRAFT_MAX}" --spec-draft-backend-sampling -ubd 32 -ctkd "${KV_K}" -ctvd "${KV_V}")
if [[ "${USE_FRSPEC}" == "1" && -f "${MTP_GGUF}" && -f "${DRAFT_VOCAB}" ]]; then
    SPEC_ARGS+=(-md "${MTP_GGUF}" --spec-draft-vocab "${DRAFT_VOCAB}" -cmoed)
fi

echo "[launch_avalon] Profile=${PROFILE} | ctx=${CTX_SIZE} | KV=${KV_K}/${KV_V} | tail_skip=${TAIL_SKIP} | K=${DRAFT_MAX} | hosted_t=${HOSTED_THREADS} | API=http://${HOST}:${PORT}/v1"

# Do NOT pin to 6 cores with taskset: letting fill_worker/CUDA dispatch use SMT siblings eliminates spin contention (+7.9%)
exec "${SERVER_BIN}" \
    -m "${MODEL_PATH}" \
    --alias qwen4-35b-a3b \
    --host "${HOST}" \
    --port "${PORT}" \
    --jinja \
    --parallel 1 \
    -fit off \
    -ngl 99 \
    -bs \
    -t "${THREADS}" \
    -tb 6 \
    -c "${CTX_SIZE}" \
    -b "${BATCH_SIZE}" \
    -ub "${UBATCH_SIZE}" \
    -fa on \
    -ctk "${KV_K}" \
    -ctv "${KV_V}" \
    -ot 'token_embd\.weight=CPU,blk\.\d+\.ffn_(gate|up|down|gate_up)_exps\.weight=CPU' \
    --moe-cache-cpu-overlap "${CPU_OVERLAP}" \
    --reasoning-effort "${REASONING_EFFORT}" \
    --reasoning-budget "${REASONING_BUDGET}" \
    --temp 0.6 \
    --top-p 0.95 \
    --min-p 0.05 \
    --repeat-penalty 1.08 \
    --repeat-last-n 256 \
    --ctx-checkpoints 8 \
    --cache-ram 512 \
    --slots \
    --slot-save-path "${SLOT_SAVE_PATH}" \
    "${SPEC_ARGS[@]}" \
    "$@"
