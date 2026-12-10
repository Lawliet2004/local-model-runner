#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
HW_JSON="${PROJECT_ROOT}/configs/hardware_profile.json"
SERVER_BIN="${PROJECT_ROOT}/engine/build/bin/llama-server"

usage() {
    cat << EOF
Usage: $0 [--dry-run] <MODEL_PATH> <ENGRAM_PATH|none> [PROFILE]

Profiles:
  balanced   (default) Avalon 64K exact (q8_0/q4_0 KV, 1,080 preloaded GPU experts, 35.4 tok/s) [or ik_llama 32K if ENGINE=ik_llama]
  turbo      Avalon 64K KL-0.0126 tail-skip=7 + MTP K=5 (38.6 tok/s @ 64K)
  max-speed  Avalon 64K tail-skip=6 + dedicated MMV + MTP K=5 (40.0 tok/s warm, 49.5 tok/s peak!)
  long-ctx   Avalon 64K exact (65,536 ctx, q8_0/q4_0 KV + q8_0 indexer)
  128k       Strata FULL 131K (131,072 ctx, k8v4 streaming KV in 41 MiB VRAM, MTP-Q4, 130 tok/s prefill!)
  low-ram    ik_llama.cpp 8K ctx, q8_0 KV + f16 indexer, mmap + SSD Engram for tight RAM headroom

Optional environment variables:
  ENGINE=auto            auto | avalon | strata | ik_llama (default: auto)
  HOST=127.0.0.1         PORT=8081
  REASONING_EFFORT=low   Qwen4 reasoning effort: off | low | high | xhigh (default: low)
  DFLASH2_MODEL=<path>   Use external DFlash2 draft model (-md) instead of native MTP
  SPEC_NGRAM=1           Enable lightweight N-gram prompt lookup speculation
  MOE_TOP_P=0.88         (opt/experimental branch) Adaptive nucleus top-p expert routing
  MOE_MIN_K=5            (opt/experimental branch) Minimum experts per token for adaptive routing
  EXTRA_ARGS="..."       Additional llama-server flags
EOF
}

DRY_RUN=false
if [[ "${1:-}" == "--dry-run" ]]; then
    DRY_RUN=true
    shift
fi

if [[ $# -lt 2 ]]; then
    usage
    exit 1
fi

MODEL_PATH="$1"
ENGRAM_PATH="$2"
PROFILE="${3:-balanced}"
ENGINE="${ENGINE:-auto}"

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8081}"
REASONING_EFFORT="${REASONING_EFFORT:-low}"
REASONING_BUDGET="${REASONING_BUDGET:-2048}"

# Smart multi-engine dispatch (auto picks Avalon for 35-49.5 tok/s @ 64K and Strata for FULL 131K)
if [[ "${DRY_RUN}" == "false" ]]; then
    if [[ "${ENGINE}" == "auto" ]]; then
        if [[ "${PROFILE}" == "128k" && -x "${PROJECT_ROOT}/engine/strata/engine/build-q4lite/strata" && -f "${PROJECT_ROOT}/configs/strata_iq2s_128k_mtp.json" ]]; then
            ENGINE="strata"
        elif [[ "${PROFILE}" != "low-ram" && -x "${PROJECT_ROOT}/engine/avalon/build/bin/llama-server" ]]; then
            ENGINE="avalon"
        else
            ENGINE="ik_llama"
        fi
    fi

    if [[ "${ENGINE}" == "avalon" ]]; then
        exec env HOST="${HOST}" PORT="${PORT}" REASONING_EFFORT="${REASONING_EFFORT}" REASONING_BUDGET="${REASONING_BUDGET}" \
            "${PROJECT_ROOT}/scripts/launch_avalon.sh" "${MODEL_PATH}" "${PROFILE}"
    elif [[ "${ENGINE}" == "strata" ]]; then
        STRATA_CFG="${CONFIG:-${PROJECT_ROOT}/configs/strata_iq2s_128k_turbo.json}"
        exec env HOST="${HOST}" PORT="${PORT}" CONFIG="${STRATA_CFG}" \
            "${PROJECT_ROOT}/scripts/launch_strata.sh"
    fi
fi

if [[ "${DRY_RUN}" == "false" ]]; then
    if [[ ! -x "${SERVER_BIN}" ]]; then
        echo "[launch_qwen4] ERROR: ${SERVER_BIN} not found. Build engine first (see docs/BUILD.md)." >&2
        exit 1
    fi
    if [[ ! -f "${MODEL_PATH}" ]]; then
        echo "[launch_qwen4] ERROR: Model file not found: ${MODEL_PATH}" >&2
        exit 1
    fi
    if [[ "${ENGRAM_PATH}" != "none" && ! -f "${ENGRAM_PATH}" ]]; then
        echo "[launch_qwen4] ERROR: Engram file not found: ${ENGRAM_PATH}" >&2
        exit 1
    fi
fi

# Read detected P-core IDs and thread count from configs/hardware_profile.json
if [[ ! -f "${HW_JSON}" ]]; then
    echo "[launch_qwen4] Hardware profile missing; running scripts/probe_hw.sh..."
    "${PROJECT_ROOT}/scripts/probe_hw.sh"
fi

P_CORE_IDS="$(jq -r '.cpu.p_core_ids' "${HW_JSON}")"
P_CORE_COUNT="$(jq -r '.cpu.p_core_count' "${HW_JSON}")"
VRAM_BUDGET="$(jq -r '.gpu.recommended_vram_budget_mib' "${HW_JSON}")"

# Profile-specific tuning (auto-loads empirically tuned defaults from configs/best_tuned.env if present)
BEST_ENV="${PROJECT_ROOT}/configs/best_tuned.env"
if [[ -f "${BEST_ENV}" ]]; then
    # shellcheck disable=SC1090
    source "${BEST_ENV}"
fi

CTX_SIZE=32768
KV_TYPE="iq4_nl"
ICTK_TYPE="q8_0"
MTPROT_TYPE="q4_0"
HADAMARD_FLAGS=(-khad -vhad)
ATTN_MAX_BATCH=256
DRAFT_MAX="${DRAFT_MAX:-3}"
THREADS="${THREADS:-${P_CORE_COUNT}}"
MOE_CACHE_MIB="${MOE_CACHE_MIB:-580}"
MOE_CACHE_CPU_SHARE="${MOE_CACHE_CPU_SHARE:-0.15}"
# Keep mmap enabled so --defer-ple leaves the 11.5 GB Engram table 100% on NVMe SSD
MEM_FLAGS=()
BATCH_SIZE=512
UBATCH_SIZE=256

case "${PROFILE}" in
    balanced)
        CTX_SIZE=32768
        KV_TYPE="iq4_nl"
        ICTK_TYPE="q8_0"
        MTPROT_TYPE="q4_0"
        HADAMARD_FLAGS=(-khad -vhad)
        MOE_CACHE_MIB=440
        ;;
    max-speed)
        CTX_SIZE=8192
        KV_TYPE="iq4_nl"
        ICTK_TYPE="q8_0"
        MTPROT_TYPE="q4_0"
        HADAMARD_FLAGS=(-khad -vhad)
        DRAFT_MAX=3
        MOE_CACHE_MIB=720
        BATCH_SIZE=1024
        UBATCH_SIZE=512
        ;;
    low-ram)
        CTX_SIZE=8192
        KV_TYPE="q8_0"
        ICTK_TYPE="f16"
        MTPROT_TYPE="q8_0"
        HADAMARD_FLAGS=()
        MOE_CACHE_MIB=520
        ;;
    long-ctx)
        CTX_SIZE=65536
        KV_TYPE="iq4_nl"
        ICTK_TYPE="q8_0"
        MTPROT_TYPE="q4_0"
        HADAMARD_FLAGS=(-khad -vhad)
        MOE_CACHE_MIB=360
        ;;
    128k)
        CTX_SIZE=131072
        KV_TYPE="iq4_nl"
        ICTK_TYPE="q4_0"
        MTPROT_TYPE="q4_0"
        HADAMARD_FLAGS=(-khad -vhad)
        BATCH_SIZE=256
        UBATCH_SIZE=128
        ATTN_MAX_BATCH=128
        MOE_CACHE_MIB=0
        ;;
    *)
        echo "[launch_qwen4] ERROR: Unknown profile '${PROFILE}'" >&2
        usage
        exit 1
        ;;
esac

# Enforce K <= 4 cap to prevent MoE expert-read explosion
if [[ "${DRAFT_MAX}" -gt 4 ]]; then
    DRAFT_MAX=4
fi

# Generate surgical 3-tier -ot map & --moe-cache-mib for the actual model header (or synthetic in dry-run)
OT_PREFIX="${PROJECT_ROOT}/configs/ot_map_${PROFILE}"
EXPERT_PROF="${PROJECT_ROOT}/configs/expert_profile.json"
GEN_CMD=(python3 "${PROJECT_ROOT}/tools/gen_ot_map.py"
    --hw-profile "${HW_JSON}"
    --ctx-size "${CTX_SIZE}"
    --kv-type "${KV_TYPE}"
    --vram-budget-mib "${VRAM_BUDGET}"
    --out-prefix "${OT_PREFIX}")

if [[ -f "${MODEL_PATH}" ]]; then
    GEN_CMD+=(--model "${MODEL_PATH}")
else
    GEN_CMD+=(--synthetic-qwen4 IQ2_S)
fi
if [[ -f "${EXPERT_PROF}" ]]; then
    GEN_CMD+=(--expert-profile "${EXPERT_PROF}")
fi

"${GEN_CMD[@]}" >/dev/null

# Read generated -ot rules, and apply empirically tuned MoE VRAM cache budget + CPU share
# Keep token_embd.weight on CPU across all profiles (critical for GSQ-RCO-IQ2_S 1.02 GB BF16 embedding)
OT_ARGS=(-ot 'token_embd\.weight=CPU'
         -ot 'blk\.\d+\.ffn_(gate|up|down|gate_up)_exps\.weight=CPU'
         --moe-cache-mib "${MOE_CACHE_MIB}"
         --moe-cache-policy classlru
         --moe-cache-cpu-share "${MOE_CACHE_CPU_SHARE}")

# Speculative decoding flags (canonical ik_llama.cpp --spec-type syntax)
SPEC_ARGS=()
if [[ -n "${DFLASH2_MODEL:-}" ]]; then
    SPEC_ARGS+=(-md "${DFLASH2_MODEL}" --spec-type "dflash:n_max=${DRAFT_MAX}")
elif [[ "${SPEC_NGRAM:-0}" == "1" ]]; then
    SPEC_ARGS+=(--spec-type "ngram-simple:n_max=${DRAFT_MAX},n_min=1" --spec-type "mtp:n_max=${DRAFT_MAX},n_min=1")
else
    SPEC_ARGS+=(--spec-type "mtp:n_max=${DRAFT_MAX},n_min=1" -mtprot "${MTPROT_TYPE}")
fi

# Tier 3 SSD Engram flags
ENGRAM_ARGS=()
if [[ "${ENGRAM_PATH}" != "none" ]]; then
    ENGRAM_ARGS+=(--ple-file "${ENGRAM_PATH}" --defer-ple)
fi

# Experimental adaptive top-p routing flags (opt/experimental build only)
EXP_ARGS=()
if [[ -n "${MOE_TOP_P:-}" ]]; then
    EXP_ARGS+=(--moe-top-p "${MOE_TOP_P}")
fi
if [[ -n "${MOE_MIN_K:-}" ]]; then
    EXP_ARGS+=(--moe-min-k "${MOE_MIN_K}")
fi

# CUDA runtime library path if built against local .cuda-toolkit
if [[ -d "${PROJECT_ROOT}/.cuda-toolkit" ]]; then
    CUDA_LIB_DIRS="$(find "${PROJECT_ROOT}/.cuda-toolkit" -type d -name lib 2>/dev/null | tr '\n' ':' | sed 's/:$//')"
    export LD_LIBRARY_PATH="${CUDA_LIB_DIRS}:${LD_LIBRARY_PATH:-}"
fi

CMD=(
    taskset -c "${P_CORE_IDS}"
    "${SERVER_BIN}"
    -m "${MODEL_PATH}"
    --alias qwen4-35b-a3b
    --host "${HOST}"
    --port "${PORT}"
    --jinja
    --reasoning-effort "${REASONING_EFFORT}"
    --reasoning-budget "${REASONING_BUDGET}"
    --temp 0.6
    --top-p 0.95
    --min-p 0.05
    --repeat-penalty 1.08
    --repeat-last-n 256
    --ctx-checkpoints 4
    --cache-ram 512
    -ngl 99
    -t "${THREADS}"
    -tb "${THREADS}"
    -c "${CTX_SIZE}"
    -b "${BATCH_SIZE}"
    -ub "${UBATCH_SIZE}"
    -amb "${ATTN_MAX_BATCH}"
    -fa on
    -ctk "${KV_TYPE}"
    -ctv "${KV_TYPE}"
    -ictk "${ICTK_TYPE}"
    "${HADAMARD_FLAGS[@]}"
    "${MEM_FLAGS[@]}"
    "${OT_ARGS[@]}"
    "${ENGRAM_ARGS[@]}"
    "${SPEC_ARGS[@]}"
    "${EXP_ARGS[@]}"
)

if [[ -n "${EXTRA_ARGS:-}" ]]; then
    # shellcheck disable=SC2206
    EXTRA_ARR=(${EXTRA_ARGS})
    CMD+=("${EXTRA_ARR[@]}")
fi

echo "[launch_qwen4] Profile=${PROFILE} | P-cores=${P_CORE_IDS} (${P_CORE_COUNT}T) | API=http://${HOST}:${PORT}/v1 (alias: qwen4-35b-a3b)"
if [[ "${DRY_RUN}" == "true" ]]; then
    printf '[dry-run] '
    printf '%q ' "${CMD[@]}"
    echo ""
    exit 0
fi

exec "${CMD[@]}"
