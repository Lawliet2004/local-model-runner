#!/usr/bin/env bash
set -euo pipefail

# Automated keep/revert sweep over hot-expert cache size, MTP draft depth (K=2,3,4),
# P-core thread count, and adaptive top-p threshold.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
HW_JSON="${PROJECT_ROOT}/configs/hardware_profile.json"
BEST_ENV="${PROJECT_ROOT}/configs/best_tuned.env"
SERVER_BIN="${PROJECT_ROOT}/engine/build/bin/llama-server"
PROMPTS_JSON="${SCRIPT_DIR}/prompts.json"
RESULTS_CSV="${SCRIPT_DIR}/results.csv"

DRY_RUN=false
if [[ "${1:-}" == "--dry-run" ]]; then
    DRY_RUN=true
    shift
fi

if [[ $# -lt 2 ]]; then
    echo "Usage: $0 [--dry-run] <MODEL_PATH> <ENGRAM_PATH|none>"
    exit 1
fi

MODEL_PATH="$1"
ENGRAM_PATH="$2"
MODEL_BASE="$(basename "${MODEL_PATH}")"
P_CORE_IDS="$(jq -r '.cpu.p_core_ids' "${HW_JSON}")"
P_CORE_COUNT="$(jq -r '.cpu.p_core_count' "${HW_JSON}")"
PORT="${AUTOTUNE_PORT:-8091}"

CACHE_SWEEP=(650 750 820)
DRAFT_SWEEP=(2 3 4)
THREAD_SWEEP=("${P_CORE_COUNT}" "$((P_CORE_COUNT > 4 ? P_CORE_COUNT - 2 : P_CORE_COUNT))")
TOPP_SWEEP=(1.0 0.92 0.88 0.85)

HAS_ADAPTIVE_TOPP=false
if [[ -x "${SERVER_BIN}" ]] && ("${SERVER_BIN}" --help 2>&1 || true) | grep -F -- "--moe-top-p" >/dev/null 2>&1; then
    HAS_ADAPTIVE_TOPP=true
fi

echo "[auto_tune] Sweep space: cache=(${CACHE_SWEEP[*]}) MiB, K=(${DRAFT_SWEEP[*]}), threads=(${THREAD_SWEEP[*]}), top_p=(${TOPP_SWEEP[*]})"

if [[ "${DRY_RUN}" == "true" ]]; then
    echo "[auto_tune:dry-run] Would sweep $(( ${#CACHE_SWEEP[@]} + ${#DRAFT_SWEEP[@]} + ${#THREAD_SWEEP[@]} + ${#TOPP_SWEEP[@]} )) coordinate-descent steps and save winner to ${BEST_ENV}"
    exit 0
fi

if [[ -d "${PROJECT_ROOT}/.cuda-toolkit" ]]; then
    CUDA_LIB_DIRS="$(find "${PROJECT_ROOT}/.cuda-toolkit" -type d -name lib 2>/dev/null | tr '\n' ':' | sed 's/:$//')"
    export LD_LIBRARY_PATH="${CUDA_LIB_DIRS}:${LD_LIBRARY_PATH:-}"
fi

# Coordinate descent: optimize one axis at a time, keeping only verified speedups (sanity_ok==1 & vram<=3750)
BEST_CACHE=850
BEST_K=4
BEST_THREADS="${P_CORE_COUNT}"
BEST_TOPP="1.0"
BEST_TPS="0.0"

export NO_PROXY="127.0.0.1,localhost"
export no_proxy="127.0.0.1,localhost"

eval_candidate() {
    local cache="$1" k="$2" threads="$3" topp="$4" label="$5"
    local extra=(-ot 'blk\.\d+\.ffn_(gate|up|down|gate_up)_exps\.weight=CPU' --moe-cache-mib "${cache}" --moe-cache-policy classlru --moe-cache-cpu-share 0.25 --spec-type "mtp:n_max=${k},n_min=1")
    if [[ "${topp}" != "1.0" ]]; then
        if [[ "${HAS_ADAPTIVE_TOPP}" == "false" ]]; then
            echo "0.0,0.0,0.0,0,0,0"
            return 0
        fi
        extra+=(--moe-top-p "${topp}" --moe-min-k 5)
    fi
    local engram_args=()
    [[ "${ENGRAM_PATH}" != "none" ]] && engram_args=(--ple-file "${ENGRAM_PATH}" --defer-ple)

    local log_file="${SCRIPT_DIR}/tmp_autotune.log"
    taskset -c "${P_CORE_IDS}" "${SERVER_BIN}" \
        -m "${MODEL_PATH}" --alias qwen4-35b-a3b --host 127.0.0.1 --port "${PORT}" \
        -ngl 99 -t "${threads}" -tb "${threads}" -c 8192 -fa on -ctk q4_0 -ctv q4_0 -ictk q4_0 \
        "${engram_args[@]}" "${extra[@]}" >"${log_file}" 2>&1 &
    local pid=$!

    local ready=false
    for _ in $(seq 1 90); do
        if curl --noproxy '*' -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
            ready=true; break
        fi
        kill -0 "${pid}" 2>/dev/null || break
        sleep 1
    done
    if [[ "${ready}" == "false" ]]; then
        kill "${pid}" 2>/dev/null || true
        echo "0.0,0.0,0.0,9999,0,0"
        return 0
    fi

    local res
    res="$(python3 - "${PORT}" "${PROMPTS_JSON}" "${pid}" << 'PYEOF'
import json, re, subprocess, sys, urllib.request
port, prompts, pid = int(sys.argv[1]), json.loads(open(sys.argv[2]).read()), int(sys.argv[3])
preds, pps, peak_vram, ok = [], [], 0, 1
try:
    for item in prompts:
        payload = json.dumps({
            "model": "qwen4-35b-a3b",
            "messages": [{"role": "user", "content": item["prompt"]}],
            "temperature": 0.0, "seed": 42, "max_tokens": 160, "cache_prompt": False
        }).encode()
        req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=payload, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=240) as r:
            d = json.loads(r.read().decode())
        try:
            v = int(subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True).strip().splitlines()[0])
            peak_vram = max(peak_vram, v)
        except Exception:
            pass
        t = d.get("timings", {})
        preds.append(float(t.get("predicted_per_second", 0.0)))
        pps.append(float(t.get("prompt_per_second", 0.0)))
        txt = d.get("choices", [{}])[0].get("message", {}).get("content", "")
        if not txt.strip() or not re.search(item["expect_regex"], txt, re.IGNORECASE):
            ok = 0
    print(f"{sum(preds)/len(preds):.2f},{sum(pps)/len(pps):.2f},0.0,{peak_vram},0,{ok}")
except Exception:
    print("0.0,0.0,0.0,9999,0,0")
PYEOF
)"
    kill "${pid}" 2>/dev/null || true
    wait "${pid}" 2>/dev/null || true

    local ts
    ts="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "${ts},${label},auto_tune,${MODEL_BASE},8192,${cache},${k},${threads},${topp},${res}" >> "${RESULTS_CSV}"
    echo "${res}"
}

try_update() {
    local cache="$1" k="$2" threads="$3" topp="$4" label="$5"
    local out
    out="$(eval_candidate "${cache}" "${k}" "${threads}" "${topp}" "${label}")"
    local tps vram ok
    tps="$(echo "${out}" | cut -d, -f1)"
    vram="$(echo "${out}" | cut -d, -f4)"
    ok="$(echo "${out}" | cut -d, -f6)"
    local better
    better="$(python3 -c "print(1 if (${ok}==1 and ${vram}<=3750 and float('${tps}') > float('${BEST_TPS}')) else 0)")"
    if [[ "${better}" == "1" ]]; then
        BEST_TPS="${tps}"
        BEST_CACHE="${cache}"
        BEST_K="${k}"
        BEST_THREADS="${threads}"
        BEST_TOPP="${topp}"
        echo "[auto_tune] KEEP ${label}: ${tps} tok/s (VRAM=${vram} MiB)"
    else
        echo "[auto_tune] REVERT ${label}: ${tps} tok/s (VRAM=${vram} MiB, sanity=${ok})"
    fi
}

for c in "${CACHE_SWEEP[@]}";   do try_update "${c}" "${BEST_K}" "${BEST_THREADS}" "${BEST_TOPP}" "sweep_cache_${c}"; done
for k in "${DRAFT_SWEEP[@]}";   do try_update "${BEST_CACHE}" "${k}" "${BEST_THREADS}" "${BEST_TOPP}" "sweep_k_${k}"; done
for t in "${THREAD_SWEEP[@]}";  do try_update "${BEST_CACHE}" "${BEST_K}" "${t}" "${BEST_TOPP}" "sweep_t_${t}"; done
if [[ "${HAS_ADAPTIVE_TOPP}" == "true" ]]; then
    for p in "${TOPP_SWEEP[@]}"; do try_update "${BEST_CACHE}" "${BEST_K}" "${BEST_THREADS}" "${p}" "sweep_topp_${p}"; done
fi

cat > "${BEST_ENV}" << EOF
# Auto-tuned best Qwen4-35B-A3B parameters (best: ${BEST_TPS} tok/s)
MOE_CACHE_MIB=${BEST_CACHE}
DRAFT_MAX=${BEST_K}
THREADS=${BEST_THREADS}
MOE_TOP_P=${BEST_TOPP}
EOF
echo "[auto_tune] Saved optimal config to ${BEST_ENV} (${BEST_TPS} tok/s)"
