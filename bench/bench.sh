#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
HW_JSON="${PROJECT_ROOT}/configs/hardware_profile.json"
SERVER_BIN="${PROJECT_ROOT}/engine/build/bin/llama-server"
PROMPTS_JSON="${SCRIPT_DIR}/prompts.json"
RESULTS_CSV="${SCRIPT_DIR}/results.csv"

DRY_RUN=false
CONFIGS="baseline,hot-experts,mtp-k3,mtp-k4,adaptive-topk"
PORT="${BENCH_PORT:-8089}"
MAX_TOKENS="${BENCH_MAX_TOKENS:-192}"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --dry-run) DRY_RUN=true; shift ;;
        --configs) CONFIGS="$2"; shift 2 ;;
        *) break ;;
    esac
done

if [[ $# -lt 2 ]]; then
    echo "Usage: $0 [--dry-run] [--configs baseline,hot-experts,mtp-k3,mtp-k4,adaptive-topk] <MODEL_PATH> <ENGRAM_PATH|none>"
    exit 1
fi

MODEL_PATH="$1"
ENGRAM_PATH="$2"
MODEL_BASE="$(basename "${MODEL_PATH}")"

P_CORE_IDS="$(jq -r '.cpu.p_core_ids' "${HW_JSON}")"
P_CORE_COUNT="$(jq -r '.cpu.p_core_count' "${HW_JSON}")"
VRAM_BUDGET="$(jq -r '.gpu.recommended_vram_budget_mib' "${HW_JSON}")"

if [[ -d "${PROJECT_ROOT}/.cuda-toolkit" ]]; then
    CUDA_LIB_DIRS="$(find "${PROJECT_ROOT}/.cuda-toolkit" -type d -name lib 2>/dev/null | tr '\n' ':' | sed 's/:$//')"
    export LD_LIBRARY_PATH="${CUDA_LIB_DIRS}:${LD_LIBRARY_PATH:-}"
fi

# Check if binary supports experimental --moe-top-p (llama-server --help may exit non-zero)
HAS_ADAPTIVE_TOPP=false
if [[ -x "${SERVER_BIN}" ]] && ("${SERVER_BIN}" --help 2>&1 || true) | grep -F -- "--moe-top-p" >/dev/null 2>&1; then
    HAS_ADAPTIVE_TOPP=true
fi

export NO_PROXY="127.0.0.1,localhost"
export no_proxy="127.0.0.1,localhost"

run_config() {
    local cfg="$1"
    local moe_cache=0
    local draft_max=0
    local moe_top_p="1.0"
    local extra=()

    case "${cfg}" in
        baseline)
            moe_cache=0
            draft_max=0
            extra=(-ot 'blk\.\d+\.ffn_(gate|up|down|gate_up)_exps\.weight=CPU')
            ;;
        hot-experts)
            moe_cache=1200
            draft_max=0
            extra=(-ot 'blk\.\d+\.ffn_(gate|up|down|gate_up)_exps\.weight=CPU' --moe-cache-mib 1200 --moe-cache-policy classlru --moe-cache-cpu-share 0.25)
            ;;
        mtp-k3)
            moe_cache=850
            draft_max=3
            extra=(-ot 'blk\.\d+\.ffn_(gate|up|down|gate_up)_exps\.weight=CPU' --moe-cache-mib 850 --moe-cache-policy classlru --moe-cache-cpu-share 0.25 --spec-type mtp:n_max=3,n_min=1)
            ;;
        mtp-k4)
            moe_cache=850
            draft_max=4
            extra=(-ot 'blk\.\d+\.ffn_(gate|up|down|gate_up)_exps\.weight=CPU' --moe-cache-mib 850 --moe-cache-policy classlru --moe-cache-cpu-share 0.25 --spec-type mtp:n_max=4,n_min=1)
            ;;
        adaptive-topk)
            if [[ "${HAS_ADAPTIVE_TOPP}" == "false" && "${DRY_RUN}" == "false" ]]; then
                echo "[bench] Skipping adaptive-topk (compile opt/experimental branch to enable --moe-top-p)"
                return 0
            fi
            moe_cache=750
            draft_max=4
            moe_top_p="0.88"
            extra=(-ot 'blk\.\d+\.ffn_(gate|up|down|gate_up)_exps\.weight=CPU' --moe-cache-mib 750 --moe-cache-policy classlru --moe-cache-cpu-share 0.25 --spec-type mtp:n_max=4,n_min=1 --moe-top-p 0.88 --moe-min-k 5)
            ;;
        *)
            echo "[bench] Unknown config: ${cfg}" >&2
            return 1
            ;;
    esac

    local engram_args=()
    if [[ "${ENGRAM_PATH}" != "none" ]]; then
        engram_args=(--ple-file "${ENGRAM_PATH}" --defer-ple)
    fi

    local cmd=(
        taskset -c "${P_CORE_IDS}"
        "${SERVER_BIN}"
        -m "${MODEL_PATH}"
        --alias qwen4-35b-a3b
        --host 127.0.0.1
        --port "${PORT}"
        -ngl 99
        -t "${P_CORE_COUNT}"
        -tb "${P_CORE_COUNT}"
        -c 8192
        -fa on
        -ctk q4_0
        -ctv q4_0
        -ictk q4_0
        "${engram_args[@]}"
        "${extra[@]}"
    )

    if [[ "${DRY_RUN}" == "true" ]]; then
        echo "[bench:dry-run] ${cfg}: ${cmd[*]}"
        return 0
    fi

    local log_file="${SCRIPT_DIR}/tmp_server_${cfg}.log"
    mkdir -p "${SCRIPT_DIR}"
    "${cmd[@]}" >"${log_file}" 2>&1 &
    local pid=$!
    trap 'kill "${pid}" 2>/dev/null || true' RETURN

    # Wait for health endpoint
    local ready=false
    for _ in $(seq 1 120); do
        if curl --noproxy '*' -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
            ready=true
            break
        fi
        if ! kill -0 "${pid}" 2>/dev/null; then
            echo "[bench] ERROR: llama-server exited early for ${cfg}. See ${log_file}" >&2
            return 1
        fi
        sleep 1
    done
    if [[ "${ready}" == "false" ]]; then
        echo "[bench] ERROR: Timed out waiting for llama-server (${cfg})" >&2
        return 1
    fi

    # Run deterministic benchmark prompts with cache_prompt=false, temperature=0, seed=42
    local py_out
    py_out="$(python3 - "${PORT}" "${PROMPTS_JSON}" "${MAX_TOKENS}" "${pid}" "${log_file}" << 'PYEOF'
import json, re, subprocess, sys, urllib.request

port = int(sys.argv[1])
prompts = json.loads(open(sys.argv[2]).read())
max_tokens = int(sys.argv[3])
pid = int(sys.argv[4])
log_file = sys.argv[5]

pred_rates, prompt_rates = [], []
peak_vram = 0
sanity_ok = 1

def read_vram_mib():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
        ).strip().splitlines()[0]
        return int(out)
    except Exception:
        return 0

for item in prompts:
    payload = json.dumps({
        "model": "qwen4-35b-a3b",
        "messages": [{"role": "user", "content": item["prompt"]}],
        "temperature": 0.0,
        "seed": 42,
        "max_tokens": max_tokens,
        "cache_prompt": False,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=300) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    peak_vram = max(peak_vram, read_vram_mib())
    content = data.get("choices", [{}])[0].get("message", {}).get("content", "")
    timings = data.get("timings", {})
    if "predicted_per_second" in timings:
        pred_rates.append(float(timings["predicted_per_second"]))
    if "prompt_per_second" in timings:
        prompt_rates.append(float(timings["prompt_per_second"]))
    if not content.strip() or not re.search(item["expect_regex"], content, re.IGNORECASE):
        sanity_ok = 0

# Peak RAM RSS (VmHWM) from /proc/<pid>/status
peak_ram_mib = 0
try:
    for line in open(f"/proc/{pid}/status"):
        if line.startswith("VmHWM:"):
            peak_ram_mib = int(line.split()[1]) // 1024
            break
except Exception:
    pass

# Parse MTP / draft acceptance rate from server log if present
mtp_accept = 0.0
try:
    txt = open(log_file, errors="replace").read()
    m = re.findall(r"draft acceptance rate\s*=\s*([0-9]+(?:\.[0-9]+)?)", txt, re.IGNORECASE)
    if m:
        vals = [float(x) * 100.0 for x in m]
        mtp_accept = sum(vals) / len(vals)
except Exception:
    pass

avg_pred = sum(pred_rates) / len(pred_rates) if pred_rates else 0.0
avg_prompt = sum(prompt_rates) / len(prompt_rates) if prompt_rates else 0.0
print(f"{avg_pred:.2f},{avg_prompt:.2f},{mtp_accept:.1f},{peak_vram},{peak_ram_mib},{sanity_ok}")
PYEOF
)"

    kill "${pid}" 2>/dev/null || true
    wait "${pid}" 2>/dev/null || true
    trap - RETURN

    local ts
    ts="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "${ts},${cfg},bench,${MODEL_BASE},8192,${moe_cache},${draft_max},${P_CORE_COUNT},${moe_top_p},${py_out}" >> "${RESULTS_CSV}"
    echo "[bench] ${cfg} -> pred_tps,pp_tps,mtp_acc%,vram_mib,ram_mib,sanity = ${py_out}"
}

IFS=',' read -r -a CFG_ARR <<< "${CONFIGS}"
for c in "${CFG_ARR[@]}"; do
    run_config "${c}"
done
