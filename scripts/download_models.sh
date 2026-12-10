#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
MODELS_DIR="${PROJECT_ROOT}/models"
mkdir -p "${MODELS_DIR}"

# Optional HuggingFace token (lifts anonymous rate limits if present)
AUTH_ARGS=()
if [[ -n "${HF_TOKEN:-}" ]]; then
    AUTH_ARGS=(-H "Authorization: Bearer ${HF_TOKEN}")
elif [[ -f "${HOME}/.cache/huggingface/token" ]]; then
    TOK="$(tr -d '[:space:]' < "${HOME}/.cache/huggingface/token")"
    [[ -n "${TOK}" ]] && AUTH_ARGS=(-H "Authorization: Bearer ${TOK}")
fi

download_verified() {
    local url="$1"
    local dest="$2"
    local expected_bytes="$3"
    local expected_sha="$4"
    local name
    name="$(basename "${dest}")"

    while true; do
        local cur_bytes=0
        if [[ -f "${dest}" ]]; then
            cur_bytes="$(stat -c%s "${dest}")"
        fi
        if [[ "${cur_bytes}" -gt "${expected_bytes}" ]]; then
            echo "[download] ${name}: local size (${cur_bytes}) > expected (${expected_bytes}); restarting clean."
            rm -f "${dest}"
            cur_bytes=0
        fi
        if [[ "${cur_bytes}" -eq "${expected_bytes}" ]]; then
            echo "[download] ${name}: exact size reached (${expected_bytes} B). Verifying SHA-256..."
            local got_sha
            got_sha="$(sha256sum "${dest}" | awk '{print $1}')"
            if [[ "${got_sha}" == "${expected_sha}" ]]; then
                echo "[download] ${name}: SHA-256 VERIFIED OK (${got_sha})"
                return 0
            else
                echo "[download] ${name}: SHA-256 mismatch (got ${got_sha}); restarting clean."
                rm -f "${dest}"
                cur_bytes=0
            fi
        fi

        local pct
        pct="$(awk "BEGIN {printf \"%.2f\", (${cur_bytes}/${expected_bytes})*100}")"
        echo "[download] ${name}: ${cur_bytes}/${expected_bytes} bytes (${pct}%) — resuming via HTTP Range..."

        curl -fL -C - \
            "${AUTH_ARGS[@]}" \
            --connect-timeout 20 \
            --speed-limit 5120 \
            --speed-time 45 \
            --retry 5 \
            --retry-delay 5 \
            --progress-bar \
            "${url}" -o "${dest}" || true

        sleep 3
    done
}

download_verified \
    "https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf" \
    "${MODELS_DIR}/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf" \
    13386391840 \
    "d7d93422aa6c6dc9b98aec2e641f4d623c01345e51a7252056694c794e09af11"

download_verified \
    "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file" \
    "${MODELS_DIR}/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file" \
    11520258240 \
    "da740466adc6ca45106b7bb1612a6f47be3c0079364be382c299aa001287ba2b"

echo "[download] ALL FILES DOWNLOADED AND SHA-256 VERIFIED!"
ls -lh "${MODELS_DIR}/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf" "${MODELS_DIR}/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file"
