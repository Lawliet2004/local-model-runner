#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
MODELS_DIR="${PROJECT_ROOT}/models"
PY_BIN="${PROJECT_ROOT}/.venv-hf/bin/python"
mkdir -p "${MODELS_DIR}"

if [[ ! -x "${PY_BIN}" ]]; then
    echo "[download] Creating .venv-hf with huggingface_hub + hf-xet..."
    uv venv "${PROJECT_ROOT}/.venv-hf" --python 3.12 2>/dev/null || uv venv "${PROJECT_ROOT}/.venv-hf"
    uv pip install --python "${PY_BIN}" huggingface_hub hf-xet
fi

export HF_XET_HIGH_PERFORMANCE=1

"${PY_BIN}" - "${MODELS_DIR}" << 'PYEOF'
import hashlib
import os
import sys
import time
from pathlib import Path
from huggingface_hub import hf_hub_download

models_dir = Path(sys.argv[1])

TARGETS = [
    {
        "repo_id": "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF",
        "filename": "Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf",
        "local_name": "Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf",
        "size": 13386391840,
        "sha256": "d7d93422aa6c6dc9b98aec2e641f4d623c01345e51a7252056694c794e09af11",
    },
    {
        "repo_id": "unsloth/Qwen4-35B-A3B-GGUF",
        "filename": "engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file",
        "local_name": "Qwen4-35B-A3B-engram-IQ4_NL.gguf_file",
        "size": 11520258240,
        "sha256": "da740466adc6ca45106b7bb1612a6f47be3c0079364be382c299aa001287ba2b",
    },
]

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(8 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()

for t in TARGETS:
    dest = models_dir / t["local_name"]
    attempt = 0
    while True:
        attempt += 1
        if dest.exists() and dest.stat().st_size == t["size"]:
            print(f"[download] {dest.name}: exact size ({t['size']} B). Verifying SHA-256...", flush=True)
            got = sha256_file(dest)
            if got == t["sha256"]:
                print(f"[download] {dest.name}: VERIFIED OK ({got})", flush=True)
                break
            print(f"[download] {dest.name}: SHA-256 mismatch ({got}); removing and retrying.", flush=True)
            dest.unlink(missing_ok=True)

        print(f"[download] [{attempt}] Fetching {t['repo_id']} :: {t['filename']} ({t['size']/1e9:.2f} GB) via hf-xet...", flush=True)
        try:
            downloaded = hf_hub_download(
                repo_id=t["repo_id"],
                filename=t["filename"],
                local_dir=str(models_dir),
            )
            dl_path = Path(downloaded)
            if dl_path.resolve() != dest.resolve():
                dl_path.replace(dest)
        except Exception as e:
            print(f"[download] Transient error on {dest.name}: {e}. Retrying in 5s...", flush=True)
            time.sleep(5)

print("[download] ALL MODEL & ENGRAM FILES DOWNLOADED AND SHA-256 VERIFIED!", flush=True)
PYEOF

ls -lh "${MODELS_DIR}/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf" "${MODELS_DIR}/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file"
