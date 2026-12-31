#!/usr/bin/env bash
# Tuned launcher for Wicked-Hy4.1-Flash-220B-A12B-73.3GB-IQ1_M on 4 GB VRAM (RTX 2050) + 16 GB DDR5
# Uses V3sr/chonk.cpp v2.6.0 (CUDA 12.8 bundled) because alesha-pro/Tundra v0.1.0 requires >=12 GB VRAM
# and its native tundra-hy4 binary does not support IQ1_M expert planes.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL_DIR="${MODEL_DIR:-$ROOT/models/hy41-wicked-75gb}"
CHONK_DIR="${CHONK_DIR:-$HOME/llm-tools/chonk/chonk-v2.6.0-linux-x64-cuda}"
CHONK_BIN="$CHONK_DIR/bin/llama-server"

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8080}"
CTX="${CTX:-16384}"              # 16384 default (3.8-4.1 tok/s); use --32k for 32768 (3.55 tok/s, q4_0 KV)
KV_TYPE="${KV_TYPE:-q8_0}"       # q8_0 at 16K, q4_0 at 32K
MOE_CACHE_MIB="${MOE_CACHE_MIB:-768}"        # GPU VRAM hot-expert cache (leaves ~230 MiB safe headroom at 16K)
MOE_HOST_MIB="${MOE_HOST_MIB:-9216}"         # Host RAM tier for dynamic per-expert NVMe caching
MOE_BIAS="${MOE_BIAS:-0.10}"                 # Router log-prob bias (0.0=exact, 0.10=max safe bias w/ 256-tok guard)
VISION=1
DRAFT=0
DRAFT_MAX=2
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --16k) CTX=16384; KV_TYPE=q8_0; MOE_CACHE_MIB=768; shift ;;
    --32k) CTX=32768; KV_TYPE=q4_0; MOE_CACHE_MIB=640; shift ;;
    --no-vision) VISION=0; shift ;;
    --exact) MOE_BIAS=0.0; shift ;;
    --bias) MOE_BIAS="$2"; shift 2 ;;
    --draft) DRAFT=1; shift ;;
    --port) PORT="$2"; shift 2 ;;
    --stock|--uncensored) shift ;; # Kept for CLI symmetry; Tundra rank-3 cvec is incompatible with llama.cpp 1D cvec
    --cvec-scale) shift 2 ;;
    *) EXTRA_ARGS+=("$1"); shift ;;
  esac
done

export LD_LIBRARY_PATH="$CHONK_DIR/bin:${LD_LIBRARY_PATH:-}"
# Direct O_DIRECT NVMe expert decode + async prefetch + graph cache
export LLAMA_MOE_CACHE_DIRECT_IO=1
export CHONK_NVME_DIRECT_DECODE=1
export CHONK_NVME_SLOT_MIB=4
export CHONK_NVME_QD=16
export LLAMA_MOE_CACHE_STATS=1
export LLAMA_CHONK_GRAPH_CACHE=1
export LLAMA_MOE_CACHE_MAX_IN_GRAPH=8
export LLAMA_MOE_CACHE_FILL_CTAS=4
export LLAMA_CHONK_MOE_PREFETCH=1
export LLAMA_TARGET_GREEDY_ARGMAX=1
export LLAMA_DRAFT_GPU_ARGMAX=1

# Keep all 34 MoE layers on CUDA0; move token_embd (188 MiB) + attn_gate/output/q_b (2.77 GiB) to CPU
# so the 4.83 GiB trunk shrinks to ~1.87 GiB and leaves room for KV cache, scratch, and 640-768 MiB GPU MoE cache.
OT_RULES='token_embd\.weight=CPU,blk\.\d+\.attn_(gate|output|q_b)\.weight=CPU'

CMD=(
  "$CHONK_BIN"
  -m "$MODEL_DIR/Wicked-Hy4.1-Flash-220B-A12B-73.3GB-IQ1_M-00001-of-00002.gguf"
  --alias "hy41-flash-iq1m"
  --host "$HOST"
  --port "$PORT"
  -ngl 99
  -fit off
  -cmoe
  -lm auto
  -ot "$OT_RULES"
  -fa on
  -ctk "$KV_TYPE"
  -ctv "$KV_TYPE"
  -c "$CTX"
  -b 256
  -ub 128
  -np 1
  -t 6
  -tb 6
  --cache-ram 0
  --moe-cache-mib "$MOE_CACHE_MIB"
  --moe-cache-host-mib "$MOE_HOST_MIB"
  --moe-cache-bias "$MOE_BIAS"
  --temp 0.2
  --top-p 0.95
  --top-k 20
)

if [[ "$VISION" -eq 1 && -f "$MODEL_DIR/mmproj-Hy4.1-flash-bf16.gguf" ]]; then
  # Run BF16 vision encoder on CPU (0 MiB VRAM overhead)
  CMD+=(--mmproj "$MODEL_DIR/mmproj-Hy4.1-flash-bf16.gguf" --no-mmproj-offload)
fi

if [[ "$DRAFT" -eq 1 && -f "$MODEL_DIR/Hy4.1-flash-DFly2.1-Q4_K_M.gguf" ]]; then
  # Optional DFly2.1 speculative drafter (slower on 4 GB VRAM due to NVMe expert fanout; off by default)
  CMD+=(-md "$MODEL_DIR/Hy4.1-flash-DFly2.1-Q4_K_M.gguf" --spec-type draft-dfly21 --spec-draft-ngl 99 --spec-draft-n-max "$DRAFT_MAX" --spec-draft-n-ubatch 64)
fi

CMD+=("${EXTRA_ARGS[@]}")
exec "${CMD[@]}"
