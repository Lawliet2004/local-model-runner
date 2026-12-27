# Engine Build Notes — 3-Engine Stack (`Avalon` + `Strata` + `ik_llama.cpp`)

This project ships a 3-engine CUDA `sm_86` stack for **Qwen4-35B-A3B (`GSQ-RCO-IQ2_S` + SSD Engram)** on an **RTX 2050 Mobile (4 GB VRAM)** + **16 GB single-channel DDR5** + **NVMe SSD**:

| Engine | Role | Context | Key Architectural Advantage |
|---|---|---|---|
| **Patched Avalon** (`freriadoc/Avalon` + `patches/03..05`) | **Primary 64K Decode Champion (`35–49.5 tok/s`)** | 65,536 | 18-shape banded VRAM slab + compute borrowing + KV-tail lending (**1,080 preloaded hot GPU experts = 1.02 GiB**) + 40K FR-Spec MTP |
| **Strata `q4_lite`** (`Niko1221/Strata`) | **Primary 131K Full-Codebase & Prefill Champion** | **131,072** | `k8v4` streaming KV (**41 MiB VRAM for 131K!**) + `--mtp-q4 all` + 12-tok suffix verify + 130–213 tok/s prefill |
| **`ik_llama.cpp`** (`ikawrakow/ik_llama.cpp`) | Fallback / `low-ram` / Hadamard KV baseline | 8K–131K | Hadamard `iq4_nl` KV + `--defer-ple` SSD Engram + native `IQ2_S`/`IQ1_S` SIMD kernels |

## Shared Self-Contained Toolchain
- **CUDA Toolkit:** `13.1.115` (`.cuda-toolkit/cuda_root/`)
- **Host Compiler:** `GCC 14.3.0` (`.cuda-toolkit/gcc14/` — required for CUDA 13.1 compatibility on Ubuntu GCC 15)
- **Target GPU:** `sm_86` (NVIDIA GeForce RTX 2050 Mobile, 4,096 MiB GDDR6, 112 GB/s, PCIe 4.0 x8 = 13.4 GB/s)
- **Target CPU:** `-march=native` (AMD Ryzen 5 7535HS — 6 P-cores / 12 threads, AVX2/FMA/F16C)

## Applying Our Engine Changes
Clone each engine at its base commit (`strata` 3c18849, `avalon` 9c7ae98, `ik_llama.cpp` 6a5d03c), then run:
```bash
scripts/engine_patches.sh apply
```
`patches/full/` holds the complete change for each engine. The numbered patches are kept as history of single features. Some of them overlap and do not apply on top of each other.

## Page-Locking Experts in RAM
Strata page-locks RAM experts so the GPU can read them directly. Low free RAM is the usual reason this is only partial, but when the engine log says `mlock failed (raise ulimit -l)`, raise the limit and then log out and in:
```bash
printf '%s - memlock unlimited\n' "$USER" | sudo tee /etc/security/limits.d/90-strata-memlock.conf
```

---

## 1. Patched Avalon (`engine/avalon/`)
- **Repository:** `https://github.com/freriadoc/Avalon.git`
- **Base Commit:** `9c7ae98`
- **Custom Patches Applied:**
  - `patches/03-avalon-strict-arena-budget.patch` — strictly enforces `GGML_CUDA_MOE_ARENA_MB` across 18 mixed-quant expert shapes on 16 GB RAM.
  - `patches/04-avalon-128k-4gb.patch` — adds opt-in `GGML_CUDA_IDX_K_TYPE` (`q4_0`/`q4_1`/`q5_0`/`q5_1`), `GGML_CUDA_DRAFT_KV_HOST=1`, and fused CUDA `get_rows_mean` for `q4_1`/`q5_0`/`q5_1`.
  - `patches/05-avalon-arena-and-preload-kv.patch` — adds opt-in `GGML_CUDA_MOE_CACHE_PRELOAD_KV=1` so startup Zipf preloading fills KV-lent slots too (`79 -> 1,080` preloaded hot experts on 4 GB VRAM, safely evacuated on KV growth).

### Build Command
```bash
CUDA_ROOT="$PWD/.cuda-toolkit/cuda_root"
G14="$PWD/.cuda-toolkit/gcc14"
export PATH="$CUDA_ROOT/bin:$G14/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_ROOT/lib64:$G14/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"

scripts/engine_patches.sh apply

cmake -S engine/avalon -B engine/avalon/build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER="$G14/bin/gcc-14" \
  -DCMAKE_CXX_COMPILER="$G14/bin/g++-14" \
  -DCUDAToolkit_ROOT="$CUDA_ROOT" \
  -DCMAKE_CUDA_COMPILER="$CUDA_ROOT/bin/nvcc" \
  -DCMAKE_CUDA_HOST_COMPILER="$G14/bin/g++-14" \
  -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DGGML_CUDA=ON \
  -DGGML_CUDA_F16=ON \
  -DGGML_NATIVE=ON \
  -DCMAKE_EXE_LINKER_FLAGS="-fopenmp -Wl,--no-as-needed -lgomp" \
  -DCMAKE_SHARED_LINKER_FLAGS="-fopenmp -Wl,--no-as-needed -lgomp" \
  -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_SERVER=ON

cmake --build engine/avalon/build --target llama-server -j 6
```
- **FR-Spec MTP Shared GGUF:** `python3 tools/extract_mtp_gguf.py --src models/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf --out models/qwen4-iq2s-mtp-blk40-shared.gguf`
- **Zipf Expert Profile:** `models/moe-cache-ranking.bin` (captured via `GGML_CUDA_MOE_CACHE_PROFILE_SAVE` + `bench/profile_workload.py`).
- **4 GB VRAM Full-64K Borrow Stability (`-ub 256`, `MOE_RESERVE_MB=260`):** With `GGML_SCHED_BORROW_COMPUTE=1`, setting `MOE_RESERVE_MB=260` (`granted=435 MiB`) drops prefetch zones `2 -> 0` so the contiguous borrow gap expands from `106 MiB` to **`294 MiB`** while retaining **1,067 preloaded GPU experts (1.00 GiB)**; combined with `-ub 256` (`54 MiB` compute buffer), multi-turn sessions run OOM-free all the way to 65,536 tokens.

---

## 2. Strata `q4_lite` (`engine/strata/`)
- **Repository:** `https://github.com/Niko1221/Strata.git`
- **Commit:** `3c18849`
- **Build Flags:** `STRATA_Q4_OPT=1`, `STRATA_KV_FP8=1`, `CMAKE_CUDA_ARCHITECTURES=86`, zero ggml runtime (`STRATA_OWN_CPU_QUANT`, AVX2 expert pool).
- **Binary:** `engine/strata/engine/build-q4lite/strata`
- **Python Server Venv:** `.venv-strata/` (`numpy`, `jinja2`, `regex`, `pyyaml`, `psutil`, `tqdm`, `requests`, `zstandard`).
- **Prepped Pack & Real Zipf Profile:** `models/strata-iq2s/` (`qwen4-iq2s-trunk40.gguf`, `pack/`, `mtp-rt-blk40/`, `expert-profile.bin` converted via `tools/strp_v2_to_v1.py --max-layers 40`).

---

## 3. `ik_llama.cpp` (`engine/ik_llama.cpp/`)
- **Repository:** `https://github.com/ikawrakow/ik_llama.cpp.git`
- **Commit:** `54d063d` (updated from `c1ff7dc1` for Hadamard KV + `qwen4exp` fixes)
- **Experimental Patches (branch `opt/experimental`):**
  - `patches/01-adaptive-nucleus-topk.patch` (`--moe-top-p`, `--moe-min-k`)
  - `patches/02-layer-ahead-prefetch.patch` (layer `L+1` `_mm_prefetch`)
- **Verified Binaries:** `engine/build/bin/llama-server`, `llama-cli`, `llama-perplexity`, `llama-gguf-split`.
