# Engine Build Notes (`ik_llama.cpp`)

## Engine Selection
Selected **`ikawrakow/ik_llama.cpp`** over upstream `llama.cpp` because it provides day-zero production support for every Qwen4-35B-A3B architectural exploit required on 4 GB VRAM + 16 GB DDR5 + NVMe SSD:
- **`qwen4exp` architecture (`#3083`)**: Gated DeltaNet + Qwen Sparse Attention (QSA) + low-rank hyper-connections + PLE Engram (`--ple-file` + `--defer-ple`).
- **DFlash2 & Native MTP Speculative Decoding (`#3103`)**: shallow speculative decoding (`-mtp --draft-max 3|4`).
- **MoE Hot-Expert VRAM Cache with GPU/CPU Overlap (`#3060`)**: `--moe-cache-mib` + `--moe-cache-policy classlru` + `--moe-cache-cpu-share` overlaps GPU hot experts with CPU cold experts on the same layer.
- **IQK Native SIMD Kernels**: high-speed AVX2/FMA `IQ2_S` / `IQ1_S` / `IQ4_NL` CPU kernels + FlashAttention (`f16`, `q8_0`, `q4_0`).
- **Repacking safety (`#3107`)**: preserves `qwen4exp` `ple_conv1d` and avoids global `-rtr` forcing CUDA-offloaded tensors back to CPU.

## Exact Source & Toolchain
- **Repository:** `https://github.com/ikawrakow/ik_llama.cpp.git`
- **Commit:** `c1ff7dc1` (`qwen4: DFlash2 speculative decoding (#3103)`)
- **CUDA Toolkit:** `13.1.115` (self-contained in `.cuda-toolkit/cuda_root/`)
- **Host Compiler:** `GCC 14.3.0` (self-contained in `.cuda-toolkit/gcc14/` for CUDA 13.1 host compatibility on Ubuntu GCC 15)
- **Target GPU Architecture:** `sm_86` (NVIDIA GeForce RTX 2050 Mobile, 4 GB GDDR6)
- **Target CPU ISA:** `-march=native` (AMD Ryzen 5 7535HS — AVX2, FMA, F16C)

## Exact CMake Configure & Build Command
```bash
CUDA_ROOT="$PWD/.cuda-toolkit/cuda_root"
G14="$PWD/.cuda-toolkit/gcc14"
export PATH="$CUDA_ROOT/bin:$PATH"
export CUDAToolkit_ROOT="$CUDA_ROOT"
export CUDA_PATH="$CUDA_ROOT"

cmake -S engine/ik_llama.cpp -B engine/build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER="$G14/bin/gcc-14" \
  -DCMAKE_CXX_COMPILER="$G14/bin/g++-14" \
  -DCUDAToolkit_ROOT="$CUDA_ROOT" \
  -DCMAKE_CUDA_COMPILER="$CUDA_ROOT/bin/nvcc" \
  -DCMAKE_CUDA_HOST_COMPILER="$G14/bin/g++-14" \
  -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DGGML_CUDA=ON \
  -DGGML_CUDA_F16=ON \
  -DGGML_CUDA_FA_ALL_QUANTS=OFF \
  -DGGML_NATIVE=ON \
  -DCMAKE_EXE_LINKER_FLAGS="-Wl,--no-as-needed -lgomp" \
  -DCMAKE_SHARED_LINKER_FLAGS="-Wl,--no-as-needed -lgomp" \
  -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_EXAMPLES=ON \
  -DLLAMA_BUILD_SERVER=ON

cmake --build engine/build -j 8 --target llama-server llama-cli llama-perplexity llama-gguf-split
```

## Verified Binaries
- `engine/build/bin/llama-server`
- `engine/build/bin/llama-cli`
- `engine/build/bin/llama-perplexity`
- `engine/build/bin/llama-gguf-split`
