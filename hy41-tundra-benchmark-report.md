# Hy4.1-Flash (220B MoE, IQ1_M) Local Setup & Benchmark Report

## 1. Hardware Audit & Compatibility Results

| Component | Measured Spec | Status |
|---|---|---|
| OS / Kernel | Ubuntu 26.04.1 LTS, Linux 7.0.0-48-generic x86_64 | Pass (glibc 2.43 >= 2.34) |
| Python | 3.14.4 (`~/llm-tools/tundra/.venv`) | Pass (>= 3.10) |
| CPU | AMD Ryzen 5 7535HS (6C/12T, 4.60 GHz, AVX2/FMA/F16C/BMI2) | Pass |
| GPU | NVIDIA GeForce RTX 2050 Mobile, `sm_86`, 4,096 MiB VRAM (3,770 MiB free), Driver 595.112.07 | Ampere `sm_86` pass; **4 GB VRAM fails Tundra 12 GB minimum** |
| System RAM | 14.8 GiB usable (15,179 MiB), single-channel DDR5 (~40.8 GB/s read), 32.5 GiB swap | **30.2 GiB routed experts exceed RAM -> forced NVMe streaming** |
| NVMe SSD | WD PC SN810 512 GB (`O_DIRECT` + `io_uring`, 48.6 us p50 4K read), 193 GiB free before download | Pass |

### Engine Compatibility Findings
1. **`alesha-pro/Tundra v0.1.0`** (installed and SHA-256 verified in `~/llm-tools/tundra`):
   - Links cleanly against local `.cuda-toolkit` CUDA 12 libs, but `tundra-hy4` explicitly rejects `IQ1_M`:
     `native experts: only Q3_K, Q4_K, Q6_K, Q8_0, IQ2_XXS and IQ3_XXS planes are supported`
   - Requires >= 12 GB VRAM (`Min VRAM: 12 GB`), so it cannot run Hy4.1-Flash on 3,770 MiB free VRAM.
2. **`V3sr/chonk.cpp v2.6.0` CUDA** (installed and SHA-256 verified in `~/llm-tools/chonk/chonk-v2.6.0-linux-x64-cuda`):
   - Natively supports `IQ1_M`, `-cmoe`, `--moe-cache-mib`, `--moe-cache-host-mib` (dynamic RAM/NVMe tier), `O_DIRECT` NVMe decode, `--mmproj --no-mmproj-offload` (0 MiB VRAM CPU vision), and `--spec-type draft-dfly21`.
   - `alesha-pro`'s `Hy4.1-flash-DFly2.1-Q8_0.gguf` uses Tundra's `hy_v4_next_dfly` architecture string (unsupported by `chonk.cpp`); we downloaded and SHA-256 verified V3sr's `Hy4.1-flash-DFly2.1-Q4_K_M.gguf` (501 MiB, `hy_v4_flash_dfly`).
   - `alesha-pro`'s `refusal-directions/Hy4.1-Flash-refusal-direction.gguf` uses rank-3 tensors (`direction.0` shape `(3072, 3)`) for Tundra's projection kernel, which `llama.cpp`/`chonk.cpp`'s 1D additive `--control-vector` loader rejects (`no valid control vector files passed`).

### Disk Footprint (`models/hy41-wicked-75gb`, 71.5 GiB total, all SHA-256 verified `OK`)
- `Wicked-Hy4.1-Flash-220B-A12B-73.3GB-IQ1_M-00001-of-00002.gguf`: 35.1 GiB (37.71 GB)
- `Wicked-Hy4.1-Flash-220B-A12B-73.3GB-IQ1_M-00002-of-00002.gguf`: 33.2 GiB (35.64 GB, Engram table)
- `mmproj-Hy4.1-flash-bf16.gguf`: 927 MiB
- `Hy4.1-flash-DFly2.1-Q8_0.gguf`: 866 MiB
- `Hy4.1-flash-DFly2.1-Q4_K_M.gguf`: 501 MiB
- `expertnet.bin` (27 MiB), `expertnet_variant_a.bin` (20 MiB), `refusal-directions/Hy4.1-Flash-refusal-direction.gguf` (1.5 MiB), `tokenizer/*`, `answer_counts.txt`

## 2. Optimization Sweep & Head-to-Head Comparison

Because the full non-expert trunk is `4,825.78 MiB` (> 3,770 MiB free VRAM), moving `token_embd.weight` (`188 MiB`) and `blk.\d+.attn_(gate|output|q_b).weight` (`2.77 GiB`) to CPU via comma-separated `-ot` keeps all 34 MoE layers on CUDA0 with `640–832 MiB` GPU MoE cache + `9,216 MiB` RAM host tier + `O_DIRECT` NVMe decode.

| Config / Model | Context / KV | Draft / Bias | Prefill (tok/s) | Cold Decode | Warm Decode | Hit Rate | NVMe Read/tok | Peak VRAM | Notes |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| Baseline (`-ngl 18`, 14 GPU MoE layers) | 16K `q8_0` | None / exact | 1.56 | 1.48 | 1.55 | 30.9% | 46.9 MiB | 3,173 MiB | 28 layers on CPU |
| Exp 2c (`-ngl 99`, selective `-ot`, 512M GPU / 6G RAM) | 16K `q8_0` | None / exact | 1.69 | 2.58 | 2.60 | 35.6% | 174.0 MiB | 3,407 MiB | +67% over baseline |
| Exp 4 (`--moe-cache-cpu-share 0.25`) | 16K `q8_0` | None / 0.35 | 1.68 | 1.85 | 1.92 | 38.7% | 95.1 MiB | 3,535 MiB | CPU share hurts on 1-ch DDR5 |
| Exp 5a (`768M` GPU / `8G` RAM, exact) | 16K `q8_0` | None / exact | 1.62 | 3.63 | 3.82 | 37.7% | 252.0 MiB | 3,719 MiB | Exact baseline |
| Exp 5b (`768M` GPU / `8G` RAM, bias `0.10`) | 16K `q8_0` | None / 0.10 | 1.71 | 3.70 | **3.92** | 37.7% | 252.0 MiB | 3,719 MiB | Stable + exact guard |
| **Exp 6a (`960M` GPU / `9G` RAM, prefetch + borrow)** | 16K `q8_0` | None / 0.10 | **2.22** | **4.10** | — | — | — | 3,719 MiB | Tight VRAM (52 MiB free) |
| Exp 10a (`DFly2.1 Q4_K_M` CPU draft, `k=4`) | 16K `q8_0` | DFly CPU 38% acc | 1.58 | 0.61 | — | — | — | 3,520 MiB | 5-tok verify NVMe fanout |
| Exp 11a (`DFly2.1 Q4_K_M` GPU draft, `k=2`) | 16K `q8_0` | DFly GPU **72.7% acc** | 1.61 | 1.35 | 1.47 | 31.7% | 113.2 MiB | 3,521 MiB | Shrinks GPU cache + fanout |
| **Winner 16K (`start-hy41-chonk.sh --16k`)** | 16K `q8_0` | None / 0.10 + CPU Vision | 1.65 | 3.57 | **3.91** | 38.8% | 254.9 MiB | 3,755 MiB | Best stable 16K + Vision |
| **Winner 32K (`start-hy41-chonk.sh --32k`)** | 32K `q4_0` | None / 0.10 + CPU Vision | 1.47 | 3.55 | — | — | — | 3,723 MiB | Fits 32K via `q4_0` KV |
| **Qwen4-35B-A3B (Strata 131K, existing)** | 131K `k8v4` | MTP-Q4 | **122–129** | — | **19.6–21.3** | — | — | <=3,750 MiB | 100% 34K needle recall |
| **Qwen4-35B-A3B (Avalon 64K, existing)** | 64K | FR-Spec MTP | — | — | **35.4–40.0** | — | — | <=3,750 MiB | 1,067–1,080 hot GPU experts |

## 3. Coding, Vision & Pi Agent Integration Results

- **Pi Agent config:** Backed up to `~/.pi/agent/backups/models.json.bak.20261231-112911` and added `local-hy41` (`http://127.0.0.1:8080/v1`, `hy41-flash-iq1m`, `supportsDeveloperRole: false`, `input: ["text", "image"]`, `contextWindow: 16384`) without altering `local-qwen4` (`127.0.0.1:8081`).
- **Pi Agent End-to-End Tool Calling (`local-hy41`):**
  - `bugfix_unittest`: **PASS** (`352.24s`, `rc=0`, valid OpenAI JSON tool calls across `bash`/`read`/`edit`, fixed `math_ops.py` and verified `unittest` passed).
  - `multifile_refactor`: **TIMEOUT at 360s** (valid tool calls, but ~1.7 tok/s prompt prefill + 3.9 tok/s decode with thinking traces exceeded 6 minutes on multi-turn tool loops).
- **Direct API Coding & Vision (`max_tokens=256..512`):** Decode held **3.69–3.91 tok/s** with zero refusals and zero VRAM spill for CPU `mmproj-bf16`, but Hy4.1-Flash's default thinking trace consumed the 256–512 token budget before emitting final `content` (increase `max_tokens >= 2048` or disable thinking in chat template for short responses).
- **Launcher script:** `scripts/start-hy41-chonk.sh` (supports `--16k`, `--32k`, `--no-vision`, `--exact`, `--bias <val>`, `--draft`).

## 4. Engineering Verdict & Next Steps

1. **Why 15 tok/s is not reachable on this hardware:** Even after a **2.64x** optimization gain (`1.55 -> 4.10 tok/s`), `Wicked-Hy4.1-Flash-220B-IQ1_M` has **30.2 GiB of routed experts** vs **14.8 GiB total RAM** and **3.77 GiB free VRAM**. Every generated token still requires ~`77–255 MiB` of NVMe reads and ~`355–489 MiB` of PCIe H2D transfers (`38–42%` GPU cache hit rate). Adding DFly2.1 speculative decoding hits 72.7% acceptance, but verifying 3–5 tokens simultaneously fans out ~2.5x more unique NVMe experts and shrinks the GPU MoE cache, making it slower (`1.47 tok/s`).
2. **Daily Pi Agent coding verdict:** Your existing **Qwen4-35B-A3B** setup (`19.6–40.0 tok/s`, `122–129 tok/s` prefill, 64K–131K context) is **5x–10x faster on decode and ~75x faster on prefill** than Hy4.1-Flash 220B on this laptop, and completes multi-file Pi Agent tool loops in seconds instead of >6 minutes.
3. **If you want to keep pushing Hy4.1-Flash on 4 GB VRAM:**
   - Disable or cap thinking (`reasoning_budget` / non-thinking chat template) so Pi Agent turns don't burn 400+ tokens at 3.9 tok/s before each tool call.
   - Upgrading system RAM from 16 GB to 48–64 GB DDR5 would keep all 30.2 GiB of routed experts in pinned RAM (`-lm none`), eliminating NVMe decode reads and unlocking `in_graph` CUDA Graph prefetch.
   - Do **not** download `IQ2_M-Q6p` (86.4 GiB) on 16 GB RAM / 4 GB VRAM — its 6.04 GiB trunk and 47 GiB experts would be even slower than `IQ1_M`.
