# Complete Engineering Learnings & Optimization Compendium (Dec 2026)

This document records everything learned, built, benchmarked, kept, and reverted while optimizing **35B–220B MoE LLMs** on a **4 GB VRAM / 16 GB single-channel DDR5 laptop** from initial bare-metal hardware probing (Dec 7, 2026) through full 4-engine, 5-quantization, and 220B MoE evaluation (Dec 31, 2026).

---

## 1. Target Hardware & Physical Roof-Line

| Component | Measured Spec | Hard Constraint |
|---|---|---|
| **GPU** | NVIDIA GeForce RTX 2050 Mobile (`sm_86`, Ampere) | 4,096 MiB GDDR6 (~3,770 MiB usable under Linux desktop); **hard safety cap: `peak_vram_mib <= 3750`**; 112 GB/s VRAM bandwidth |
| **PCIe Link** | PCIe 4.0 x8 | 13.4–13.5 GB/s H2D/D2H practical ceiling |
| **CPU** | AMD Ryzen 5 7535HS (6C/12T, 4.60 GHz) | AVX2, FMA, F16C, BMI2; P-core pinning `2,4,6,8,10` (5 worker threads leaving core 0 for GPU dispatch/I/O) beats 6-core or 0-11 pinning |
| **System RAM** | 16 GB single-channel DDR5 (14.8 GiB usable) | **~40.8 GB/s read bandwidth** — single-channel DDR5 is the #1 CPU expert bottleneck; OS page-cache starvation causes a ~2× decode swing |
| **NVMe SSD** | WD PC SN810 512 GB | `O_DIRECT` + `io_uring`, 48.6 µs p50 4K read |

### Core Roof-Line Truths
1. **Why 100 tok/s is physically impossible for Qwen4-35B-A3B on 4 GB VRAM:** Even with zero CPU expert latency, the PCIe-streamed output head + 40-layer GPU dense/attention trunk costs **~23.5–32 ms per verify window** (or ~55–62 ms on larger heads). With 3.5–3.8 accepted tokens per MTP window, the hard physical ceiling is **~55–65 tok/s**.
2. **Why 262,144 tokens is the hard context ceiling on 4 GB VRAM:** At 384K, QSA indexer + KV metadata leaves too little VRAM for even a 108 MiB `--prefill 64` chunk buffer with MTP disabled. At 512K (2.81 GiB KV RAM) and 1M (5.63 GiB KV RAM, 13 MiB free VRAM), initialization cannot fit.
3. **Why 220B MoE (`Hy4.1-Flash IQ1_M`) cannot reach 15 tok/s on 16 GB RAM:** Its 30.2 GiB of routed experts exceed 14.8 GiB total RAM, forcing ~77–255 MiB of NVMe reads and ~355–489 MiB of PCIe H2D transfers per token (`38–42%` GPU hit rate), capping decode at **3.9–4.1 tok/s**.

---

## 2. Production 4-Engine Evolution & Key Breakthroughs

### Engine 1: `ik_llama.cpp` (`c1ff7dc1` -> `6a5d03c` / `54d063d`) — Baseline & Fallback
- **What worked:**
  - Updating to `6a5d03c` (#3109 fused hyper-connections, #3115 CUB MaxPairs, #3125 indexer opt) gave **+10.8% tok/s**.
  - `UD-IQ1_S` reached **33.88 tok/s** (88.2% MTP acceptance, 3,619 MiB VRAM, 100% sanity; 34.56 tok/s avg across 12-prompt creative suite).
  - Anti-loop sampling fixed 4/12 incomplete generations (8/12 -> **12/12 complete** at 32.44 tok/s).
  - Hadamard `iq4_nl` KV enabled 131K context fallback (`GSQ-RCO-IQ2_S` ~20 tok/s warm).
- **Experimental patches (`patches/01..02`):** Adaptive nucleus top-k (`--moe-top-p`, `--moe-min-k`) and layer-ahead `_mm_prefetch`.

### Engine 2: Patched `freriadoc/Avalon` (`9c7ae98` + `patches/03..05`, `16`) — 64K Decode Champion
- **Breakthroughs:**
  - `03-avalon-strict-arena-budget.patch`: Strictly enforced `GGML_CUDA_MOE_ARENA_MB` across 18 mixed-quant expert shapes on 16 GB RAM.
  - `04-avalon-128k-4gb.patch`: Added `GGML_CUDA_IDX_K_TYPE` (`q4_0`/`q4_1`/`q5_0`/`q5_1`), `GGML_CUDA_DRAFT_KV_HOST=1`, and fused CUDA `get_rows_mean`.
  - `05-avalon-arena-and-preload-kv.patch`: Added `GGML_CUDA_MOE_CACHE_PRELOAD_KV=1` so startup Zipf preloading fills KV-lent slots too, jumping preloaded GPU experts from **79 -> 1,080 (1.02 GiB)** in 4 GB VRAM and safely evacuating as KV grows.
  - **OOM-proof full-64K borrow stability:** Setting `GGML_SCHED_BORROW_COMPUTE=1`, `MOE_RESERVE_MB=260`, and `-ub 256` dropped prefetch zones `2 -> 0`, expanding the contiguous borrow gap from `106 MiB` to **`294 MiB`** while retaining **1,067 preloaded GPU experts (1.00 GiB)**.
  - **40K FR-Spec MTP** (`tools/extract_mtp_gguf.py` + `en.bin`) pushed decode to **35.4–36.1 tok/s exact (`TAIL_SKIP=0`)**, **38.6 tok/s (`TAIL_SKIP=7`, KL 0.0126)**, and **40.0 tok/s warm / 49.5 tok/s peak (`TAIL_SKIP=6`)**.
  - `16-avalon-dynamic-moe-gear.patch`: Dynamic MoE routing gear switching.
- **Limitation vs Strata:** Prefill capped at 100–129 tok/s (3.7×–4.3× slower than Strata layer-major prefill), and context capped at 64K.

### Engine 3: Patched `Niko1221/Strata q4_lite` (`3c18849` + `patches/15, 17, 18`) — 131K–262K Production Champion
Every single major win was verified with controlled interleaved A/B pairs and pinned `--resident-budget-gib`:

1. **`--suffix-draft 0` + `--vram-reserve-mib 584` (The +37% / 61.55 tok/s Breakthrough):**
   - `--suffix-draft 3` captured a 12-token CUDA graph window costing **82 MiB VRAM**, pushing `r640` over the 3,750 MiB limit (3,755 MiB) and starving VRAM expert slots to 0–29.
   - Disabling suffix draft freed 82 MiB, letting `--vram-reserve-mib` drop to `584` (`3,731 MiB` peak), raising GPU expert hit rate from `13.0%` to **`30.8%`**, and boosting 131K decode to **52.74 mean / 61.55 peak tok/s** (`turbo`) and **27.09 mean / 31.00 peak tok/s** (`exact`).
2. **Layer-Major Prefill with MTP (`STRATA_PREFILL_LAYER_MAJOR=1`, `STRATA_PREFILL_LM_MARGIN_MIB=32`):**
   - 12,273-token cold prefill jumped from `74.28 tok/s` (165.2s) to **`473.45 tok/s` (25.9s, peak 497.3; 632.1 tok/s at 15K)** — a **6.37× median speedup** with 3/3 (100%) needle recall and zero VRAM regression.
   - 693-token tool-turn prefill jumped from `68.19` to **`262.80 tok/s` (3.85×)**.
3. **Adaptive RAM Tier (`STRATA_RAM_ADAPT=4`):**
   - Lossless exact decode jumped **+49.3%** at 3.0 GiB pinned RAM (`13.97 -> 21.14 tok/s`) and **+45.4%** at 5.0 GiB (`16.10 -> 22.77 tok/s`) with **+0 MiB VRAM**.
4. **Opt-In SSD-Only Tail-Skip (`patches/17-strata-ssd-only-tail-skip.patch`, `STRATA_ROUTE_TAIL_SKIP_SSD=1`):**
   - Keeps **all VRAM and RAM experts 100% exact**, skipping only cold NVMe SSD tail misses (`TAIL_SKIP=3`).
   - Doubled exact decode from `20.89` to **`40.47 tok/s` (+93.7%)** while preserving `8/8` coding/reasoning parity.
5. **Routing Sparsity Pareto Frontier (`TAIL_SKIP` × `PRIOR`):**
   - `TAIL_SKIP=0, PRIOR=0.0` (**Exact Champion**): `27.09 mean / 31.00 peak tok/s`, `8/8`, 100% lossless.
   - `TAIL_SKIP=3, PRIOR=2.5` (**Turbo Pareto Optimum**): **`52.74 mean / 61.55 peak tok/s`**, `8/8`, `3/3` Pi Agent, `5/6` strict (`6/6` functional) Terminal-Bench, `8/10` Creative (100% task-for-task parity with `exact` at **2.14× speed**).
   - `TAIL_SKIP=2, PRIOR=0.0` caused a math regression (`7/8`, failed `mod_math`) — never drop below `TAIL_SKIP=3` without a strong prior.
6. **AIO Reuse & Dynamic Gear (`patches/15`, `patches/18`):**
   - `STRATA_REUSE_AIO=1` beat `0` (`52.59` vs `44.55 tok/s`).
   - `STRATA_ADAPT_NOWAIT=1` beat `0` (`52.59` vs `37.46 tok/s`).
   - `STRATA_MAPPED_DRAFT=1` + `--mtp-q4 all` + `--spec 5` + `VMAX_T=6` was the sweet spot; `STRATA_MAPPED_DRAFT=0` collapsed MTP acceptance from `84%` to `47.5%`.
7. **262K Context Scaling & Prompt-Cache Warm TTFT:**
   - `--max-context 262144 --vram-reserve-mib 656 --suffix-draft 0` ran safely at **`3,719 MiB` VRAM** up to **185,268 filled tokens** (`20.47–22.56 tok/s`, 3/3 needles at 64K and 185K).
   - 2-turn prompt-cache reuse cut warm TTFT from `1,458–2,253s` down to **`1.33–3.58s` (463×–1,096× faster)**.
   - Note: `q4_0` KV shows recall dips past ~96K–120K filled tokens compared to `k8v4` (`100%` recall across 1K–32K and 15/15 at 105K).

### Engine 4: `Tundra v0.1.0` vs `chonk.cpp v2.6.0` on `Wicked-Hy4.1-Flash-220B-A12B (IQ1_M)`
- **`Tundra v0.1.0`** failed on 4 GB VRAM for two hard reasons: explicitly rejects `IQ1_M` (`only Q3_K, Q4_K, Q6_K, Q8_0, IQ2_XXS, IQ3_XXS`) and requires `>= 12 GB VRAM`.
- **`chonk.cpp v2.6.0` CUDA** succeeded on 4 GB VRAM:
  - Full non-expert trunk (`4,825.78 MiB`) exceeds 3,770 MiB free VRAM; moving `token_embd.weight` (188 MiB) and `blk.\d+.attn_(gate|output|q_b).weight` (2.77 GiB) to CPU via comma-separated `-ot` kept all 34 MoE layers on CUDA0 with `640–960 MiB` GPU MoE cache + `8–9 GiB` RAM host tier + `O_DIRECT` NVMe.
  - Optimized decode **2.64×** from `1.55 tok/s` baseline to **`3.91 tok/s` stable (16K `q8_0` + CPU BF16 vision)** and **`4.10 tok/s` peak** (`3,719–3,755 MiB` VRAM). 32K fit cleanly via `q4_0` KV at `3.55 tok/s`.
  - **Why DFly2.1 speculative decoding failed on NVMe-bound 220B:** Even with **72.7% draft acceptance** on GPU (`Hy4.1-flash-DFly2.1-Q4_K_M.gguf`, `k=2`), verifying 3–5 tokens simultaneously fans out ~2.5× more unique cold NVMe experts AND shrinks the GPU MoE cache, dropping decode from `3.91` to `1.47 tok/s` (and `0.61 tok/s` on CPU draft).
  - **Incompatibilities noted:** `alesha-pro`'s `Hy4.1-flash-DFly2.1-Q8_0.gguf` uses Tundra's `hy_v4_next_dfly` arch string (rejected by `chonk.cpp`; V3sr's `Q4_K_M` uses `hy_v4_flash_dfly`), and `Hy4.1-Flash-refusal-direction.gguf` uses rank-3 `(3072, 3)` tensors incompatible with `llama.cpp`/`chonk.cpp` 1D `--control-vector`.
  - **Agentic verdict:** Completed Pi Agent `bugfix_unittest` cleanly in 352s, but timed out at 360s on `multifile_refactor` because default thinking traces consume hundreds of tokens at 3.9 tok/s. Qwen4-35B-A3B is **5×–10× faster on decode and ~75× faster on prefill** on this laptop.

---

## 3. Model & Quantization Head-to-Head Summary

| Model / Quant | Size (Disk) | Best Engine | Decode (Exact / Fast) | Prefill | Quality / Reliability | Verdict |
|---|---:|---|---|---:|---|---|
| **`Qwen4-35B-A3B GSQ-RCO-IQ2_S`** | ~14 GB + 11 GB Engram | Strata 131K / Avalon 64K | **27.1 exact / 40.5 ssd-fast / 52.7–61.6 turbo** | **473–632 tok/s** | **100% greedy (18/18), 8/8 micro, 6/6 recall, 3/3 Pi** | **PRODUCTION CHAMPION** |
| `Qwen4-35B-A3B UD-IQ2_XS (v3.5)` | ~14 GB | Strata 131K | **22.3 exact (+14.4%)** / 29.2 ssd-fast | **523.5 tok/s** | 17/18 greedy, 7/8 exact, loops at `PRIOR=2.5`, **crashes Avalon** (`ggml_abort`) | Strong #2 for Strata exact only; smaller `IQ4_NL` embd frees +1 GiB RAM, but `Q6_K` head costs 128 VRAM slots |
| `Qwen4-35B-A3B UD-IQ1_S` | ~11 GB | `ik_llama.cpp` | 33.9–34.6 tok/s | — | 12/12 creative with anti-loop sampling | Superseded by `GSQ-RCO-IQ2_S` + Strata/Avalon |
| `Compact.strata` (stock) | 11.5 GB | Strata 0.1.94 | 7.1–8.0 tok/s (no MTP fits 4 GB) | 71–139 tok/s | **FAIL:** 6/18 greedy; systematically drops closing `]` in nested Python generic type hints | **REJECT** |
| `Compact-slim` (re-quantized dense/head `Q8_0 -> Q4_K/Q5_K`) | ~10.5 GB | Strata 0.1.94 | 15.0 exact / 26.0–30.0 turbo | — | Saved 1,020 MB VRAM (668 slots + own MTP), still 1.8–2.1× slower & less accurate than `IQ2_S` | **REJECT** |
| `Wicked-Hy4.1-Flash-220B-A12B IQ1_M` | 73.3 GB (incl. 33.2 GiB Engram) | `chonk.cpp v2.6.0` | 3.91–4.10 tok/s | 1.65–2.22 tok/s | Zero refusals, valid tool calls, CPU vision works | Needs 48–64 GB RAM to eliminate NVMe bottleneck |

---

## 4. What Did NOT Work (Reverted Experiments & Why)

Keeping a record of dead ends prevents repeating them:

1. **`--moe-cache-cpu-share 0.25` on single-channel DDR5:** Hurt `Hy4.1-Flash` (`2.60 -> 1.92 tok/s`) because single-channel DDR5 (40.8 GB/s) saturates immediately when CPU shares MoE compute alongside GPU streaming.
2. **`--suffix-draft 3` on 4 GB VRAM Strata:** Consumed 82 MiB VRAM for 12-token CUDA graphs, starving expert cache slots and tripping the 3,750 MiB limit.
3. **`--prefill 256 / 512` on Strata 4 GB:** Exceeded 3,750 MiB VRAM (`3,761–3,763 MiB`). `--prefill 128` is the safe ceiling.
4. **`--spec 6` (`VMAX_T=7`) on Strata 4 GB:** Exceeded 3,750 MiB VRAM (`3,751 MiB`); `--spec 5` (`VMAX_T=6`) is optimal.
5. **`STRATA_HC_Q8=1`:** Slower than `0` (`42.49` vs `52.59 tok/s`).
6. **CPU thread pool `0,2,4,6,8,10` (6 cores):** Dropped decode from `52.59` to `29.49 tok/s` because starving core 0 stalled GPU kernel launch and async I/O dispatch. Always keep core 0 free (`2,4,6,8,10`).
7. **Predictive SSD Direct-I/O Prefetch (`patches/experimental/direct-first.patch`, `direct-votes.patch`):**
   - `direct-first.patch` (single top prediction) regressed decode `15.82 -> 12.77 tok/s` due to SSD queue contention (1,488 / 3,145 hits).
   - `direct-votes.patch` (multi-row vote threshold 1.8, max 1/layer) hit 39.6% (1,078 / 2,721) and averaged `17.20` vs `14.67 tok/s` control, but its 95% CI `(0.845–1.553)` did not exclude a slowdown and time-per-solved-task regressed (`24.04s` vs `21.21s`). Not merged to production.
8. **Benchmarking without RAM preflight (`scripts/preflight.py`):** Background desktop RAM usage fluctuates by several GiB, changing page-locked resident experts and swinging decode by ~2×. Every valid A/B must pin `--resident-budget-gib`, verify `preflight.py`, and use >= 5 interleaved pairs via `bench/ab_config.py`.

---

## 5. Agent Harness & Workflow Optimizations

- **Persistent Thinking Mode (`pi-extensions/persistent-thinking/`):**
  - Engine-aware per-turn sampler `reasoning_budget_tokens` (`1536` Turn 1 -> `512` routine tool turns -> `2048` recovery/pivots -> `1`/`0` final handoff) without wiping KV cache.
  - Hashed prefix slot keys (`sha256(engine + model + systemPrompt + tools)`) + Strata `/slots/0` persistence (`--slot-save-path`) cut warm multi-turn TTFT to **1–3s**.
  - Head-preserving `read` output trimming (`400 lines / 16K chars`) prevents context blowup while keeping exact continuation offsets.
  - Verified live on multi-file repos (**100–111s** end-to-end with unit tests passing, `3,737 MiB` peak VRAM) and **25/25** automated extension tests.
- **SearXNG Isolation (`opencode.json`):** `searxng_*` MCP tools are isolated strictly to `qwen4-local` and never enabled globally.

---

## 6. Complete Patch Catalog (`patches/`)

| Path | Target Engine | Purpose | Status |
|---|---|---|---|
| `patches/full/strata.patch` | `Strata` (`3c18849`) | Complete reproducible working-tree diff | **Production (verified `OK`)** |
| `patches/full/avalon.patch` | `Avalon` (`9c7ae98`) | Complete reproducible working-tree diff | **Production (verified `OK`)** |
| `patches/full/ik_llama.cpp.patch` | `ik_llama.cpp` (`6a5d03c`) | Complete reproducible working-tree diff | **Production (verified `OK`)** |
| `patches/01-adaptive-nucleus-topk.patch` | `ik_llama.cpp` | `--moe-top-p` / `--moe-min-k` adaptive routing | Historical / experimental |
| `patches/02-layer-ahead-prefetch.patch` | `ik_llama.cpp` | Layer `L+1` `_mm_prefetch` | Historical / experimental |
| `patches/03-avalon-strict-arena-budget.patch` | `Avalon` | Strict `GGML_CUDA_MOE_ARENA_MB` across 18 shapes | Merged in `full/avalon.patch` |
| `patches/04-avalon-128k-4gb.patch` | `Avalon` | `GGML_CUDA_IDX_K_TYPE`, `DRAFT_KV_HOST`, fused `get_rows_mean` | Merged in `full/avalon.patch` |
| `patches/05-avalon-arena-and-preload-kv.patch` | `Avalon` | `PRELOAD_KV=1` (`79 -> 1,080` preloaded GPU experts) | Merged in `full/avalon.patch` |
| `patches/15-strata-reuse-aio.patch` | `Strata` | Reuse async I/O contexts (`STRATA_REUSE_AIO=1`) | Merged in `full/strata.patch` |
| `patches/16-avalon-dynamic-moe-gear.patch` | `Avalon` | Dynamic MoE routing gear control | Merged in `full/avalon.patch` |
| `patches/17-strata-ssd-only-tail-skip.patch` | `Strata` | `STRATA_ROUTE_TAIL_SKIP_SSD=1` (`+93.7%` decode, exact VRAM+RAM) | Merged in `full/strata.patch` |
| `patches/18-strata-dynamic-gear-route-prior-root-cache.patch` | `Strata` | Dynamic gear, route prior, root cache | Merged in `full/strata.patch` |
| `patches/pi-local-speed.patch` | Pi Agent | Local inference latency optimizations | Standalone |
| `patches/experimental/direct-first.patch` | `Strata` | Single-prediction direct-I/O SSD prefetch | Reverted (regressed) |
| `patches/experimental/direct-votes.patch` | `Strata` | Multi-row voted direct-I/O SSD prefetch | Experimental (inconclusive CI) |
