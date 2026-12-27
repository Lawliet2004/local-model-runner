# Strata Qwen4-35B-A3B — Millisecond-Level Bottleneck Breakdown (1K → 1M Context)

All timings captured directly from Strata (`STRATA_DECODE_TIMING=1 STRATA_VERIFY_PROFILE=1 STRATA_IO_STATS=1 STRATA_COMMIT_TIMING=1`) on RTX 2050 Mobile (4096 MiB VRAM, PCIe 4.0 x8 = 13.5 GB/s) + Ryzen 5 7535HS + 16 GB single-channel DDR5 (~40.8 GB/s) + WD SN810 NVMe SSD.

---

## 1. Per-Window Millisecond Breakdown Across Context Lengths

| Stage / Metric | 1K `turbo` (`r584`, 59.7 tok/s) | 1K `turbo` (`r584`, 55.3 tok/s) | 1K `exact` (`r584`, 27.1 tok/s) | 96K (`131K` tier, 30.1 tok/s) | 120K (`131K` tier, 36.6 tok/s) | 64K (`262K` tier, 21.4 tok/s) | 128K (`262K` tier, 19.9 tok/s) | 185K (`262K` tier, 20.3 tok/s) | 384K / 512K / 1M |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Avg Window `T` / Accepted Tok** | 3.92 / **3.52** | 3.79 / **3.38** | ~3.8 / ~3.3 | 3.87 / **3.15** | 3.71 / **3.25** | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | VRAM OOM |
| **Total ms / window** | **58.89 ms** | **61.11 ms** | ~120 ms | **104.61 ms** | **88.99 ms** | **46.64 ms** | **50.35 ms** | **49.18 ms** | — |
| **Effective ms / token** | **16.73 ms** | **18.08 ms** | **36.91 ms** | **33.21 ms** | **27.38 ms** | **46.64 ms** | **50.35 ms** | **49.18 ms** | — |
| `verify` total | 49.48 ms | 51.62 ms | ~105 ms | 87.95 ms | 74.21 ms | 46.34 ms | 50.11 ms | 49.09 ms | — |
| └─ `GPU-reach wait` (dense+attn+head) | 23.51 ms | 23.82 ms | ~24 ms | 25.85 ms | 26.18 ms | 21.38 ms | 22.37 ms | 23.49 ms | — |
| └─ `per-layer host` total | **22.12 ms** | **23.92 ms** | ~75 ms | **56.52 ms** | **44.37 ms** | **21.30 ms** | **24.18 ms** | **22.04 ms** | — |
| &nbsp;&nbsp;&nbsp;&nbsp;├─ `plan + actq` | 0.26 ms | 0.26 ms | 0.26 ms | 0.29 ms | 0.27 ms | 0.09 ms | 0.11 ms | 0.10 ms | — |
| &nbsp;&nbsp;&nbsp;&nbsp;├─ `jobs` (dispatch + RAM/file fetch) | **8.43 ms** | **10.39 ms** | ~35 ms | **36.23 ms** | **27.03 ms** | **16.16 ms** | **18.08 ms** | **16.52 ms** | — |
| &nbsp;&nbsp;&nbsp;&nbsp;└─ `CPU` (AVX2 expert GEMV) | **13.37 ms** | **13.21 ms** | ~40 ms | **19.82 ms** | **17.01 ms** | **4.98 ms** | **5.95 ms** | **5.41 ms** | — |
| `MTP draft` | 7.83 ms | 7.69 ms | ~7.8 ms | 9.76 ms | 9.16 ms | 0.00 ms | 0.00 ms | 0.00 ms | — |
| `adapt wait + join` (tier swaps) | 1.52 ms | 1.38 ms | ~3.0 ms | 6.84 ms | 5.56 ms | 0.27 ms | 0.21 ms | 0.06 ms | — |
| `commit / emit` | 0.06 ms | 0.42 ms | 0.08 ms | 0.06 ms | 0.06 ms | 0.03 ms | 0.03 ms | 0.03 ms | — |
| **Per-Layer Experts (CPU / VRAM / PCIe)** | 3.92 / 4.81 / 2.52 | 3.90 / 4.47 / 2.53 | ~6.5 / 1.6 / 1.9 | 6.28 / 2.94 / 1.41 | 5.81 / 3.04 / 1.67 | 2.44 / 0.01 / 0.55 | 2.45 / 0.01 / 0.55 | 2.44 / 0.00 / 0.56 | — |
| **VRAM Expert Cache Hit %** | **38.2%** | **37.2%** | **15.9%** | **20.6%** | **23.7%** | **0.2%** | **0.2%** | **0.2%** | — |
| **PCIe Streamed Expert %** | **25.3%** | **25.7%** | ~18% | **12.6%** | **15.6%** | **18.4%** | **18.3%** | **18.7%** | — |
| **KV Streaming VRAM Hit %** | **99.3–99.9%** | **99.86%** | **99.7%** | ~78% | ~75% | ~75% | **70.7%** | **67.4%** | — |

---

## 2. Detailed GPU Stage Breakdown (`strata decode GPU stages`, ms/window)

At **1K `turbo` (`59.7 tok/s`, `58.89 ms/window`, `3.52 tok/window`)**:
- **GDN Layers (30 layers):**
  - `q8+qkv/q-idx gemv`: `4.28 ms`
  - `conv + ab + z + rec`: `1.19 ms` (`rec` = `0.98 ms`)
  - `out-proj`: `1.66 ms`
  - `shared+quant`: `1.45 ms`
  - `VRAM hits`: `1.04 ms`
  - `waitB + PCIe grp` (host→GPU expert stream over PCIe 4.0 x8): `5.81 + 1.84 = 7.65 ms`
  - **`waitCPU`** (GPU stalled waiting on 5-core AVX2 DDR5 expert pool): **`8.20 ms`** (rises to `26.17–35.39 ms` at 96K–120K when swap pressure evicts RAM complement!)
  - `copy+combine`: `0.61 ms`
  - `head` (output LM head): `3.49 ms`
  - `hc0/hc1` (hyper-connection norms + up/down): `~7.8 ms`
- **QSA Attention Layers (10 layers):**
  - `q8+kv-idx`: `1.03 ms`, `k/v+norm-rope`: `0.57 ms`, `attention`: `0.38–0.40 ms` (scales gently with context; KV streaming from RAM at 185K reads `1.3–3.5 GiB/req` yet keeps `GPU-reach wait` flat at `23.49 ms`!).

---

## 3. Where Every Millisecond Goes — Key Engineering Findings

1. **At 1K–32K (`turbo`, 52.7–61.5 tok/s):**
   - **40% (`23.5 ms`)** is fixed GPU trunk + dense + LM head (`GPU-reach wait`).
   - **38% (`22.1 ms`)** is CPU host expert compute (`13.4 ms` AVX2 GEMV + `8.4 ms` job dispatch/DDR5 fetch) for the ~36% of routed experts that miss both VRAM (`38.2%`) and PCIe (`25.3%`).
   - **13% (`7.8 ms`)** is mapped-draft MTP (`--mtp-q4 all`, `3.52 tok/window` accepted -> **3.52× amortization** of the 58.9 ms window!).
2. **At 96K–120K (`131K` tier, 34.4–35.8 tok/s):**
   - `GPU-reach wait` barely moves (`23.5 → 26.2 ms`, +2.7 ms for 100× longer KV!).
   - The real slowdown is **`jobs` (dispatch/file fetch) jumping from `8.4 ms` to `27.0–36.2 ms`** as OS page cache competes with the 0.70 GiB pinned KV + 6–7 GiB swap.
3. **At 64K–185K (`262K` tier, 20.5–22.6 tok/s):**
   - Doubling `--max-context` to 262K consumes ~100 MiB more VRAM for QSA indexer/KV metadata (`--vram-reserve-mib 656` required), leaving ~0 VRAM expert slots (`0.2%` hit) and causing `STRATA_SPEC_COST` to drop MTP to `T=1.00`.
   - Even at `T=1`, single-token latency is only `46.6–50.4 ms/tok` (`20.0–21.4 tok/s`), and **prompt-cache warm TTFT is 1.33–3.58s** (`185,459` tokens reused in `529 ms`!).
4. **Physical Memory Wall at 384K / 512K / 1M (4 GB VRAM):**
   - **384K:** QSA indexer + KV metadata leaves insufficient VRAM for the `108 MiB` prefill chunk buffer even with `--prefill 64` and MTP disabled.
   - **512K:** Requires `2.81 GiB` pinned RAM for KV + `150–155 MiB` prefill buffer that cannot fit in 4 GB VRAM.
   - **1M:** Requires `5.63 GiB` pinned RAM for KV and leaves only **`13 MiB` of VRAM free** before MTP or prefill even initializes.
   - **Conclusion:** **262,144 tokens** is the exact hard physical ceiling on RTX 2050 4 GB VRAM.
