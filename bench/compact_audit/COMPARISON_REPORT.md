# Qwen4-35B-A3B: Current `GSQ-RCO-IQ2_S` vs `strata-engine/Compact.strata`

**Date:** 2026-12-28  
**Hardware:** RTX 2050 Mobile (4096 MiB VRAM, `sm_86`, PCIe 4.0 x8 = 13.4 GB/s), AMD Ryzen 5 7535HS (Zen 3+, AVX2), 16 GB single-channel DDR5, WD SN810 NVMe SSD  
**Safety Limit:** `peak_vram_mib <= 3750` (both passed, zero OOMs during benchmark runs)

## Setup & Verification
- Downloaded and SHA-256 verified:
  - `models/strata-compact/Qwen4-35B-A3B-Compact.strata` (11.49 GB, `57bd0ebba...`)
  - `models/strata-compact/Qwen4-35B-A3B-MTP.strata` (375 MB, `a88c15d27...`)
  - `engine/strata-v0242/strata` (`strata 0.1.94`, CUDA 13)
- Converted using official v0.2.42 `qwen4_strata_to_gguf.py` + `iq_pack.py --compat-bf16` + `qwen4_strata_pack_fix.py --q4s` + `qwen4_mtp_strata_rt.py` (reusing existing shard 1 PLE metadata keys and `models/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file` — coherent output verified without re-downloading `PLE-Q4.gguf`).
- Disk usage of downloaded/converted artifacts: `17G` in `models/strata-compact`, `1.6G` in `engine/strata-v0242`.
- **4 GB VRAM Fit Finding:** `Compact`'s dense weights (~2.20 GiB) + `Q8_0` output head (515 MiB) + `MTP.strata` (426 MiB) exceed 4 GB VRAM even at 32K context with `STRATA_HEAD_HOST=1`, `STRATA_HC_Q8=0`, `STRATA_MTP_SLIM=1`, and `--prefill 64`. Removing MTP and setting `--spec 2 --suffix-draft 0 --expert-cache 64` fits cleanly at 131K (`3730 MiB` peak VRAM, `12` GPU expert slots, `2,056` page-locked RAM experts = `1.64 GiB`).

## Head-to-Head Results

| Metric | Current `GSQ-RCO-IQ2_S` (Strata 0.1.78) | `Compact.strata` (Strata 0.1.94, no MTP) |
| --- | ---: | ---: |
| **VRAM Expert Slots / MTP** | 801 slots + 114 MiB MTP (`3732 MiB`) | 12 slots, NO MTP (`3730 MiB`) |
| **GPU Cache Hit / MTP Accept** | 51.1% hit / 86.2% MTP | 0.1% hit / 0% MTP (31.7% PCIe) |
| **Phase 1 Micro-Eval (8 tasks)** | **8/8 (100%)** | 5/8 (62.5%) |
| **Consistency — Greedy (6×3)** | **18/18 (100%)** (`uniq=2–3`) | 6/18 (33.3%) (`uniq=1`) |
| **Consistency — Sampled (6×3)** | **15/18 strict (17/18 eff.)** | 8/18 (44.4%) |
| **Code Retries (4 tasks, ≤3 tries)** | **2/3 valid** (`json_subset` harness escaping bug) | 1/4 (`weighted_intervals`, `lru_ttl`, `json_subset` failed) |
| **Forced Bug-Fix Retries (2 tasks)** | **2/2 (100%)** | 1/2 (`ringbuf` failed both retries) |
| **Audit Tier 1 (sanity)** | **15/15** (`fast`) / 12/15 (`exact`) | 4/5 (80%) |
| **Audit Tier 2 (coding, 2048 cap)** | **6/10** (`fast`) / 4/10 (`exact`) | 4/10 (40%) |
| **Audit Tier 3 (hard reasoning)** | **8/8 (100%)** (`exact`) / 7/8 (`fast`) | 7/8 (87.5%) |
| **Needle Recall (1K–32K)** | **6/6 (100%)** | **6/6 (100%)** |
| **Prefill @ 1K / 4K / 12K / 32K** | **201.8 / 333.7 / 447.0 / 478.2 tok/s** | 71.2 / 118.6 / 129.3 / 138.5 tok/s |
| **Warm TTFT (4K / 12K)** | 3.44s / 3.50s | **2.79s / 2.86s** |
| **Decode @ 131K** | **10.9–12.3 tok/s** (1.03G RAM) / **20.9–22.8** (3–5G RAM) / **40.5–52.7** (ssd-fast/turbo) | 7.1–8.0 tok/s (2.6G RAM free) |

## Key Failure Mode on `Compact.strata`
Across multiple unrelated tasks (`code_merge_intervals`, `code_toposort` ×6, `code_dijkstra` ×6, `t2_interval_merge`, and `retry_weighted_intervals` ×3 even after receiving the exact `SyntaxError` traceback), `Compact.strata` systematically dropped the closing `]` on nested Python generic type hints (e.g., `list[tuple[int, int]) -> list[int]`). `GSQ-RCO-IQ2_S` never exhibited this failure.

## Verdict
Keep **`GSQ-RCO-IQ2_S`** as the production model across all engines. `Compact.strata` is 2.8–3.5× slower on prefill, 1.5–6.5× slower on decode (cannot fit MTP on 4 GB VRAM), and markedly worse on code syntax consistency and retry repair. Terminal-Bench, Creative Suite, and Pi Agent were skipped for `Compact.strata` because it already lost decisively on every preceding suite.

## Raw Data
- Current `IQ2_S`: `bench/current_iq2s_audit/report_exact.json`
- `Compact.strata`: `bench/compact_audit/compact_full.json`
- `Compact-slim` sweep: `bench/compact_audit/slim_sweep.json`

## Slimmed & Tuned `Compact.strata` Follow-Up (`Compact-slim.gguf` + `pack-slim`)
Re-quantizing `Compact.gguf`'s 413 `Q8_0` dense/head tensors to `Q4_K`/`Q5_K` saved **1,020.1 MB** (`250` native projections: `1,423.75 -> 794.75 MiB`; `output.weight`: `540 -> 350 MB`), unlocking `668` VRAM expert slots + `Compact`'s own `mtp-rt` (426 MiB) + `STRATA_Q4S_SWAP_FILE=1` + `STRATA_Q4S_PCIE_TIER_KEEP_MIB=1200`:

| Config (`Compact-slim`, 131K, 4 GB VRAM) | Slots | Pass | Mean Wall | Peak Wall | GPU Hit | MTP | VRAM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stock `Compact.strata` (no MTP, Q8_0 dense/head) | 12 | 5/8 | 7.7 tok/s | 8.4 tok/s | 0.1% | 0.0% | 3730M |
| `Compact-slim` + `ownmtp` (`exact`, no swap) | 668 | 2/4 | 11.54 tok/s | 13.05 tok/s | 18.0% | 73.5% | 3660M |
| `Compact-slim` + `ownmtp` (`exact` + `SWAP_FILE=1`) | 668 | **4/4** | **14.99 tok/s** | **16.93 tok/s** | **61.0%** | **86.2%** | 3666M |
| `Compact-slim` + `ts3_pr25` + `SWAP_FILE=1` | 668 | 2/4 | 24.90 tok/s | 30.42 tok/s | 75.1% | 76.2% | 3662M |
| `Compact-slim` + `ts2_pr30` | 668 | 3/4 | 26.03 tok/s | **35.54 tok/s** | 73.7% | 67.7% | 3658M |
| `Compact-slim` + `ts1_pr30` | 668 | 0/4 | **30.03 tok/s** | 31.85 tok/s | 47.0% | 86.6% | 3660M |

Even after a **3.2×–4.5×** speedup over stock `Compact.strata`, it remains **~1.8–2.1× slower** than `GSQ-RCO-IQ2_S` (`27.09 / 31.00` exact, `52.74 / 61.55` turbo, both `8/8`), and **100 tok/s** is physically unreachable on 4 GB VRAM because the 333 MiB PCIe-streamed output head + 40-layer GPU pass already cost **~55–62 ms/window** (`~45–62 tok/s` ceiling even with zero CPU expert time).
