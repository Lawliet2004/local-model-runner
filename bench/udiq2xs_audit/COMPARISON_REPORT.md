# Qwen4-35B-A3B: Current `GSQ-RCO-IQ2_S` vs `Unsloth UD-IQ2_XS (Dynamic v3.5)`

**Date:** 2026-12-29  
**Hardware:** RTX 2050 Mobile (4096 MiB VRAM, `sm_86`), Ryzen 5 7535HS (6C/12T), 16 GB DDR5, WD SN810 NVMe SSD  
**Safety Limit:** `peak_vram_mib <= 3750` (passed on all Strata runs; max 3737 MiB)

## Head-to-Head Results (Same-Day Back-to-Back + Full Suites)

| Metric | Current `GSQ-RCO-IQ2_S` | `Unsloth UD-IQ2_XS` (v3.5) | Winner |
| --- | ---: | ---: | --- |
| **Strata 131K `exact` (H2H)** | **8/8**, 19.49 mean (26.83 pk) tok/s | 7/8, **22.30 mean (27.80 pk) tok/s** | Speed: `UD-IQ2_XS` (+14.4%) / Acc: `IQ2_S` |
| **Strata 131K `ssd-fast` (H2H)** | **8/8**, **31.09 mean (38.57 pk) tok/s** | **8/8**, 29.17 mean (34.95 pk) tok/s | `IQ2_S` (+6.6%) |
| **Strata 131K `turbo` (`PRIOR=2.5`)** | **8/8**, **52.74 mean (61.55 pk) tok/s** | 0/8 (repetition loops) | `IQ2_S` |
| **Avalon 64K `exact` (H2H)** | **7/8**, 22.90 mean (29.31 pk) tok/s | 1/8 (`ggml_abort` crash on task 2) | `IQ2_S` |
| **VRAM Slots / Resident RAM** | **802 slots** / 2.14 GiB RAM | 674 slots / **3.19 GiB RAM** | Mixed (`IQ4_NL` embd saves 731 MB RAM; `Q6_K` head costs 128 VRAM slots) |
| **Prefill @ 1K / 4K / 12K / 32K** | 201.8 / 333.7 / 447.0 / 478.2 tok/s | **226.2 / 403.5 / 499.9 / 523.5 tok/s** | `UD-IQ2_XS` (+9–21%) |
| **Warm TTFT (4K / 12K)** | 3.44s / 3.50s | **2.75s / 2.70s** | `UD-IQ2_XS` |
| **Needle Recall (1K–32K)** | **6/6 (100%)** | **6/6 (100%)** | Tie |
| **Consistency — Greedy (6×3)** | **18/18 (100%)** | 17/18 (94.4%) | `IQ2_S` |
| **Consistency — Sampled (6×3)** | 15/18 strict (17/18 eff.) | **16/18 (88.9%)** | `UD-IQ2_XS` (strict) / `IQ2_S` (eff.) |
| **Code Retries (≤3 tries)** | **2/3 valid** (`weighted_intervals` a1 PASS) | 1/4 (`weighted_intervals` failed 3/3) | `IQ2_S` |
| **Forced Bug-Fix Retries (2 tasks)** | 2/2 (fix1 + fix2) | **2/2 (both fix1)** | `UD-IQ2_XS` |
| **Audit Tier 1 / 2 / 3 (`exact`)** | 4/5 (`exact`) / **4/10** / **8/8** | 4/5 / 3/10 (6/10 hit 2048 cap) / **8/8** | `IQ2_S` |

## Verdict
Keep **`GSQ-RCO-IQ2_S`** as your primary model. `UD-IQ2_XS` is far better than `Compact.strata` and genuinely **+14% faster in Strata 131K `exact`** (thanks to its smaller `IQ4_NL` token embeddings freeing +1 GiB RAM for resident experts), but it loses on **Avalon 64K** (crashes), **Strata `ssd-fast`/`turbo`** (128 fewer VRAM slots and loops at `PRIOR=2.5`), and slightly trails on **coding accuracy/conciseness** (`retry_weighted_intervals`, Tier 2 token budget).

## Raw Data
- Head-to-head: `bench/udiq2xs_audit/head_to_head.json`
- Full `UD-IQ2_XS` audit: `bench/udiq2xs_audit/udiq2xs_full.json`
- Current `IQ2_S` audit: `bench/current_iq2s_audit/report_exact.json`
