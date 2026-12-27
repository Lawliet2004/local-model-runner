# Qwen4-35B-A3B Optimization & Persistent Thinking Mode — Final Campaign Report

**Date:** 2026-12-26  
**Hardware:** RTX 2050 Mobile (4096 MiB VRAM, `sm_86`, PCIe 4.0 x8 = 13.5 GB/s), AMD Ryzen 5 7535HS (6C/12T), 16 GB single-channel DDR5, WD SN810 NVMe SSD  
**Safety Envelope:** Hard abort if `peak_vram_mib > 3750`. Zero OOMs, zero broken builds, all A/B tests run with 3 interleaved pairs and pinned `--resident-budget-gib`.

---

## 1. Controlled Interleaved A/B Results

### M2: Strata Layer-Major Prefill with MTP (`STRATA_PREFILL_LAYER_MAJOR=1`, `STRATA_PREFILL_LM_MARGIN_MIB=32`)
Pinned `--resident-budget-gib 3.0`, exact routing (`TAIL_SKIP=0`), 3 interleaved pairs (`bench/qwen4_opt_campaign/m2_layer_major/summary.json`):

| Turn | Control Median | Layer-Major Median | Paired Ratios (3 pairs) | Median Speedup | Peak VRAM | Needle Recall |
|---|---:|---:|---|---:|---:|---|
| **12,273 tok cold** | 74.28 tok/s (165.2s) | **473.45 tok/s** (25.9s, pk 497.3) | 6.66×, 6.37×, 6.29× | **6.37×** | 3737–3739 MiB | 3/3 (100%) |
| **693 tok tool-like** | 68.19 tok/s (10.16s) | **262.80 tok/s** (2.64s, pk 290.1) | 3.72×, 3.85×, 3.98× | **3.85×** | 3737–3739 MiB | 3/3 (100%) |
| **38 tok short** | 3.33s TTFT | **3.20s TTFT** | 0.69×, 0.96×, 0.98× | **0.96× (no regression)** | 3737–3739 MiB | — |

**Decision:** **KEEP** — shipped in `configs/strata_iq2s_131k_peak.json`.

### M3: `STRATA_RAM_ADAPT=4` with MTP + Layer-Major (Exact Lossless Routing)
3 interleaved pairs each at 3.0 GiB and 5.0 GiB pinned resident RAM (`bench/qwen4_opt_campaign/m3_ram_adapt_{3p0,5p0}g/summary.json`):

| Pinned Resident RAM | Control Median | `STRATA_RAM_ADAPT=4` Median | Paired Ratios | Median Speedup | Peak VRAM |
|---|---:|---:|---|---:|---:|
| **3.0 GiB** | 13.97 tok/s | **21.14 tok/s** | 1.54×, 1.48×, 1.49× | **+49.3% (1.493×)** | 3697 MiB (+0 MiB) |
| **5.0 GiB** | 16.10 tok/s | **22.77 tok/s** | 1.48×, 1.45×, 1.41× | **+45.4% (1.454×)** | 3697 MiB (+0 MiB) |

**Decision:** **KEEP** — shipped in `configs/strata_iq2s_131k_peak.json`.

### M4: Avalon 64K Exact vs Upgraded Strata 131K Exact (4K → 56K Context)
100% needle recall on all 8 cells (`bench/qwen4_opt_campaign/m4_avalon_vs_strata_ctx/summary.json`):

| Filled Context | Avalon Prefill | **Strata Prefill** | Prefill Speedup | Avalon Exact Decode | Strata Exact Decode | Avalon TTFT | **Strata TTFT** |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **4,568 tok** | 99.5 tok/s | **430.0 tok/s** | **4.32×** | 23.13 tok/s | 23.06 tok/s | 45.9s | **10.6s** |
| **18,958 tok** | 119.4 tok/s | **497.9 tok/s** | **4.17×** | 25.89 tok/s | 18.69 tok/s | 158.8s | **38.1s** |
| **38,051 tok** | 127.9 tok/s | **489.2 tok/s** | **3.83×** | 18.82 tok/s | 18.03 tok/s | 297.6s | **77.8s** |
| **55,877 tok** | 128.8 tok/s | **475.8 tok/s** | **3.69×** | 21.03 tok/s | 18.71 tok/s | 433.7s | **117.4s** |

**Decision:** Switched default Pi profile to **Strata 131K exact** (`~/.local/bin/pi`, `~/.pi/agent/extensions/qwen4-control.ts`, `~/.pi/agent/models.json`). Avalon 64K remains available via `/ctx 64k`.

### M6: Opt-In SSD-Only Tail-Skip (`STRATA_ROUTE_TAIL_SKIP_SSD=1`)
Patch exported to `patches/17-strata-ssd-only-tail-skip.patch`, wired as `MODE=ssd-fast` in `scripts/launch_strata.sh`. 3 interleaved A/B/C pairs at 3.0 GiB resident (`bench/qwen4_opt_campaign/m6_ssd_only_tail_skip/summary.json`):

| Mode | Median Decode | Paired Ratios vs Exact | Peak VRAM | Routing Behavior |
|---|---:|---|---:|---|
| `exact` (`TAIL_SKIP=0`) | 20.89 tok/s | 1.00× | 3695–3697 MiB | 100% lossless |
| **`ssd-fast` (`TAIL_SKIP=3`, `SSD=1`)** | **40.47 tok/s** | 1.90×, 1.94×, 2.00× (**+93.7%**) | 3697–3699 MiB | Keeps all VRAM + RAM experts exact; skips only cold SSD misses |
| `all_skip3` (`TAIL_SKIP=3`, `SSD=0`) | 46.22 tok/s | 2.17×, 1.98×, 2.51× (+116.6%) | 3697 MiB | Skips both RAM and SSD tail misses |

---

## 2. Persistent Thinking Mode Upgrades & Live Real-Codebase Verification (M5 & M7)

- **Shipped in `pi-extensions/persistent-thinking/core.ts` and `index.ts`:**
  - Engine-aware per-turn sampler-side `reasoning_budget_tokens` (`1` on Strata / `0` on Avalon for `finalHandoffRequested`, `1536` Turn 1, `512` routine tool turns, `2048` recovery/pivots — 0 KV cache wipe).
  - Hashed prefix slot keys (`sha256(engine + model + systemPrompt + tools)`) + Strata `/slots/0` support (`--slot-save-path` added to `scripts/launch_strata.sh`).
  - Pinned `exact` routing default (`gearPolicy = "exact"`).
  - Head-preserving `read` trimming (`400 lines / 16K chars` with exact continuation `offset=...`).
  - Piggybacked `task_checkpoint` guidance.
- **Unit & Integration Tests:** `node --test tests/test_persistent_thinking.mjs tests/test_pi_extension_integration.mjs` — **25/25 PASS** (1.79s).
- **M7 Live Real-Codebase Verification (`bench/verify_persistent_live.py` on multi-file Python repo with `--persist yolo --verify "python3 -m unittest discover -s tests -v"`):**
  - **Run 1 (Cold multi-file bugfix):** Passed in **111.28s** (cold Turn 1 TTFT dropped to **12s**, warm multi-turn TTFT **1–3s**, live exact decode **20.6–24.7 tok/s**, live per-turn budgets `1536 → 512` confirmed in server log, disk ledger written, all tests passing).
  - **Run 2 (New feature + 5 new unit tests):** Passed in **100.85s** (7/7 tests passing, exit 0, peak VRAM **3737 MiB** <= 3750 MiB).
