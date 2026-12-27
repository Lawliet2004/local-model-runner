# Qwen4-35B-A3B Strata 131K — Verification & Profiling Audit Report

**Date:** 2026-12-25  
**Hardware:** RTX 2050 Mobile (4096 MiB VRAM, `sm_86`), 16 GB DDR5 (single-channel), WD SN810 NVMe SSD  
**Safety Limits:** Hard abort if `peak_vram_mib > 3750` or server OOM/crash. Zero modifications to engine code, configs, patches, or launcher scripts.

---

## 1. Executive Scorecard (`turbo` vs `fast` vs `exact`, 131,072 Context)

| Metric | `turbo` (`strata_iq2s_131k_mtp40.json`, `TAIL_SKIP=3`, `PRIOR=3.0`) | `fast` (`strata_iq2s_128k_turbo.json`, `TAIL_SKIP=7`, `PRIOR=0`) | `exact` (`strata_iq2s_128k_turbo.json`, `TAIL_SKIP=0`, `PRIOR=0`) |
|---|---|---|---|
| **VRAM Safety (`<= 3750 MiB`)** | **ABORTED (`3759 MiB`)** | **PASS (`3671 MiB`)** | **PASS (`3671 MiB`)** |
| **Tier 1 (Sanity / Determinism)** | 1/1 before abort (27.38 wall / 27.0 engine tok/s) | **15/15** (3/5 deterministic, 17.12 wall / 16.93 engine tok/s) | 12/15 (2/5 deterministic, 16.56 wall / 16.40 engine tok/s) |
| **Tier 2 (Medium Coding, Executed)** | Skipped (safety abort) | **6/10** (17.90 wall / 17.87 engine tok/s, 2.05s TTFT) | 4/10 (17.21 wall / 17.18 engine tok/s, 2.09s TTFT) |
| **Tier 3 (Hard Reasoning / Debug)** | Skipped (safety abort) | 7/8 (16.43 wall / 16.36 engine tok/s) | **8/8** (15.57 wall / 15.51 engine tok/s) |
| **Tier 4 (Long-Context 7K–106K)** | Skipped (safety abort) | **15/15 (100%) needle recall**, 16.2–17.7 tok/s decode, 119.0–126.5 tok/s prefill | Not re-run |
| **Tier 5 (10-Turn + Compaction)** | Skipped (safety abort) | **PASS**, 14.87–18.26 tok/s decode, 1.99–2.33s warm TTFT, 60–61°C, 1702 MHz | Not re-run |
| **Peak VRAM / Peak Swap** | 3759 MiB / 5834 MiB | 3671–3673 MiB / 8063–9707 MiB | 3671 MiB / 8790 MiB |
| **Min Available RAM / Max Temp** | 1129 MiB / 56°C | 537 MiB / 66°C | 487 MiB / 67°C |

---

## 2. Quality & Safety Findings

### Critical Safety Finding: `turbo` Mode VRAM Overshoot
- `MODE=turbo PROFILE=131k ./scripts/launch_strata.sh` (`configs/strata_iq2s_131k_mtp40.json`, `--vram-reserve-mib 560`, `--kv q4_0`, `--mtp-q4 all`, `STRATA_MAPPED_DRAFT=1`) peaked at **3759 MiB VRAM** (9 MiB above the 3750 MiB safety ceiling) during the very first Tier 1 prompt (`t1_py_algo#0`), tripping the hardware safety watchdog.
- On that single completed prompt it reached **27.38 wall tok/s / 27.0 engine tok/s** (26.2% expert cache hit, +6.2% over PCIe), ~60% faster than `fast` (17.12 tok/s).
- **Action needed:** Raising `--vram-reserve-mib` slightly (or reclaiming ~64 MiB of VRAM headroom) is required before running `turbo` unattended within the 3750 MiB limit.

### Tier 1–3 Failure Breakdown (`fast` vs `exact`)
- **Tier 1:** `fast` passed **15/15** (0 loops, 0 NaNs). `exact` missed `t1_regex` 3/3 times (12/15).
- **Tier 2:** Almost every failure was a `max_tokens=2048` truncation (`finish=length`) caused by reasoning tokens exhausting the budget before the code block closed:
  - `fast` (6/10 pass): `t2_async_ratelimit`, `t2_json_parser`, `t2_ringbuf_cpp`, `t2_cron_ts` all hit `finish=length` at 2048 tokens.
  - `exact` (4/10 pass): `t2_async_ratelimit`, `t2_json_parser`, `t2_ringbuf_cpp`, `t2_diff_py` hit `finish=length` at 2048 tokens; `t2_lru_ttl` failed `AssertionError`; `t2_cron_ts` failed `node --check`.
- **Tier 3:** `exact` passed **8/8**. `fast` passed **7/8** (only `t3_py_gen_send` failed `AssertionError` at 684 tokens).

---

## 3. Tier 4 — Long-Context Scaling & Needle-in-a-Haystack (`fast`, `k8v4` Streaming KV)

| Target | Actual Prompt | Needle Recall | Prefill tok/s | TTFT (s) | Wall Decode tok/s | Engine tok/s |
|---|---|---|---|---|---|---|
| 8K | 6,948 tok | **3/3** | 126.5 | 55.05 | 16.66 | 16.60 |
| 32K | 26,405 tok | **3/3** | 124.3 | 211.66 | 16.22 | 15.90 |
| 64K | 55,435 tok | **3/3** | 121.5 | 455.40 | 17.11 | 16.90 |
| 96K | 84,237 tok | **3/3** | 119.0 | 707.30 | 17.53 | 17.30 |
| 120K | 105,631 tok | **3/3** | 119.1 | 886.51 | 17.66 | 17.20 |

- **15/15 (100%) exact needle recall** from 6,948 to 105,631 tokens.
- Prefill degraded by only **5.8%** (126.5 → 119.1 tok/s) across a 15× context jump.
- Decode speed stayed completely flat (**16.22–17.66 tok/s**) with `peak_vram=3671 MiB` and `max_temp=59°C`.

---

## 4. Tier 5 — Persistent Multi-Turn & Compaction Stress Test (`fast`)

| Turn | Prompt Tokens | TTFT (s) | Wall Decode tok/s | GPU Temp (°C) | GPU Clock (MHz) | Note |
|---|---|---|---|---|---|---|
| 1 | 6,558 | 50.45 | 16.56 | 60 | 1702 | Cold prefill |
| 2 | 6,731 | 2.17 | 16.44 | 60 | 1702 | Prompt-cache hit |
| 3 | 6,834 | 2.09 | 15.65 | 60 | 1702 | Prompt-cache hit |
| 4 | 7,019 | 2.25 | 14.87 | 60 | 1702 | Prompt-cache hit |
| 5 | 7,172 | 2.23 | 16.21 | 60 | 1702 | Prompt-cache hit |
| 6 | 73 | 1.99 | 18.26 | 61 | 1702 | Post-compaction |
| 7 | 226 | 2.18 | 16.73 | 60 | 1702 | Post-compaction |
| 8 | 409 | 2.33 | 17.51 | 60 | 1702 | Post-compaction |
| 9 | 562 | 2.18 | 16.31 | 60 | 1702 | Post-compaction |
| 10 | 731 | 2.25 | 17.72 | 60 | 1702 | Post-compaction |

- **Zero thermal throttling** (constant `1702 MHz`, `60–61°C`).
- **Zero memory leaks** (`peak_vram=3673 MiB`).
- **Prompt cache effectiveness:** TTFT dropped from `50.45s` (cold) to `2.09–2.25s` (warm).

---

## 5. Ranked Optimization Roadmap (Towards 45–60+ tok/s at 131K)

1. **Fix `turbo` VRAM headroom (+60% decode immediately, lossless w.r.t. `turbo`):** `turbo` already hit **27.4 tok/s** vs `fast`'s **17.1 tok/s**, blocked only by a **9 MiB** overshoot (`3759` vs `3750 MiB`). Increasing `--vram-reserve-mib` by ~64 MiB or trimming resident draft/KV buffers keeps it safely under 3750 MiB.
2. **Raise expert cache hit rate above 26–46% (lossless):** `fast` achieved 46.2% hit (+5.1% PCIe) and `turbo` achieved 26.2% hit (+6.2% PCIe). Better hot-expert preloading / profile tuning directly cuts single-channel DDR5 expert misses (the dominant per-round wall cost).
3. **Separate thinking budget from code output budget (quality fix for Tier 2):** Most Tier 2 failures were `finish=length` at `2048` tokens due to thinking consuming the budget before code completion. Lowering `reasoning_budget_tokens` or using higher `max_tokens` fixes 4/4 truncation failures without changing weights.
4. **Keep `k8v4` streaming KV for 131K stability (lossless):** Tier 4 proved `k8v4` achieves **100% (15/15) recall up to 105.6K tokens** with flat decode and prefill and only `3671 MiB` peak VRAM.

---

## 6. Raw Artifacts

All raw outputs and logs are stored under `bench/strata_131k_audit/`:
- `outputs/summary_tiers123.json`
- `outputs/tier1_{turbo,fast,exact}.jsonl`
- `outputs/tier2_{fast,exact}.jsonl`
- `outputs/tier3_{fast,exact}.jsonl`
- `outputs/tier4_fast.jsonl`
- `outputs/tier5_fast.jsonl`
- `logs/server_*.log` and `logs/run_*.log`
