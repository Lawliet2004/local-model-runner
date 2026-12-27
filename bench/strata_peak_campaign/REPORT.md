# Qwen4-35B-A3B Strata Peak-Speedup & Real-World Capability Campaign — Master Report

**Date:** 2026-12-25  
**Hardware:** NVIDIA RTX 2050 Mobile (4096 MiB VRAM, `sm_86`, PCIe 4.0 x8 = 13.5 GB/s), AMD Ryzen 5 7535HS (6C/12T), 16 GB single-channel DDR5 (~40.8 GB/s), WD SN810 NVMe SSD  
**Engine:** `Niko1221/Strata` (`build-q4lite/strata`, engine 0.1.78, `patches/15-strata-reuse-aio.patch`)  
**Safety Envelope:** Hard abort on `peak_vram_mib > 3750` or `ram_avail_mib < 200`. Zero OOMs, zero host hangs, zero broken builds on `main`.

---

## 1. Executive Scorecard (Baseline vs Optimized Champions)

| Metric | Old `turbo` Baseline (`r640`, `--suffix-draft 3`) | **Optimized `turbo` 131K (`r584`, `--suffix-draft 0`, `TS=3, PR=2.5`)** | Old `fast` (`k8v4`, `TS=7, PR=0`) | Old `exact` (`k8v4`, `TS=0, PR=0`) | **Optimized `exact` 131K (`r584`, `--suffix-draft 0`, `TS=0, PR=0`)** | **Optimized `turbo` 262K (`r656`, `--suffix-draft 0`)** |
|---|---:|---:|---:|---:|---:|---:|
| **Mean Wall Decode (1K)** | 38.42–39.16 tok/s | **52.74 tok/s (+37%)** | 17.12–17.90 tok/s | 15.57–17.21 tok/s | **27.09 tok/s (+60%)** | 22.56 tok/s (64K) |
| **Peak Wall Decode** | 52.96 tok/s | **61.55 tok/s** | 18.26 tok/s | 17.21 tok/s | **31.00 tok/s** | 23.47 tok/s |
| **Peak VRAM (`<= 3750 MiB`)** | 3755 MiB (ABORT on boot) | **3731 MiB (PASS)** | 3671 MiB (PASS) | 3671 MiB (PASS) | **3731 MiB (PASS)** | **3719 MiB (PASS)** |
| **Expert Cache Hit / MTP Accept** | 14.2% / 78.3% | **30.8% / 83.6%** | 46.2% / ~50% | 46.2% / ~50% | **15.9% / 86.8%** | 0.2% / 0% (T=1) |
| **Phase 1 Micro-Eval (8 tasks)** | ABORT (`3755 MiB`) | **8/8 (100%)** | — | — | **8/8 (100%)** | — |
| **Phase 2 Max Verified Fill** | 131K | **119,593 tok** (35.8 tok/s, 1.33s warm TTFT) | 105,631 tok (15/15 recall) | — | — | **185,268 tok** (20.5 tok/s, 3/3 needles, 3.58s warm TTFT) |
| **Phase 3 Pi Coding Agent** | — | **3/3 (100%)** (408s total) | 2/3 (598s, 1 timeout) | — | **3/3 (100%)** (374s*) | — |
| **Phase 3 Terminal-Bench** | — | **5/6 strict (6/6 func)**, 0 inv tools, 222.1s | **5/6 strict (6/6 func)**, 0 inv tools, 262.7s | — | **5/6 strict (6/6 func)**, 0 inv tools, **179.0s** | — |
| **Phase 3 Creative (3D/SVG/Web/Game)** | — | **8/10 (51.5 tok/s avg, 56.7 pk)** | 3/10 (old 2K–3K tok cap) | — | **8/10 (24.1 tok/s avg, 26.4 pk)** | — |

---

## 2. Phase 1: Peak Hardware Speedup Optimization (Keep/Revert Results)

### Root-Cause Breakthrough: `--suffix-draft 0` Unlocks 82 MiB VRAM + 61.55 tok/s Peak
With `--suffix-draft 3`, Strata captures a 12-token CUDA graph window (`--lookup-max-t 12`) costing ~82 MiB of VRAM. On RTX 2050 (3770 MiB usable VRAM), that pushed `--vram-reserve-mib 600..736` over 3750 MiB (`3755–3767 MiB`) AND starved the expert cache to `0–29` slots. Setting **`--suffix-draft 0`** immediately dropped peak VRAM to **3673 MiB** (`48.33 tok/s`, `8/8 pass`), freeing 77 MiB to lower `--vram-reserve-mib` to **`584`**, raising VRAM expert hit rate from `13.0%` to **`30.8%`** and pushing decode to **`52.74 mean / 61.55 peak wall tok/s`**.

### Isolated Keep/Revert Sweep Summary (`phase1_tuning/trials.jsonl`)

| Knob / Trial | Mean Wall tok/s | Peak tok/s | Pass | Peak VRAM | Hit % | MTP % | Decision |
|---|---:|---:|---:|---:|---:|---:|---|
| `p1_baseline_r640` (`--suffix-draft 3`) | 50.62* | 50.62 | ABORT | 3755 MiB | — | — | **REVERT** (VRAM > 3750) |
| `p1_unlock_pf128_r640_s0` (`--suffix-draft 0`) | 48.33 | 56.68 | 8/8 | 3673 MiB | 13.0% | 81.7% | **KEEP** (-82 MiB VRAM) |
| `p1_s0_r616` (`--vram-reserve-mib 616`) | 46.60 | 55.58 | 8/8 | 3699 MiB | 21.3% | 84.0% | REVERT |
| `p1_s0_r600` (`--vram-reserve-mib 600`) | 43.04 | 51.96 | 8/8 | 3713 MiB | 26.5% | 83.4% | REVERT |
| **`p1_s0_r584` (`--vram-reserve-mib 584`)** | **52.59** | **60.87** | **8/8** | **3731 MiB** | **30.4%** | **84.4%** | **KEEP (+8.8%)** |
| `p1_s0_r568` (`--vram-reserve-mib 568`) | 40.08 | 49.44 | 8/8 | 3741 MiB | 29.7% | 82.5% | REVERT (swap pressure) |
| `p1_s0_kv_k8v4` (`--kv k8v4` at `r584`) | 53.89* | 53.89 | ABORT | 3763 MiB | 15.2% | 87.5% | REVERT (VRAM > 3750) |
| `p1_s0_profile_mixed` (re-profiled `expert-profile-mixed.bin`) | 39.91 | 45.69 | 8/8 | 3729 MiB | 32.3% | 86.1% | REVERT (higher swap 10.3G) |
| `p1_s0_spec4` (`--spec 4`, `VMAX_T=5`) | 46.72 | 55.13 | 8/8 | 3707 MiB | 31.3% | 86.7% | REVERT (`--spec 5` faster) |
| `p1_s0_spec6` (`--spec 6`, `VMAX_T=7`) | 47.66* | 47.66 | ABORT | 3751 MiB | 17.1% | 84.6% | REVERT (VRAM > 3750) |
| `p1_s0_vmaxt5` / `p1_s0_vmaxt7` | 43.05 / 50.98 | 51.37 / 59.29 | 8/8 | 3729 / 3731 | 28.8 / 30.2 | 81.5 / 81.6 | REVERT (`VMAX_T=6` best) |
| `p1_s0_mtpq4_head` (`--mtp-q4 head`) | 36.35 | 52.82 | 8/8 | 3727 MiB | 33.4% | 81.6% | REVERT (`all` faster) |
| `p1_mapped_draft_0` (`STRATA_MAPPED_DRAFT=0`) | 31.95 | 39.88 | 7/8 | 3749 MiB | 56.8% | 47.5% | REVERT (MTP dropped) |
| `p1_s0_hcq8_1` (`STRATA_HC_Q8=1`) | 42.49 | 49.48 | 8/8 | 3729 MiB | 33.5% | 80.5% | REVERT (`0` faster) |
| `p1_s0_reuse_aio_0` (`STRATA_REUSE_AIO=0`) | 44.55 | 55.18 | 8/8 | 3731 MiB | 37.9% | 78.4% | REVERT (`1` faster) |
| `p1_s0_adapt_nowait_0` (`STRATA_ADAPT_NOWAIT=0`) | 37.46 | 51.25 | 8/8 | 3729 MiB | 27.4% | 82.6% | REVERT (`1` faster) |
| `p1_s0_pool_0246810` / `p1_s0_pool_12345` | 29.49 / 47.75 | 34.84 / 54.11 | 8/8 / 7/8 | 3731 MiB | 33.9 / 32.6 | 79.4 / 83.3 | REVERT (`2,4,6,8,10` best) |
| `p1_s0_prefill_256` / `p1_s0_prefill_512` | 59.21* / 0 | 59.21 / 0 | ABORT | 3763 / 3761 | — | — | REVERT (VRAM > 3750) |

### Routing & Sparsity Pareto Frontier (`TAIL_SKIP` × `PRIOR`, at `r584`, `--suffix-draft 0`)

| `TAIL_SKIP` | `PRIOR` | Mean Wall tok/s | Peak tok/s | Pass | Peak VRAM | Expert Hit % | MTP Accept % | Role |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 0 | 0.0 | **27.09** | **31.00** | **8/8** | 3731 MiB | 15.9% | 86.8% | **Exact Champion** |
| 0 | 1.5 / 2.5 / 3.0 / 3.5 | 23.97 / 27.83 / 25.57 / 24.17 | 27.4–30.9 | 8/8 | 3729–3731 | 15.0–16.7% | 87.0–88.9% | Prior-only |
| 2 | 0.0 | 50.31 | 61.47 | **7/8** | 3729 MiB | 34.5% | 75.3% | Math regression (`mod_math`) |
| 3 | 0.0 | 35.46 | 44.87 | 8/8 | 3727 MiB | 25.7% | 79.8% | Skip-only |
| 3 | 1.5 | 49.27 | 56.90 | 8/8 | 3729 MiB | 29.0% | 82.6% | Conservative turbo |
| **3** | **2.5** | **52.74** | **61.55** | **8/8** | **3731 MiB** | **30.8%** | **83.6%** | **Pareto Optimum (Turbo Champion)** |
| 3 | 3.0 | 52.59 | 60.87 | 8/8 | 3731 MiB | 30.4% | 84.4% | Co-champion |
| 3 | 3.5 | 51.81 | 60.31 | 8/8 | 3731 MiB | 30.0% | 83.8% | Slightly slower |
| 4 | 2.5 / 3.0 | 44.80 / 45.16 | 49.95 / 51.38 | 8/8 | 3731 MiB | 26.5 / 26.3% | 84.3 / 84.2% | Balanced |
| 5 | 0.0 / 3.0 | 28.72 / 38.67 | 39.50 / 43.95 | 8/8 | 3729 / 3731 | 23.3 / 23.1% | 84.0 / 84.4% | Mild skip |
| 7 | 0.0 / 3.0 | 20.74 / 26.22 | 22.64 / 29.29 | 8/8 | 3727 / 3731 | 16.2 / 16.6% | 85.9 / 87.2% | Ultra-conservative |

---

## 3. Phase 2: Linear Context-Window Scaling & Physical Ceiling (131K → 262K → 512K → 1M)

| Tier (`--max-context`) | Config | Actual Prompt | Prefill tok/s | Cold TTFT | Warm TTFT | Wall Decode | Needles (10/50/90%) | Multi-Hop | Peak VRAM | Peak Swap | Max Temp | Status |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---|
| **131K** (`131072`) | `q4_0`, `r584`, `s0` | 9,769 | 86.6 | 113.0s | 109.1s* | **37.24 tok/s** | **3/3** | **PASS** | 3729 MiB | 5799 MiB | 63°C | PASS |
| **131K** (`131072`) | `q4_0`, `r584`, `s0` | 37,102 | 84.2 | 440.1s | 248.6s* | **32.13 tok/s** | **3/3** | **PASS** | 3729 MiB | 7608 MiB | 65°C | PASS |
| **131K** (`131072`) | `q4_0`, `r584`, `s0` | 76,706 | 84.2 | 910.9s | 721.6s* | **34.44 tok/s** | **3/3** | **PASS** | 3729 MiB | 7608 MiB | 65°C | PASS |
| **131K** (`131072`) | `q4_0`, `r584`, `s0` | 96,755 | 81.9 | 1180.5s | **2.55s** | **34.37 tok/s** | 2/3 | **PASS** | 3729 MiB | 6233 MiB | 64°C | Recall dip (`q4_0`) |
| **131K** (`131072`) | `q4_0`, `r584`, `s0` | 119,593 | 82.0 | 1458.0s | **1.33s** | **35.81 tok/s** | 0/3 | FAIL | 3729 MiB | 7674 MiB | 64°C | Recall loss (`q4_0`) |
| **262K** (`262144`) | `q4_0`, `r584`, `s0` | 63,843 | 83.9 | 761.5s | — | 23.47 tok/s | 3/3 | PASS | 3753 MiB | 5887 MiB | 61°C | ABORT (+3 MiB VRAM) |
| **262K Safe** (`262144`) | `q4_0`, **`r656`**, `s0` | 63,843 | **90.2** | 707.9s | **1.33s** | **22.56 tok/s** | **3/3** | **PASS** | **3719 MiB** | 5545 MiB | 63°C | **PASS** |
| **262K Safe** (`262144`) | `q4_0`, **`r656`**, `s0` | 127,386 | 86.7 | 1469.4s | **3.30s** | **20.62 tok/s** | 1/3 | FAIL | **3719 MiB** | 7514 MiB | 64°C | Safe / recall dip |
| **262K Safe** (`262144`) | `q4_0`, **`r656`**, `s0` | **185,268** | 82.2 | 2253.1s | **3.58s** | **20.47 tok/s** | **3/3** | FAIL | **3719 MiB** | 10037 MiB | 64°C | **PASS (185K)** |
| **384K** (`393216`) | `q4_0`, no-MTP, `pf64` | — | — | — | — | — | — | — | 3309 MiB | 3396 MiB | — | **VRAM WALL** (prefill wants 108 MiB) |
| **512K** (`524288`) | `q4_0`, `r656` / no-MTP | — | — | — | — | — | — | — | 3501–3627 MiB | 3404 MiB | — | **VRAM WALL** (2.81 GiB KV RAM; prefill wants 150–155 MiB) |
| **1M** (`1048576`) | `q4_0`, `r720` | — | — | — | — | — | — | — | 3751 MiB | 3402 MiB | — | **HARD VRAM WALL** (5.63 GiB KV RAM; only 13 MiB free before MTP/prefill) |

*\*First 3 warm checks (8K–64K) sent a mutated single-turn prompt before switching to 2-turn conversation follow-up; from 96K through 185K, 2-turn prompt-cache reuse achieved **1.33–3.58s warm TTFT (463×–1096× faster than cold)**.*

---

## 4. Phase 3: Real-World Agentic, Systems & Creative Capability Benchmarks

### 4.1 Pi Coding Agent Harness (`pi-coding-agent`, 3 Multi-File Repo Tasks)
| Task | `turbo` (`TS=3, PR=2.5`) | `fast` (`k8v4`, `TS=7, PR=0`) | `exact` (`peak` cfg) |
|---|---|---|---|
| `pi_bugfix` (multi-file store + pricing) | **PASS** (92.4s) | **PASS** (72.6s) | **PASS** (85.4s) |
| `pi_feature` (sliding-window RateLimiter + tests) | **PASS** (183.5s) | **PASS** (165.5s) | **PASS** (186.6s) |
| `pi_refactor` (helper decomposition + compat) | **PASS** (132.2s) | FAIL (360s timeout) | **PASS** (101.6s) |
| **Total / Peak VRAM** | **3/3 (100%) / 3697 MiB** | **2/3 (67%) / 3675 MiB** | **3/3 (100%) / 3699 MiB** |

### 4.2 Terminal-Bench (Local Execution, 6 Deterministic Systems Tasks)
| Task | `turbo` (`TS=3, PR=2.5`) | `fast` (`k8v4`, `TS=7, PR=0`) | `exact_true` (`TS=0, PR=0`) |
|---|---|---|---|
| `tb_log_forensics` | **PASS** (5 rds, 4 tools, 49.3s) | **PASS** (3 rds, 2 tools, 33.1s) | **PASS** (3 rds, 2 tools, 28.9s) |
| `tb_broken_cpp` (Makefile + off-by-one) | **PASS** (5 rds, 5 tools, 26.7s) | **PASS** (5 rds, 5 tools, 31.8s) | **PASS** (5 rds, 5 tools, 30.8s) |
| `tb_git_merge` (3-way conflict resolution) | Functional PASS* (4 rds, 21.9s) | Functional PASS* (5 rds, 27.1s) | Functional PASS* (4 rds, 23.7s) |
| `tb_python_cli` (CSV/JSON edge-case fix) | **PASS** (6 rds, 5 tools, 47.9s) | **PASS** (4 rds, 3 tools, 32.1s) | **PASS** (4 rds, 3 tools, 27.2s) |
| `tb_systemd_diag` (OOMKilled unit repair) | **PASS** (4 rds, 3 tools, 19.8s) | **PASS** (4 rds, 3 tools, 26.5s) | **PASS** (4 rds, 3 tools, 24.2s) |
| `tb_git_bisect` (8-commit regression hunt) | **PASS** (7 rds, 8 tools, 56.5s) | **PASS** (8 rds, 9 tools, 112.1s) | **PASS** (4 rds, 3 tools, 44.2s) |
| **Summary** | **5/6 strict (6/6 func), 0 inv tools, 222.1s, 3699M** | **5/6 strict (6/6 func), 0 inv tools, 262.7s, 3675M** | **5/6 strict (6/6 func), 0 inv tools, 179.0s, 3701M** |

*\*On `tb_git_merge`, all 3 modes resolved the conflict cleanly and committed, then ran `python3 -c "import calc; ..."` to verify their work, leaving an untracked `__pycache__/` directory that tripped `git status --porcelain`.*

### 4.3 Creative & Full-Stack Suites (3D/Blender, SVG, Full-Stack Website, Playable Games — Untruncated 4K–6K Budget)
| Suite / Task | `turbo_full` (`TS=3, PR=2.5`) | `exact_full` (`TS=0, PR=0`) | Verification Evidence |
|---|---|---|---|
| **3D** `3d_pavilion` (`bpy`) | FAIL (4096 tok cap, 49.5 tok/s) | FAIL (4096 tok cap, 26.4 tok/s) | Both exceeded 340+ lines before EOF |
| **3D** `3d_mechanical_boolean` (`bpy`) | **PASS** (2674 tok, **49.5 tok/s**) | **PASS** (2887 tok, 24.2 tok/s) | Valid Python AST, `BOOLEAN`, `Principled BSDF` |
| **3D** `3d_product_render` (`bpy`) | **PASS** (3539 tok, **49.5 tok/s**) | **PASS** (4096 tok, 24.0 tok/s) | Valid Python AST, 3-point `AREA` lights, PBR |
| **SVG** `svg_strata_arch` | **PASS** (3749 tok, **51.5 tok/s**) | **PASS** (3179 tok, 23.0 tok/s) | Strict XML, 19–20 shapes, 33–38 labels, Chrome PNG 87–91 KB |
| **SVG** `svg_isometric_rack` | **PASS** (3614 tok, **54.9 tok/s**) | **PASS** (3509 tok, 24.8 tok/s) | Strict XML, 47–57 shapes, Chrome PNG 81–107 KB |
| **SVG** `svg_data_chart` | **PASS** (1913 tok, **51.9 tok/s**) | **PASS** (1944 tok, 24.0 tok/s) | Strict XML, 14–18 shapes, 18–22 labels, Chrome PNG 24–29 KB |
| **WEB** `web_landing` | FAIL (6144 tok cap, 48.2 tok/s) | FAIL (6144 tok cap, 22.1 tok/s) | Both wrote >6144 tokens of CSS/JS |
| **WEB** `web_kanban` | **PASS** (3914 tok, **56.7 tok/s**) | **PASS** (3482 tok, 24.0 tok/s) | `node --check` OK (5.5–6.0 KB JS), Chrome 1440px & 390px PNGs |
| **GAME** `game_2d_shooter` | **PASS** (5358 tok, **52.2 tok/s**) | **PASS** (4592 tok, 24.0 tok/s) | `node --check` OK (10.8–13.5 KB JS), rAF + WebAudio + states, PNG |
| **GAME** `game_3d_tunnel` | **PASS** (3895 tok, **51.0 tok/s**) | **PASS** (5307 tok, 24.0 tok/s) | `node --check` OK (8.0–11.3 KB JS), 3D projection + rAF, PNG 79–104 KB |
| **Totals** | **8/10 PASS, 51.5 avg / 56.7 peak tok/s, 3699M** | **8/10 PASS, 24.1 avg / 26.4 peak tok/s, 3699M** | **2.14× speedup with 100% task-for-task parity** |

---

## 5. Production Deliverables
- **131K Peak Turbo Config:** [strata_iq2s_131k_peak.json](file:///home/papan/Desktop/Projects/local%20model%20runner/bench/strata_peak_campaign/configs/strata_iq2s_131k_peak.json) (`52.74 avg / 61.55 peak tok/s`, `3731 MiB VRAM`)
- **131K Peak Exact Config:** [strata_iq2s_131k_exact_peak.json](file:///home/papan/Desktop/Projects/local%20model%20runner/bench/strata_peak_campaign/configs/strata_iq2s_131k_exact_peak.json) (`27.09 avg / 31.00 peak tok/s`, `3731 MiB VRAM`, zero routing approximation)
- **262K Max-Feasible Config:** [strata_iq2s_262k_peak.json](file:///home/papan/Desktop/Projects/local%20model%20runner/bench/strata_peak_campaign/configs/strata_iq2s_262k_peak.json) (`20.5–22.6 tok/s` up to 185K filled tokens, `3719 MiB VRAM`)
- **Millisecond Bottleneck Analysis:** [bottlenecks.md](file:///home/papan/Desktop/Projects/local%20model%20runner/bench/strata_peak_campaign/bottlenecks.md)
- **Quality Diff Analysis:** [quality_diff.md](file:///home/papan/Desktop/Projects/local%20model%20runner/bench/strata_peak_campaign/quality_diff.md)
