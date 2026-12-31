# Local MoE Model Runner (4 GB VRAM / 16 GB RAM)

Production inference stack, C++/CUDA engine patches, benchmarks, and agent harnesses for running **35B–220B Mixture-of-Experts (MoE) LLMs** (`Qwen4-35B-A3B` and `Hy4.1-Flash-220B-A12B`) on consumer laptop hardware: **NVIDIA RTX 2050 Mobile (4 GB VRAM, `sm_86`, PCIe 4.0 x8)**, **AMD Ryzen 5 7535HS (6C/12T)**, **16 GB single-channel DDR5 (40.8 GB/s)**, and a **WD SN810 NVMe SSD**.

All speed and accuracy claims were measured under a strict **`peak_vram_mib <= 3750`** safety envelope with zero OOMs and verified via automated coding, reasoning, needle-recall, Terminal-Bench, and Pi coding agent suites.

## Headline Results (RTX 2050 4 GB VRAM)

| Engine & Profile | Model | Context | Prefill | Decode (Mean / Peak) | Peak VRAM | Best Use Case |
|---|---|---:|---:|---:|---:|---|
| **Strata `q4_lite` (`turbo`)** | `Qwen4-35B-A3B GSQ-RCO-IQ2_S` | 131K | **473–632 tok/s** | **52.74 / 61.55 tok/s** | 3,731 MiB | Fast coding, creative, Pi Agent (8/8 micro, 3/3 Pi) |
| **Strata `q4_lite` (`ssd-fast`)** | `Qwen4-35B-A3B GSQ-RCO-IQ2_S` | 131K | **473–498 tok/s** | **40.47 tok/s** | 3,699 MiB | Exact VRAM+RAM routing, skips only cold SSD misses |
| **Strata `q4_lite` (`exact`)** | `Qwen4-35B-A3B GSQ-RCO-IQ2_S` | 131K | **473–498 tok/s** | **21.1–27.1 / 31.0 tok/s** | 3,697–3,731 MiB | Default lossless 131K coding & 100% needle recall |
| **Strata `q4_lite` (`262k`)** | `Qwen4-35B-A3B GSQ-RCO-IQ2_S` | **262K** | 82–90 tok/s | 20.5–22.6 tok/s (up to 185K) | 3,719 MiB | Physical max context ceiling on 4 GB VRAM |
| **Patched Avalon (`64k`)** | `Qwen4-35B-A3B GSQ-RCO-IQ2_S` | 64K | 100–129 tok/s | **35.4 exact / 40.0–49.5 turbo** | <= 3,750 MiB | Short/medium-context decode champion (1,080 GPU experts) |
| **`ik_llama.cpp`** | `Qwen4-35B-A3B UD-IQ1_S / IQ2_S` | 8K–131K | — | 20.0 (`IQ2_S`) / 33.9 (`IQ1_S`) | 3,619 MiB | Hadamard `iq4_nl` KV fallback |
| **`chonk.cpp v2.6.0`** | `Hy4.1-Flash-220B-A12B IQ1_M` | 16K–32K | 1.65–2.22 tok/s | 3.91–4.10 tok/s | 3,719–3,755 MiB | 220B MoE + CPU BF16 vision proof-of-concept |

## Documentation

- **[docs/LEARNINGS_AND_OPTIMIZATIONS.md](docs/LEARNINGS_AND_OPTIMIZATIONS.md)** — Complete engineering record of every optimization kept and reverted, model/quantization head-to-heads, millisecond bottleneck proofs, physical VRAM/RAM/NVMe ceilings, and agent harness lessons.
- **[docs/BUILD.md](docs/BUILD.md)** — Exact build flags, base commits, toolchain setup, and patch application instructions for `Strata`, `Avalon`, and `ik_llama.cpp`.
- **[hy41-tundra-benchmark-report.md](hy41-tundra-benchmark-report.md)** — Full `Hy4.1-Flash-220B-A12B` setup, `Tundra` vs `chonk.cpp` compatibility audit, optimization sweep, and Pi Agent verdict.
- **[AGENTS.md](AGENTS.md)** — Autonomous keep/revert optimization loop, preflight checks, and hard engineering rules.

## Repository Layout

- `patches/` — Complete versioned C++/CUDA engine patches (`patches/full/` reproduces all three patched engines cleanly; `patches/01..18` preserve single-feature history; `patches/experimental/` stores predictive SSD prefetch trials).
- `configs/` — Production JSON configs for Strata 131K/262K (`exact`, `recall`, `peak`, `pi`, `compact`, `udiq2xs`), hardware profile, and `-ot` tensor maps.
- `scripts/` — Launchers (`launch_strata.sh`, `launch_avalon.sh`, `launch_qwen4.sh`, `start-hy41-chonk.sh`), `engine_patches.sh`, `preflight.py`, `probe_hw.sh`, and agent wrappers (`run_pi_qwen4.sh`, `run_qwen_code.sh`).
- `bench/` — Deterministic A/B harness (`ab_config.py`, `ab_harness.py`), 30-task coding/reasoning suite (`task_suite.py`), raw campaign reports (`strata_peak_campaign/`, `qwen4_opt_campaign/`, `strata_direct_131k/`, `compact_audit/`, `udiq2xs_audit/`, `h2h_all3/`), and `results.csv`.
- `tools/` — GGUF MTP extractor (`extract_mtp_gguf.py`), expert profilers/pruners (`profile_experts.py`, `prune_experts.py`, `strp_v2_to_v1.py`), and resumable parallel model downloaders.
- `pi-extensions/` & `tests/` — Persistent thinking mode Pi Agent extension with per-turn `reasoning_budget_tokens` and hashed KV prefix slot reuse (25/25 unit & integration tests passing).
- `coin-generation/` & `demo/` — Chrome-verified 3D/GLSL/web outputs generated locally by Qwen4-35B-A3B.

## Rebuilding From Scratch

Model weights, Engram files, and compiled `engine/` trees are intentionally gitignored. To reproduce any engine:

1. Clone the upstream engines at their pinned base commits (`strata` `3c18849`, `avalon` `9c7ae98`, `ik_llama.cpp` `6a5d03c`) under `engine/`.
2. Apply all custom patches:
   ```bash
   ./scripts/engine_patches.sh apply
   ```
3. Build with CUDA `sm_86` following [docs/BUILD.md](docs/BUILD.md).
4. Run `./scripts/preflight.py` before benchmarking to confirm the RAM tier is not starved.
