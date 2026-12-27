# AGENTS.md — Autonomous Keep/Revert Optimization Guide (Qwen4-35B-A3B)

This repository runs **Qwen4-35B-A3B (`GSQ-RCO-IQ2_S` + SSD Engram)** on an RTX 2050 Mobile (4 GB VRAM, `sm_86`, PCIe 4.0 x8 = 13.4 GB/s) + 16 GB DDR5 (single-channel, 40.8 GB/s) + WD SN810 NVMe SSD.

## Hard Rules
1. **Never download model weights or Engram files** unless explicitly authorized by the user.
2. **Never enable `searxng_*` globally** in `opencode.json`. SearXNG MCP tools remain strictly isolated to the `qwen4-local` agent.
3. **Never commit broken builds** to `main`. Keep all C++/CUDA engine patches exported cleanly in `patches/`.

## Production 3-Engine Stack
- **64K Decode Champion (`scripts/launch_avalon.sh`):** Patched `freriadoc/Avalon` (`patches/03..05`), banded 18-shape slab (`GGML_MOE_CACHE_BAND_MB=16`), compute borrowing (`GGML_SCHED_BORROW_COMPUTE=1`, `MOE_RESERVE_MB=260` + `-ub 256` yields a `294 MiB` contiguous borrow gap for 100% OOM-proof full-64K multi-turn sessions), KV-tail lending + startup preloading (`1,067–1,080` hot GPU experts = `1.00–1.02 GiB` in 4 GB VRAM), 40K FR-Spec MTP (`en.bin`). Achieves **35.4–36.1 tok/s exact (`TAIL_SKIP=0`)**, **38.6 tok/s turbo (`TAIL_SKIP=7`, KL 0.0126)**, and **40.0 tok/s warm / 49.5 tok/s peak (`TAIL_SKIP=6`, `max-speed`)**.
- **131K Full-Codebase Champion (`scripts/launch_strata.sh`):** `Niko1221/Strata` (`q4_lite`), `k8v4` streaming KV (**41 MiB VRAM for 131,072 tokens!**), `--mtp-q4 all|head`, real 40×256 Zipf `expert-profile.bin`, **122–129 tok/s 5K prefill / 115.4 tok/s 34K prefill**, **19.6–21.3 tok/s decode**, and **100% exact 34K needle recall**.
- **Fallback (`ENGINE=ik_llama`):** `ik_llama.cpp` (`54d063d`) with Hadamard `iq4_nl` KV (`low-ram` / `bench.sh`).

## Before You Benchmark
- `scripts/preflight.py` shows whether the RAM tier will be starved. Decode moves by about 2x with it, so do not record speed results while it warns.
- `scripts/engine_patches.sh export` after any engine change, then `check`. `engine/` is gitignored; `patches/full/` is the only versioned copy.
- Routing or quality changes are judged by time per solved task (`bench/task_suite.py`), not tok/s.

## Autonomous Keep/Revert Loop
When optimizing inference throughput (`predicted_per_second`) for a downloaded `MODEL_PATH` and `ENGRAM_PATH`:

1. **Establish Baseline**:
   ```bash
   ./bench/bench.sh "$MODEL_PATH" "$ENGRAM_PATH"
   ```
   Record `predicted_per_second`, `prompt_per_second`, `mtp_accept_rate`, `peak_vram_mib`, `peak_ram_mib`, and `sanity_ok` in `bench/results.csv`.

2. **Propose ONE Isolated Change**:
   - Tuning knob: `--moe-cache-mib`, `--moe-cache-cpu-share`, `--draft-max` (strictly `<= 4`), `-t`, `--moe-top-p` / `--moe-min-k`, or `-ot` hot-expert profile via `tools/profile_experts.py`.
   - Or a C++ kernel/routing change on branch `opt/experimental`.

3. **Verify & Benchmark**:
   - Compile cleanly (`cmake --build engine/build -j 6`) if C++ changed.
   - Re-run `./bench/bench.sh "$MODEL_PATH" "$ENGRAM_PATH"`.
   - Check output sanity (`sanity_ok == 1`, zero NaN/looping, perplexity delta <= +1.5% on calibration set).

4. **Keep or Revert**:
   - **KEEP** (commit with measured tok/s delta in commit message) ONLY if:
     - `bench/ab_config.py` returns `KEEP`: at least 5 interleaved pairs, a known and matching RAM tier of at least 2 GiB in every run, a gain of >= +2%, and a 95% interval above 1.0 (or VRAM/RAM drops without hurting tok/s), AND
     - `peak_vram_mib <= 3750` (zero OOM / zero spill to shared GPU memory), AND
     - `sanity_ok == 1`.
   - **REVERT** immediately (`git checkout -- .` or `git reset --hard HEAD`) if throughput regresses, OOMs, or accuracy degrades.

5. **Single-Channel DDR5 Escalation**:
   - Because `configs/hardware_profile.json` detected single-channel DDR5 (~40.8 GB/s read), if `IQ2_S` + hot-expert VRAM cache + MTP K=3/4 + adaptive top-p still falls short of 15 tok/s, run `tools/profile_experts.py` on a 10K-token coding/reasoning calibration log, then run `tools/prune_experts.py` to prune the bottom 20–25% dead experts (256 -> ~192) or switch to `UD-IQ1_S`.
