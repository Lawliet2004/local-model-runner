# AGENTS.md — Autonomous Keep/Revert Optimization Guide (Qwen4-35B-A3B)

This repository runs **Qwen4-35B-A3B** on an RTX 2050 Mobile (4 GB VRAM, `sm_86`) + 16 GB DDR5 (single-channel) + NVMe SSD.

## Hard Rules
1. **Never download model weights or Engram files** unless explicitly authorized by the user.
2. **Never enable `searxng_*` globally** in `opencode.json`. SearXNG MCP tools remain strictly isolated to the `qwen4-local` agent.
3. **Never commit broken builds** to `main`. Keep experimental C++ patches on `opt/experimental` and synced in `patches/`.

## Autonomous Keep/Revert Loop (Once Weights Are on Disk)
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
     - `predicted_per_second` improves by >= +2% (or VRAM/RAM drops without hurting tok/s), AND
     - `peak_vram_mib <= 3750` (zero OOM / zero spill to shared GPU memory), AND
     - `sanity_ok == 1`.
   - **REVERT** immediately (`git checkout -- .` or `git reset --hard HEAD`) if throughput regresses, OOMs, or accuracy degrades.

5. **Single-Channel DDR5 Escalation**:
   - Because `configs/hardware_profile.json` detected single-channel DDR5 (~40.8 GB/s read), if `IQ2_S` + hot-expert VRAM cache + MTP K=3/4 + adaptive top-p still falls short of 15 tok/s, run `tools/profile_experts.py` on a 10K-token coding/reasoning calibration log, then run `tools/prune_experts.py` to prune the bottom 20–25% dead experts (256 -> ~192) or switch to `UD-IQ1_S`.
