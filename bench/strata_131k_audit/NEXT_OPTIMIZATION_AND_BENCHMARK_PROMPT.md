/goal Run a full-stack peak-speedup optimization and real-world capability benchmark campaign for Qwen4-35B-A3B (`GSQ-RCO-IQ2_S` + SSD Engram + mapped-draft MTP) on Strata in `/home/papan/Desktop/Projects/local model runner`.

HARDWARE ENVELOPE & SAFETY GUARDRAILS:
- GPU: RTX 2050 Mobile (4096 MiB VRAM, `sm_86`, PCIe 4.0 x8 = 13.4 GB/s)
- RAM/Storage: 16 GB single-channel DDR5 (~40.8 GB/s) + WD SN810 NVMe SSD
- Hard Safety Rules:
  1. Abort and revert any config or patch where `peak_vram_mib > 3750`, GPU spills to shared host memory, swap thrashing destabilizes the host, or the server OOMs/crashes.
  2. Never download model weights or external datasets without explicit approval.
  3. Keep all C++/CUDA engine changes cleanly isolated on a branch and exported under `patches/`; never leave broken builds on `main`.
  4. Write all raw logs, telemetry, generated artifacts, and reports under `bench/strata_peak_campaign/`.

CURRENT BASELINE (VERIFIED):
- `MODE=turbo PROFILE=131k ./scripts/launch_strata.sh` (`configs/strata_iq2s_131k_mtp40.json` with `--vram-reserve-mib 640`, `reasoning_budget_tokens: 1024`, `TAIL_SKIP=3`, `PRIOR=3.0`, `--spec 5`, `--kv q4_0`):
  - Tier 1: 38.42 wall tok/s (13/15 pass), Tier 2: 39.16 wall tok/s (7/10 pass, 52.96 tok/s peak, 1.12s TTFT), `peak_vram=3725 MiB`, `peak_swap=2638 MiB`.
- `MODE=fast PROFILE=131k` (`k8v4`, `TAIL_SKIP=7`, `PRIOR=0`): 17.1–17.9 tok/s, `peak_vram=3671 MiB`, 15/15 needle recall up to 105.6K tokens.
- `MODE=exact PROFILE=131k` (`k8v4`, `TAIL_SKIP=0`, `PRIOR=0`): 15.6–17.2 tok/s, `peak_vram=3671 MiB`, 8/8 Tier 3 reasoning.

---

### PHASE 1: PEAK HARDWARE SPEEDUP OPTIMIZATION (AUTONOMOUS KEEP/REVERT LOOP)
Goal: Push 131K decode from ~39 tok/s toward the hardware ceiling (45–65+ tok/s) and maximize 262K/512K/1M throughput without silent quality loss.

Test ONE isolated knob or kernel change at a time, profile with `STRATA_DECODE_TIMING=1 STRATA_VERIFY_PROFILE=1 STRATA_IO_STATS=1 STRATA_COMMIT_TIMING=1`, and KEEP only if throughput improves >= +2% (or VRAM/RAM drops at equal speed), `peak_vram_mib <= 3750`, and quality pass rate does not regress:

1. **VRAM Headroom & Expert Cache Hit Rate (Highest ROI):**
   - Sweep `--vram-reserve-mib` (600, 616, 632, 640) to maximize hot VRAM experts while staying strictly `<= 3740 MiB`.
   - Re-profile `expert-profile.bin` using a mixed coding + agentic + reasoning + web/3D calibration trace to push VRAM expert hit rate from 26–46% to 55%+.
   - Test `--kv k8v4` vs `--kv q4_0` inside `turbo` to measure freed VRAM -> extra hot experts -> net tok/s and recall impact.
2. **Speculative Decoding & MTP Tuning:**
   - Sweep `--spec` (4, 5, 6), `--suffix-draft` (2, 3, 4), `STRATA_VERIFY_MAX_T` (5, 6, 7), `--mtp-q4 all` vs `head`, and `STRATA_MAPPED_DRAFT=1` vs `0`.
   - Measure acceptance rate, average accepted tokens per round, and draft vs verify ms.
3. **Routing & Sparsity Quality/Speed Frontier:**
   - Sweep `STRATA_ROUTE_TAIL_SKIP` (0, 2, 3, 4, 5, 7) x `STRATA_ROUTE_PRIOR` (0, 1.5, 2.5, 3.0, 3.5) and plot the exact Pareto curve of wall tok/s vs executable coding & hard-reasoning pass rate.
4. **CPU Pool, DDR5 Bandwidth & NVMe I/O Overlap:**
   - Benchmark `--pool-cores`, `--host-core`, `--aux-cpus`, `STRATA_HC_Q8` (0 vs 1), `STRATA_REUSE_AIO` (1), `STRATA_ADAPT_NOWAIT` (1), and `--prefill` chunk sizes (128, 256, 512) for both prefill tok/s and decode wall tok/s.
   - Capture per-round millisecond breakdown (`wait for rings`, `CPU pool gate/up/down`, `dispatch/jobs`, `PCIe experts`, `RAM/NVMe blob reads`, `adaptive tier swaps`, `MTP drafting`, `KV attention`) and identify any C++/CUDA kernel or scheduling bottlenecks worth patching.

---

### PHASE 2: LINEAR CONTEXT-WINDOW SCALING & HIGH-VOLUME STRESS MATRIX (131K -> 262K -> 512K -> 1M)
Because KV memory, attention compute, and prefill time scale with context length, systematically test four context tiers with high-volume real-world prompts (concatenated multi-file repositories, large logs, and specification bundles):

- **131K (`--max-context 131072`)**: test filled lengths 8K, 32K, 64K, 96K, 120K+
- **262K (`--max-context 262144`)**: test filled lengths 64K, 128K, 192K, 240K+
- **512K (`--max-context 524288`)**: test filled lengths 128K, 256K, 384K, 480K+
- **1M (`--max-context 1048576`)**: test filled lengths 256K, 512K, 768K, 960K+

At each context tier and fill level:
- Plant 3 distinct needles (10%, 50%, 90% depth) + 1 multi-hop cross-file coding question requiring synthesizing facts from two distant files.
- Measure: prefill tok/s, TTFT, cold vs prompt-cache-warm TTFT, decode wall tok/s, engine tok/s, MTP accept rate, expert cache hit %, KV RAM/VRAM footprint, peak VRAM MiB, peak RSS MiB, peak swap MiB, GPU temp/clock, and exact recall (`3/3` + multi-hop pass).
- If 512K or 1M hits physical VRAM/RAM/swap limits on 4 GB VRAM + 16 GB RAM, do NOT hang the host: stop cleanly, record the exact token ceiling and memory breakdown, and test whether `--kv k8v4`, smaller `--kv-resident`, or streaming KV offload extends the feasible limit.

---

### PHASE 3: REAL-WORLD AGENTIC, CREATIVE & SYSTEMS BENCHMARKS
Evaluate the winning `turbo` config vs `fast` and `exact` on end-to-end tasks where every artifact is actually executed, compiled, rendered, or tested:

1. **Pi Coding Agent Harness (`scripts/run_pi_qwen4.sh` / `pi-coding-agent`):**
   - Run multi-round agentic coding tasks (bugfix in a multi-file repo, feature addition + unit tests, refactoring with test-driven verification) through the Pi harness.
   - Measure: task completion rate, tool-call validity (malformed JSON / wrong path rate), rounds to pass, prompt-cache hit rate across turns, compaction stability at ~80% context, and total wall time.
2. **Terminal-Bench (Local Execution on This Machine):**
   - Run a representative suite of Terminal-Bench / systems-engineering tasks locally in isolated temp directories or containers (bash pipelines, broken build repair, git bisect/merge conflict resolution, log forensics, Python/C++ CLI debugging, systemd/process/network diagnostics).
   - Grade strictly with deterministic automated test scripts; record pass@1, command accuracy, self-correction behavior, and wall latency.
3. **3D Generation & Blender MCP:**
   - Test both standalone Blender Python (`bpy`) script generation and live Blender MCP tool-calling workflows (if Blender/Blender MCP is installed; otherwise execute headless `blender --background --python` or validate mesh/scene geometry via Python).
   - Tasks: procedural architectural scene, articulated mechanical part with boolean ops + PBR materials, and lit product-render scene.
   - Verify: zero Python/bpy errors, valid non-empty meshes (vertex/face counts, bounding boxes), successful headless render output, and visual/structural sanity.
4. **SVG Generation:**
   - Generate complex standalone SVGs: (a) technical system architecture diagram of the Strata engine, (b) detailed isometric illustration, (c) responsive data chart with labels and legends.
   - Verify: strict XML parsing, valid SVG viewBox/coordinates, zero clipped/overlapping text heuristics, and headless rasterization (`rsvg-convert` / Chromium) check.
5. **Full-Stack Website Generation:**
   - Generate a complete responsive multi-section product website + an interactive client-side web app (e.g., Kanban board or real-time telemetry dashboard with filtering, persistence, and dark/light theme).
   - Verify: clean HTML/CSS/JS syntax, headless browser render check (zero console/runtime errors, non-empty DOM, responsive layout at desktop 1440px and mobile 390px viewports).
6. **Playable Game Generation:**
   - Generate 2 complete, playable games: (a) single-file HTML5 Canvas 2D arcade game (e.g., physics platformer or space shooter with particles, audio synth, score, pause, restart), and (b) 3D WebGL/Three.js or Python Pygame mini-game.
   - Verify: syntax/compile check, headless launch with zero runtime exceptions, active animation/game-loop tick, and state transitions (start -> play -> game over -> restart).

---

### FINAL DELIVERABLES (UNDER `bench/strata_peak_campaign/`)
1. `REPORT.md`: Master scorecard comparing baseline vs optimized `turbo`, `fast`, and `exact` across all optimization sweeps, all 4 context tiers (131K/262K/512K/1M), and all 6 real-world benchmark suites (Pi harness, Terminal-Bench, 3D/Blender MCP, SVG, Website, Game).
2. `bottlenecks.md`: Exact millisecond breakdown at 1K, 32K, 131K, 262K, 512K, and 1M context, showing where every millisecond goes.
3. `quality_diff.md`: Every single case where aggressive routing/speculation (`turbo`) degraded code, tool calls, 3D/SVG/web/game output, or reasoning compared to `exact`.
4. `configs/` & `patches/`: Verified production configs for 131K, 262K, and max-feasible long context, plus any clean keep-verified engine patches and raw JSONL/CSV telemetry logs.
