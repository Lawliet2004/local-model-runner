# Coin-Generation: Authoritative Optimization & 12-Prompt Stress Test Plan

## Objective
Push local **Qwen4-35B-A3B (`UD-IQ1_S` + NVMe `engram-IQ4_NL`)** on RTX 2050 (4 GB VRAM, `sm_86`) + 16 GB single-channel DDR5 (40.75 GB/s) from our Phase 6 baseline (**33.88 tok/s**) toward **2×–4× throughput (65–130 tok/s)** while improving visual/code generation quality across 12 hard community prompts.

## Out-of-the-Box Optimization Levers (Ablated One-by-One)
1. **VRAM Reclamation (`-ot token_embd\.weight=CPU`)**: `token_embd` is a single 10 KB row lookup per token (~0.01 ms on CPU) yet occupies ~273 MiB of RTX 2050 VRAM. Moving it to CPU expands `--moe-cache-mib` from 820 → ~1,080 MiB (+32% more hot experts in 112 GB/s GDDR6).
2. **Deeper MTP Speculation (`n_max=5, 6`)**: Our measured MTP acceptance on code/HTML is 88–95%. Raising `n_max` from 3 → 5/6 amortizes each DDR5 expert pass across ~4–5 accepted tokens instead of ~2.7.
3. **Two-Stage Speculative Decoding (`ngram-mod` + `mtp`)**: `ik_llama.cpp` supports chained `--spec-type ngram-mod:n_max=16,n_min=2,ngram_size_n=8 --spec-type mtp:n_max=5,n_min=1`. Zero-compute N-gram lookup drafts repetitive HTML/CSS/SVG/Three.js tokens at 200+ tok/s bursts, falling back to MTP on novel tokens (100% lossless).
4. **GPU/CPU Overlap Share Tuning (`--moe-cache-cpu-share 0.05 / 0.10`)**: Shifting more expert compute onto the 112 GB/s GPU cache when cache size rises to 1,080 MiB.
5. **Adaptive Nucleus Top-P Routing (`--moe-top-p 0.88/0.82 --moe-min-k 4`)**: Cuts cold DDR5 expert traffic by 35–45% on routine tokens while preserving full top-8 on high-entropy reasoning tokens.
6. **Quality-Preserving Sampling (`--min-p 0.05 --repeat-penalty 1.02` + `--jinja` + `reasoning_effort: "off"`)**: Prevents 1.5-bit tag-closing drift and eliminates wasted `<think>` token burn on direct visual/code outputs.

## 12-Prompt Hard & Creative Test Matrix (`prompts_12.json`)
1. 3D Cherry Blossom Tree on a Mountain by a Lake (Three.js / WebGL procedural 3D)
2. 3D Interactive Low-Poly Lighthouse Island with Ocean Waves (Three.js)
3. Pelican Riding a Bicycle (famous Simon Willison / X / Reddit SVG stress test)
4. Bouncing Ball Inside a Spinning Hexagon with Gravity & Friction (famous Reddit/X physics test)
5. 3D Solar System Orrery with Orbital Trails & Speed Control (Three.js)
6. Japanese Zen Garden & Rippling Koi Pond (interactive Canvas animation)
7. Real-Time Raymarched Sunset Mountain Shader (WebGL GLSL fragment shader)
8. Isometric Floating Cyber-Botanical Architecture (multi-layer SVG)
9. Conway's Game of Life with Gosper Glider Gun & Zoom/Pan (interactive web app)
10. Hard Multi-Step Logic, Spatial & Math Reasoning (Reddit/Quora killer)
11. Lock-Free C++20 SPSC Ring Buffer with Acquire/Release Atomics (hard systems code)
12. Interactive Web Audio API Polyphonic Synthesizer with Oscilloscope (long-horizon app)
