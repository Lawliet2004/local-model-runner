#!/usr/bin/env python3
"""Run a diverse coding, WebGL/3D, SVG, systems C++, and reasoning calibration
workload against Avalon with GGML_CUDA_MOE_CACHE_PROFILE_SAVE enabled so we
capture the true Zipf expert heat distribution for Qwen4-35B-A3B GSQ-RCO-IQ2_S.
"""
from __future__ import annotations

import argparse
import json
import time
import urllib.request

OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

PROMPTS = [
    # 1. Modern interactive frontend HTML/CSS/JS
    "Build a responsive single-file HTML/CSS/JS interactive dashboard for a robotics telemetry console with live canvas sparklines, dark/light theme toggle, keyboard shortcuts, and smooth CSS transitions.",
    # 2. Three.js 3D WebGL + GLSL shader
    "Write a Three.js r128 + custom GLSL vertex/fragment shader scene of a moonlit mountain lake with animated water ripples, procedural cherry blossom petals, orbit camera, and HUD lighting controls.",
    # 3. Complex SVG architectural illustration
    "Generate a richly detailed standalone SVG illustration of an isometric Japanese teahouse beside a koi pond with layered gradients, roof tiles, lanterns, and bamboo reflections.",
    # 4. Systems C++20 / CUDA kernel optimization
    "Implement a lock-free C++20 SPSC ring buffer with cache-line padding, acquire-release memory ordering, and batch enqueue/dequeue, plus explain warp-level reduction in CUDA.",
    # 5. Python compiler / algorithms
    "Write a complete Python 3 bytecode interpreter and recursive-descent parser for a mini expression language supporting closures, tail-call optimization, and lexical scoping.",
    # 6. Multi-step math & spatial reasoning
    "Solve step by step: A hollow sphere of radius 10 cm has a cylindrical hole of height 12 cm bored straight through its center. Compute the exact remaining volume and prove why it is independent of the sphere's radius.",
    # 7. TypeScript / React / tool-use coding style
    "Write a TypeScript state machine and virtualized diff viewer component with Myers diff algorithm, syntax highlighting tokenizer, and incremental line indexing.",
    # 8. Web Audio API synthesizer & physics canvas
    "Write an HTML5 Canvas 2D rigid-body physics simulation with elastic collisions inside a rotating polygon coupled to a Web Audio API polyphonic synthesizer that triggers harmonic notes on impact.",
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8081/v1")
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--max-tokens", type=int, default=320)
    args = ap.parse_args()

    total_toks = 0
    t_all = time.perf_counter()
    for i, p in enumerate(PROMPTS, 1):
        payload = {
            "model": args.model,
            "messages": [{"role": "user", "content": p}],
            "max_tokens": args.max_tokens,
            "temperature": 0.2,
            "seed": 100 + i,
            "stream": False,
            "chat_template_kwargs": {"enable_thinking": False, "reasoning_effort": "off"},
        }
        req = urllib.request.Request(
            f"{args.url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.perf_counter()
        with OPENER.open(req, timeout=300) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        dt = time.perf_counter() - t0
        timings = data.get("timings") or {}
        usage = data.get("usage") or {}
        ntok = timings.get("predicted_n") or usage.get("completion_tokens") or 0
        tps = timings.get("predicted_per_second") or (ntok / max(dt, 1e-6))
        total_toks += int(ntok)
        print(f"  [{i}/{len(PROMPTS)}] {ntok:4d} tok @ {tps:6.2f} tok/s ({dt:5.1f}s)", flush=True)
    print(f"Calibration complete: {total_toks} generated tokens in {time.perf_counter()-t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
