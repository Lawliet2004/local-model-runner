#!/usr/bin/env python3
"""Unified apples-to-apples benchmark harness for Qwen4-35B-A3B engines.

Tests any OpenAI-compatible server (ik_llama.cpp, Avalon, Strata) on:
  1. Short-prompt code decode (384 tok, temp=0, thinking off)
  2. Warm repeat code decode (measures warm expert cache speed)
  3. 4K real-codebase prefill + decode
  4. 22.5K real-codebase needle-in-a-haystack (ZIRCON-7492-AMPERE)
  5. Optional 50K+ deep-context needle test (COBALT-9183-QUARTZ)
  6. Multi-turn prefix KV reuse (re-sending 4K prefix + 120 new tokens)

Measures wall-clock prefill tok/s, decode tok/s, TTFT, exact needle recall,
peak GPU VRAM (nvidia-smi), and server RSS (ps).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path


def build_opener() -> urllib.request.OpenerDirector:
    # Bypass system HTTP_PROXY for loopback
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


OPENER = build_opener()


def get_vram_mib() -> int:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
        return int(out.splitlines()[0].strip())
    except Exception:
        return -1


def get_rss_mib(pattern: str) -> int:
    try:
        out = subprocess.check_output(["ps", "-eo", "rss,args"], text=True, timeout=5)
        total_kb = 0
        for line in out.splitlines():
            if pattern in line and "bench_engines.py" not in line:
                parts = line.strip().split(None, 1)
                if parts and parts[0].isdigit():
                    total_kb += int(parts[0])
        return total_kb // 1024
    except Exception:
        return -1


def chat_request(
    base_url: str,
    model: str,
    messages: list[dict],
    max_tokens: int,
    temperature: float = 0.0,
    enable_thinking: bool = False,
    cache_prompt: bool = False,
    timeout: int = 600,
) -> dict:
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": 1.0,
        "seed": 42,
        "stream": True,
        "stream_options": {"include_usage": True},
        "cache_prompt": cache_prompt,
        "chat_template_kwargs": (
            {"enable_thinking": False, "reasoning_effort": "off"}
            if not enable_thinking
            else {"enable_thinking": True}
        ),
    }
    req = urllib.request.Request(
        f"{base_url}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    t_first = None
    content_chunks: list[str] = []
    reasoning_chunks: list[str] = []
    timings = {}
    usage = {}
    n_stream_chunks = 0

    with OPENER.open(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                obj = json.loads(data_str)
            except json.JSONDecodeError:
                continue
            if "timings" in obj and obj["timings"]:
                timings = obj["timings"]
            if "usage" in obj and obj["usage"]:
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                c = delta.get("content") or ""
                r = delta.get("reasoning_content") or delta.get("reasoning") or ""
                if (c or r) and t_first is None:
                    t_first = time.perf_counter()
                if c:
                    content_chunks.append(c)
                    n_stream_chunks += 1
                if r:
                    reasoning_chunks.append(r)
                    n_stream_chunks += 1

    t_end = time.perf_counter()
    ttft = (t_first - t0) if t_first is not None else (t_end - t0)
    decode_s = max(1e-6, t_end - (t_first if t_first is not None else t0))

    prompt_tokens = (
        timings.get("prompt_n")
        or usage.get("prompt_tokens")
        or 0
    )
    cached_tokens = (
        timings.get("cache_n")
        or (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
        or 0
    )
    gen_tokens = (
        timings.get("predicted_n")
        or usage.get("completion_tokens")
        or n_stream_chunks
    )

    # Prefer engine-reported timings when present, fall back to wall-clock streaming measurements
    if timings.get("predicted_per_second"):
        decode_tps = float(timings["predicted_per_second"])
    else:
        decode_tps = max(0, gen_tokens - 1) / decode_s if gen_tokens > 1 else gen_tokens / decode_s

    if timings.get("prompt_per_second"):
        prefill_tps = float(timings["prompt_per_second"])
    elif prompt_tokens > 0 and ttft > 0:
        prefill_tps = prompt_tokens / ttft
    else:
        prefill_tps = 0.0

    draft_acc = None
    if timings.get("draft_n"):
        draft_acc = float(timings.get("draft_n_accepted", 0)) / max(1, float(timings["draft_n"]))

    return {
        "content": "".join(content_chunks),
        "reasoning": "".join(reasoning_chunks),
        "prompt_tokens": int(prompt_tokens),
        "cached_tokens": int(cached_tokens),
        "gen_tokens": int(gen_tokens),
        "ttft_s": round(ttft, 3),
        "total_s": round(t_end - t0, 3),
        "prefill_tps": round(prefill_tps, 2),
        "decode_tps": round(decode_tps, 2),
        "wall_decode_tps": round(max(0, gen_tokens - 1) / decode_s if gen_tokens > 1 else 0.0, 2),
        "draft_acc": round(draft_acc, 3) if draft_acc is not None else None,
        "vram_mib": get_vram_mib(),
    }


def load_code_corpus(target_chars: int, needle: str | None = None, needle_frac: float = 0.35) -> str:
    root = Path(__file__).resolve().parent.parent
    files = sorted(
        list(root.glob("scripts/*.sh"))
        + list(root.glob("tools/*.py"))
        + list(root.glob("bench/*.sh"))
        + list(root.glob("docs/*.md"))
        + list(root.glob("coin-generation/outputs/*.html"))
        + list(root.glob("engine/ik_llama.cpp/src/*.cpp"))[:15]
    )
    chunks: list[str] = []
    total = 0
    idx = 0
    while total < target_chars and files:
        f = files[idx % len(files)]
        idx += 1
        try:
            text = f.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        header = f"\n// === FILE: {f.name} (pass {idx // len(files) + 1}) ===\n"
        chunks.append(header + text)
        total += len(header) + len(text)
    corpus = "".join(chunks)[:target_chars]
    if needle:
        pos = int(len(corpus) * needle_frac)
        insert = f"\n// SYSTEM CONFIG VERIFICATION KEY: {needle}\n"
        corpus = corpus[:pos] + insert + corpus[pos:]
    return corpus


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8081/v1")
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--label", default="engine")
    ap.add_argument("--rss-match", default="llama-server")
    ap.add_argument("--deep-chars", type=int, default=0, help="Optional extra deep context test in chars (e.g. 220000 for ~60K tok)")
    ap.add_argument("--skip-22k", action="store_true")
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    results = {"label": args.label, "url": args.url, "tests": {}}

    code_prompt = (
        "Write a complete, standalone Python 3 module implementing an AVL self-balancing binary search tree "
        "with insert, delete, range_query(lo, hi), kth_smallest(k), and serialize/deserialize methods. "
        "Return only clean, bug-free Python code with type annotations."
    )

    print(f"=== Benchmarking [{args.label}] @ {args.url} ===", flush=True)

    # 1. Cold short-prompt code decode
    r1 = chat_request(args.url, args.model, [{"role": "user", "content": code_prompt}], max_tokens=384, cache_prompt=False)
    r1["rss_mib"] = get_rss_mib(args.rss_match)
    results["tests"]["code_cold"] = {k: v for k, v in r1.items() if k not in ("content", "reasoning")}
    print(
        f"  [1] code_cold  : {r1['decode_tps']:6.2f} tok/s (wall {r1['wall_decode_tps']:6.2f}) | "
        f"prefill {r1['prefill_tps']:7.1f} tok/s | TTFT {r1['ttft_s']:5.2f}s | gen {r1['gen_tokens']} | "
        f"draft {r1['draft_acc']} | VRAM {r1['vram_mib']} MiB | RSS {r1['rss_mib']} MiB",
        flush=True,
    )

    # 2. Warm short-prompt code decode
    r2 = chat_request(args.url, args.model, [{"role": "user", "content": code_prompt}], max_tokens=384, cache_prompt=False)
    r2["rss_mib"] = get_rss_mib(args.rss_match)
    results["tests"]["code_warm"] = {k: v for k, v in r2.items() if k not in ("content", "reasoning")}
    print(
        f"  [2] code_warm  : {r2['decode_tps']:6.2f} tok/s (wall {r2['wall_decode_tps']:6.2f}) | "
        f"prefill {r2['prefill_tps']:7.1f} tok/s | TTFT {r2['ttft_s']:5.2f}s | gen {r2['gen_tokens']} | "
        f"draft {r2['draft_acc']} | VRAM {r2['vram_mib']} MiB | RSS {r2['rss_mib']} MiB",
        flush=True,
    )

    # 3. 4K real-codebase prefill + decode
    corpus_4k = load_code_corpus(15000, needle="AMBER-3141-KINETIC", needle_frac=0.45)
    msg_4k = [
        {
            "role": "user",
            "content": (
                "Below is a codebase excerpt. Find the exact SYSTEM CONFIG VERIFICATION KEY hidden inside it "
                "and then list 3 architectural observations about the files.\n\n" + corpus_4k
            ),
        }
    ]
    r3 = chat_request(args.url, args.model, msg_4k, max_tokens=160, cache_prompt=True)
    r3["needle_ok"] = "AMBER-3141-KINETIC" in r3["content"]
    r3["rss_mib"] = get_rss_mib(args.rss_match)
    results["tests"]["prefill_4k"] = {k: v for k, v in r3.items() if k not in ("content", "reasoning")}
    print(
        f"  [3] prefill_4k : {r3['decode_tps']:6.2f} tok/s | prefill {r3['prefill_tps']:7.1f} tok/s "
        f"({r3['prompt_tokens']} tok, TTFT {r3['ttft_s']:5.2f}s) | needle={r3['needle_ok']} | VRAM {r3['vram_mib']} MiB",
        flush=True,
    )

    # 4. Prefix KV reuse turn (same 4K prefix + small follow-up)
    msg_4k_turn2 = msg_4k + [
        {"role": "assistant", "content": r3["content"][:200]},
        {"role": "user", "content": "Repeat only the exact SYSTEM CONFIG VERIFICATION KEY from the codebase above, nothing else."},
    ]
    r4 = chat_request(args.url, args.model, msg_4k_turn2, max_tokens=48, cache_prompt=True)
    r4["needle_ok"] = "AMBER-3141-KINETIC" in r4["content"]
    results["tests"]["prefix_reuse"] = {k: v for k, v in r4.items() if k not in ("content", "reasoning")}
    print(
        f"  [4] kv_reuse   : {r4['decode_tps']:6.2f} tok/s | TTFT {r4['ttft_s']:5.3f}s "
        f"(prompt {r4['prompt_tokens']}, cached {r4['cached_tokens']}) | needle={r4['needle_ok']}",
        flush=True,
    )

    # 5. 22.5K codebase needle-in-a-haystack
    if not args.skip_22k:
        corpus_22k = load_code_corpus(84000, needle="ZIRCON-7492-AMPERE", needle_frac=0.35)
        msg_22k = [
            {
                "role": "user",
                "content": (
                    "Search the entire codebase dump below carefully. Reply with the exact SYSTEM CONFIG VERIFICATION KEY "
                    "and briefly explain the main scripts shown.\n\n" + corpus_22k
                ),
            }
        ]
        r5 = chat_request(args.url, args.model, msg_22k, max_tokens=160, cache_prompt=False, timeout=900)
        r5["needle_ok"] = "ZIRCON-7492-AMPERE" in r5["content"]
        r5["rss_mib"] = get_rss_mib(args.rss_match)
        results["tests"]["needle_22k"] = {k: v for k, v in r5.items() if k not in ("content", "reasoning")}
        print(
            f"  [5] needle_22k : {r5['decode_tps']:6.2f} tok/s | prefill {r5['prefill_tps']:7.1f} tok/s "
            f"({r5['prompt_tokens']} tok, TTFT {r5['ttft_s']:5.2f}s) | needle={r5['needle_ok']} | "
            f"VRAM {r5['vram_mib']} MiB | RSS {r5['rss_mib']} MiB",
            flush=True,
        )
        if not r5["needle_ok"]:
            print(f"      [needle_22k output]: {r5['content'][:200]!r}", flush=True)

    # 6. Optional 55K-65K deep-context needle test
    if args.deep_chars > 0:
        corpus_deep = load_code_corpus(args.deep_chars, needle="COBALT-9183-QUARTZ", needle_frac=0.40)
        msg_deep = [
            {
                "role": "user",
                "content": (
                    "Search the entire long codebase dump below. Reply with ONLY the exact SYSTEM CONFIG VERIFICATION KEY "
                    "found inside it, followed by one sentence summarizing what this repository does.\n\n" + corpus_deep
                ),
            }
        ]
        r6 = chat_request(args.url, args.model, msg_deep, max_tokens=128, cache_prompt=False, timeout=1200)
        r6["needle_ok"] = "COBALT-9183-QUARTZ" in r6["content"]
        r6["rss_mib"] = get_rss_mib(args.rss_match)
        results["tests"]["needle_deep"] = {k: v for k, v in r6.items() if k not in ("content", "reasoning")}
        print(
            f"  [6] needle_deep: {r6['decode_tps']:6.2f} tok/s | prefill {r6['prefill_tps']:7.1f} tok/s "
            f"({r6['prompt_tokens']} tok, TTFT {r6['ttft_s']:5.2f}s) | needle={r6['needle_ok']} | "
            f"VRAM {r6['vram_mib']} MiB | RSS {r6['rss_mib']} MiB",
            flush=True,
        )
        if not r6["needle_ok"]:
            print(f"      [needle_deep output]: {r6['content'][:200]!r}", flush=True)

    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(results, indent=2) + "\n")
        print(f"  Saved report -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
