#!/usr/bin/env python3
"""
Authoritative Out-of-the-Box Speed Breakthrough Ablation Harness.
Tests each optimization lever on top of our 33.88 tok/s baseline using real HTML/SVG/code
prompts and selects the highest-throughput, zero-OOM, 100%-valid configuration.
"""

import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

os.environ["NO_PROXY"] = "127.0.0.1,localhost"
os.environ["no_proxy"] = "127.0.0.1,localhost"

ROOT = Path(__file__).resolve().parent.parent
MODEL = str(ROOT / "models/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf")
ENGRAM = str(ROOT / "models/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file")
SERVER = str(ROOT / "engine/build/bin/llama-server")
PORT = 8095

TEST_PROMPTS = [
    (
        "svg_pelican",
        "Output ONLY a compact, valid HTML5 file (`<!DOCTYPE html>` to `</html>`) with an inline SVG of a pelican riding a bicycle with spoked wheels and a scarf. Keep it under 400 tokens.",
        r"<svg",
    ),
    (
        "canvas_hex",
        "Output ONLY a compact, valid HTML5 Canvas file (`<!DOCTYPE html>` to `</html>`) showing a ball bouncing inside a spinning hexagon with gravity. Keep it under 450 tokens.",
        r"<canvas",
    ),
    (
        "math_bridge",
        "Four people must cross a bridge at night with one torch (max 2 at a time, speeds 1, 2, 5, 10 min). What is the minimum total minutes and exact crossings? Answer concisely.",
        r"\b17\b",
    ),
]

# (name, cache_mib, threads, share, spec_args, extra_ot, extra_flags)
EXPERIMENTS = [
    (
        "00_prev_winner_t4_k3_c820",
        820, 4, 0.15,
        ["--spec-type", "mtp:n_max=3,n_min=1"],
        [], [],
    ),
    (
        "01_embd_cpu_cache1080",
        1080, 4, 0.15,
        ["--spec-type", "mtp:n_max=3,n_min=1"],
        ["-ot", r"token_embd\.weight=CPU"], [],
    ),
    (
        "02_embd_cpu_cache1080_k5",
        1080, 4, 0.15,
        ["--spec-type", "mtp:n_max=5,n_min=1"],
        ["-ot", r"token_embd\.weight=CPU"], [],
    ),
    (
        "03_two_stage_ngram_mtp5",
        1080, 4, 0.15,
        ["--spec-type", "ngram-mod:n_max=16,n_min=2,ngram_size_n=8", "--spec-type", "mtp:n_max=5,n_min=1"],
        ["-ot", r"token_embd\.weight=CPU"], [],
    ),
    (
        "04_two_stage_share005",
        1080, 4, 0.05,
        ["--spec-type", "ngram-mod:n_max=16,n_min=2,ngram_size_n=8", "--spec-type", "mtp:n_max=5,n_min=1"],
        ["-ot", r"token_embd\.weight=CPU"], [],
    ),
    (
        "05_two_stage_topp088_k4",
        1080, 4, 0.05,
        ["--spec-type", "ngram-mod:n_max=16,n_min=2,ngram_size_n=8", "--spec-type", "mtp:n_max=5,n_min=1"],
        ["-ot", r"token_embd\.weight=CPU"],
        ["--moe-top-p", "0.88", "--moe-min-k", "4"],
    ),
    (
        "06_two_stage_topp082_k4_k6",
        1080, 4, 0.05,
        ["--spec-type", "ngram-mod:n_max=24,n_min=2,ngram_size_n=6", "--spec-type", "mtp:n_max=6,n_min=1"],
        ["-ot", r"token_embd\.weight=CPU"],
        ["--moe-top-p", "0.82", "--moe-min-k", "4"],
    ),
    (
        "07_two_stage_k6_exact_top8",
        1080, 4, 0.05,
        ["--spec-type", "ngram-mod:n_max=24,n_min=2,ngram_size_n=6", "--spec-type", "mtp:n_max=6,n_min=1"],
        ["-ot", r"token_embd\.weight=CPU"],
        [],
    ),
]


def vram_used():
    try:
        return int(subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True
        ).strip().splitlines()[0])
    except Exception:
        return 0


def run_exp(exp):
    name, cache, threads, share, spec_args, extra_ot, extra_flags = exp
    cmd = [
        "taskset", "-c", "0,2,4,6,8,10", SERVER,
        "-m", MODEL, "--ple-file", ENGRAM, "--defer-ple",
        "--alias", "qwen4-35b-a3b", "--host", "127.0.0.1", "--port", str(PORT),
        "--jinja", "--ctx-checkpoints", "4", "--cache-ram", "512",
        "-ngl", "99", "-t", str(threads), "-tb", str(threads),
        "-c", "8192", "-fa", "on", "-ctk", "q4_0", "-ctv", "q4_0", "-ictk", "q4_0",
        *extra_ot,
        "-ot", r"blk\.\d+\.ffn_(gate|up|down|gate_up)_exps\.weight=CPU",
        "--moe-cache-mib", str(cache), "--moe-cache-policy", "classlru",
        "--moe-cache-cpu-share", str(share),
        *spec_args,
        *extra_flags,
    ]

    log_path = ROOT / "coin-generation" / f"ablation_{name}.log"
    with open(log_path, "wb") as lf:
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)

    ready = False
    for _ in range(90):
        if proc.poll() is not None:
            break
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2) as r:
                if r.status == 200:
                    ready = True
                    break
        except Exception:
            time.sleep(0.5)

    if not ready:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()
        return {"name": name, "decode_tps": 0.0, "prompt_tps": 0.0, "vram": 9999, "ram": 0, "sanity": 0, "err": "startup_fail"}

    preds, pps, peak_vram, ok = [], [], 0, 1
    try:
        for pid, prompt, regex in TEST_PROMPTS:
            payload = json.dumps({
                "model": "qwen4-35b-a3b",
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.0,
                "seed": 42,
                "max_tokens": 384,
                "cache_prompt": False,
                "chat_template_kwargs": {"reasoning_effort": "off"},
            }).encode()
            req = urllib.request.Request(
                f"http://127.0.0.1:{PORT}/v1/chat/completions",
                data=payload, headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=180) as r:
                d = json.loads(r.read().decode())
            peak_vram = max(peak_vram, vram_used())
            t = d.get("timings", {})
            preds.append(float(t.get("predicted_per_second", 0.0)))
            pps.append(float(t.get("prompt_per_second", 0.0)))
            txt = d.get("choices", [{}])[0].get("message", {}).get("content", "")
            if not txt.strip() or not re.search(regex, txt, re.IGNORECASE):
                ok = 0
    except Exception as e:
        ok = 0
        peak_vram = 9999

    peak_ram = 0
    try:
        for line in open(f"/proc/{proc.pid}/status"):
            if line.startswith("VmHWM:"):
                peak_ram = int(line.split()[1]) // 1024
                break
    except Exception:
        pass

    proc.terminate()
    try:
        proc.wait(timeout=10)
    except Exception:
        proc.kill()

    txt_log = log_path.read_text(errors="replace")
    m_acc = re.findall(r"draft acceptance rate\s*=\s*([0-9]+(?:\.[0-9]+)?)", txt_log)
    acc = (sum(float(x) * 100 for x in m_acc) / len(m_acc)) if m_acc else 0.0
    m_hit = re.findall(r"unique_key_hit_rate=([0-9.]+)%", txt_log)
    hit = float(m_hit[0]) if m_hit else 0.0

    res = {
        "name": name,
        "decode_tps": round(sum(preds) / len(preds), 2) if preds else 0.0,
        "prompt_tps": round(sum(pps) / len(pps), 2) if pps else 0.0,
        "mtp_acc": round(acc, 1),
        "cache_hit": round(hit, 1),
        "vram": peak_vram,
        "ram": peak_ram,
        "sanity": ok,
        "config": {
            "cache_mib": cache, "threads": threads, "share": share,
            "spec_args": spec_args, "extra_ot": extra_ot, "extra_flags": extra_flags,
        },
    }
    print(
        f"[ABLATION] {name:28s} | decode={res['decode_tps']:6.2f} tok/s | pp={res['prompt_tps']:5.2f} "
        f"| acc={res['mtp_acc']:4.1f}% | hit={res['cache_hit']:4.1f}% | VRAM={res['vram']} MiB | RAM={res['ram']} MiB | ok={ok}",
        flush=True,
    )
    return res


def main():
    all_res = [run_exp(e) for e in EXPERIMENTS]
    out_json = ROOT / "coin-generation" / "ablation_results.json"
    out_json.write_text(json.dumps(all_res, indent=2) + "\n")

    valid = [r for r in all_res if r["sanity"] == 1 and r["vram"] <= 3750]
    if valid:
        champ = max(valid, key=lambda r: r["decode_tps"])
        print(f"\n=== CHAMPION: {champ['name']} -> {champ['decode_tps']} tok/s (VRAM={champ['vram']} MiB, RAM={champ['ram']} MiB) ===")
        (ROOT / "coin-generation" / "champion_config.json").write_text(json.dumps(champ, indent=2) + "\n")


if __name__ == "__main__":
    main()
