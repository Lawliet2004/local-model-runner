#!/usr/bin/env python3
"""
Runs all 12 hard & creative community benchmark prompts (3D Three.js, SVG, physics canvas,
GLSL shader, Game of Life, hard logic, lock-free C++20, Web Audio synth) against the
empirically crowned champion configuration in coin-generation/champion_config.json.

Saves every generated output under coin-generation/outputs/, logs per-prompt speed, VRAM,
RAM, MTP acceptance, and completeness metrics to coin-generation/results_12.csv, and builds
an interactive showcase gallery at coin-generation/outputs/index.html.
"""

import csv
import html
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
CG_DIR = ROOT / "coin-generation"
OUT_DIR = CG_DIR / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL = str(ROOT / "models/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf")
ENGRAM = str(ROOT / "models/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file")
SERVER = str(ROOT / "engine/build/bin/llama-server")
PORT = 8096


def vram_used():
    try:
        return int(subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True
        ).strip().splitlines()[0])
    except Exception:
        return 0


def ram_hwm(pid):
    try:
        for line in open(f"/proc/{pid}/status"):
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) // 1024
    except Exception:
        pass
    return 0


def main():
    champ_path = CG_DIR / "champion_config.json"
    if champ_path.exists():
        champ = json.loads(champ_path.read_text())
        cfg = champ["config"]
        champ_name = champ["name"]
    else:
        champ_name = "fallback_tuned"
        cfg = {
            "cache_mib": 1080, "threads": 4, "share": 0.05,
            "spec_args": ["--spec-type", "ngram-mod:n_max=16,n_min=2,ngram_size_n=8", "--spec-type", "mtp:n_max=5,n_min=1"],
            "extra_ot": ["-ot", r"token_embd\.weight=CPU"],
            "extra_flags": [],
        }

    prompts = json.loads((CG_DIR / "prompts_12.json").read_text())

    cmd = [
        "taskset", "-c", "0,2,4,6,8,10", SERVER,
        "-m", MODEL, "--ple-file", ENGRAM, "--defer-ple",
        "--alias", "qwen4-35b-a3b", "--host", "127.0.0.1", "--port", str(PORT),
        "--jinja", "--ctx-checkpoints", "4", "--cache-ram", "512",
        "-ngl", "99", "-t", str(cfg["threads"]), "-tb", str(cfg["threads"]),
        "-c", "8192", "-fa", "on", "-ctk", "q4_0", "-ctv", "q4_0", "-ictk", "q4_0",
        *cfg["extra_ot"],
        "-ot", r"blk\.\d+\.ffn_(gate|up|down|gate_up)_exps\.weight=CPU",
        "--moe-cache-mib", str(cfg["cache_mib"]), "--moe-cache-policy", "classlru",
        "--moe-cache-cpu-share", str(cfg["share"]),
        *cfg["spec_args"],
        *cfg["extra_flags"],
    ]

    log_path = CG_DIR / "server_12.log"
    print(f"[12-suite] Launching champion '{champ_name}' on port {PORT}...", flush=True)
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
        print("[12-suite] ERROR: Server failed to start. Check coin-generation/server_12.log", file=sys.stderr)
        sys.exit(1)

    rows = []
    try:
        for idx, item in enumerate(prompts, 1):
            is_html = item["ext"] == "html"
            sys_msg = (
                "You are an expert creative technologist and graphics engineer. "
                "Output ONLY one complete, working, self-contained HTML5 file (`<!DOCTYPE html>` to `</html>`) with zero markdown fences and zero commentary. "
                "Keep code clean and concise so it finishes completely without truncation."
                if is_html else
                "You are an expert computer scientist and systems engineer. Give a complete, rigorous, accurate solution."
            )
            payload = json.dumps({
                "model": "qwen4-35b-a3b",
                "messages": [
                    {"role": "system", "content": sys_msg},
                    {"role": "user", "content": item["prompt"]},
                ],
                "temperature": 0.4 if is_html else 0.1,
                "top_p": 0.9,
                "min_p": 0.05,
                "repeat_penalty": 1.03,
                "max_tokens": 2800 if is_html else 1200,
                "cache_prompt": False,
                "chat_template_kwargs": {"reasoning_effort": "off"},
            }).encode()

            t0 = time.time()
            req = urllib.request.Request(
                f"http://127.0.0.1:{PORT}/v1/chat/completions",
                data=payload, headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=240) as r:
                d = json.loads(r.read().decode())
            dt = time.time() - t0
            vram = vram_used()
            ram = ram_hwm(proc.pid)

            raw = d["choices"][0]["message"]["content"]
            finish = d["choices"][0].get("finish_reason", "")
            t = d.get("timings", {})
            pp_tps = round(float(t.get("prompt_per_second", 0.0)), 2)
            dec_tps = round(float(t.get("predicted_per_second", 0.0)), 2)
            pred_n = int(t.get("predicted_n", 0))
            prompt_n = int(t.get("prompt_n", 0))

            complete = True
            out_content = raw
            if is_html:
                m = re.search(r"<!DOCTYPE html>.*?</html>", raw, re.IGNORECASE | re.DOTALL)
                if m:
                    out_content = m.group(0)
                else:
                    # Strip leading/trailing fences if present
                    out_content = re.sub(r"^```(?:html)?\s*|\s*```$", "", raw.strip(), flags=re.IGNORECASE)
                    complete = ("</html>" in out_content.lower())
            else:
                complete = (finish == "stop" and len(raw.strip()) > 100)

            out_file = OUT_DIR / f"{item['id']}.{item['ext']}"
            out_file.write_text(out_content, encoding="utf-8")

            row = {
                "idx": idx,
                "id": item["id"],
                "category": item["category"],
                "title": item["title"],
                "file": out_file.name,
                "prompt_n": prompt_n,
                "prompt_tps": pp_tps,
                "predicted_n": pred_n,
                "decode_tps": dec_tps,
                "wall_s": round(dt, 1),
                "vram_mib": vram,
                "ram_mib": ram,
                "finish": finish,
                "complete": int(complete),
            }
            rows.append(row)
            print(
                f"[{idx:02d}/12] {item['id']:28s} | dec={dec_tps:6.2f} tok/s ({pred_n:4d} tok) | pp={pp_tps:6.2f} "
                f"| VRAM={vram} MiB | complete={int(complete)} ({finish})",
                flush=True,
            )
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()

    # Write results_12.csv
    csv_path = CG_DIR / "results_12.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # Build interactive HTML showcase gallery
    cards = []
    for r in rows:
        badge = "COMPLETE" if r["complete"] else "TRUNCATED"
        badge_col = "#2E7D32" if r["complete"] else "#C62828"
        cards.append(
            f'<a class="card" href="{html.escape(r["file"])}" target="_blank">'
            f'<div class="top"><span class="cat">{html.escape(r["category"])}</span>'
            f'<span class="badge" style="background:{badge_col}">{badge}</span></div>'
            f'<h3>{r["idx"]:02d}. {html.escape(r["title"])}</h3>'
            f'<div class="stats"><b>{r["decode_tps"]} tok/s</b> decode · {r["prompt_tps"]} tok/s prompt · {r["predicted_n"]} tok · {r["vram_mib"]} MiB VRAM</div>'
            f'</a>'
        )
    avg_dec = sum(r["decode_tps"] for r in rows) / len(rows)
    avg_pp = sum(r["prompt_tps"] for r in rows) / len(rows)
    comp_cnt = sum(r["complete"] for r in rows)

    gallery_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Coin-Generation — Qwen4-35B-A3B 12-Prompt Gallery</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; background: #111216; color: #eceef2; margin: 0; padding: 2.5rem 5vw; }}
  h1 {{ margin: 0 0 .5rem; font-size: 2rem; }}
  .sub {{ color: #9aa0ad; margin-bottom: 2rem; font-family: ui-monospace, monospace; font-size: .9rem; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(310px, 1fr)); gap: 1.25rem; }}
  .card {{ display: block; text-decoration: none; color: inherit; background: #1a1c23; border: 1px solid #2b2f3c; border-radius: 10px; padding: 1.25rem; transition: transform .15s, border-color .15s; }}
  .card:hover {{ transform: translateY(-2px); border-color: #d4a373; }}
  .top {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: .6rem; font-size: .75rem; font-family: ui-monospace, monospace; }}
  .cat {{ color: #d4a373; text-transform: uppercase; letter-spacing: .06em; }}
  .badge {{ color: #fff; padding: 2px 7px; border-radius: 4px; font-weight: 600; }}
  h3 {{ margin: 0 0 .65rem; font-size: 1.05rem; line-height: 1.35; }}
  .stats {{ font-size: .8rem; color: #a8b0bf; font-family: ui-monospace, monospace; }}
</style>
</head>
<body>
  <h1>Coin-Generation — Local Qwen4-35B-A3B Showcase</h1>
  <div class="sub">Champion: {html.escape(champ_name)} · Avg Decode: <b>{avg_dec:.2f} tok/s</b> · Avg Prompt: <b>{avg_pp:.2f} tok/s</b> · Complete: <b>{comp_cnt}/12</b></div>
  <div class="grid">{''.join(cards)}</div>
</body>
</html>
"""
    (OUT_DIR / "index.html").write_text(gallery_html, encoding="utf-8")
    print(f"\n[12-suite] DONE! Avg decode={avg_dec:.2f} tok/s | Avg prompt={avg_pp:.2f} tok/s | Complete={comp_cnt}/12")
    print(f"[12-suite] Gallery: {OUT_DIR / 'index.html'} | CSV: {csv_path}")


if __name__ == "__main__":
    main()
