#!/usr/bin/env python3
"""Round 2 Avalon extreme-speed sweep:
- Borrow-compute (+220 extra GPU expert slots at 64K -> ~1,060 GPU slots!)
- Our custom GGML_CUDA_MOE_CACHE_PRELOAD_KV=1 patch (preloads ALL ~1,060 slots at startup!)
- Hosted CPU thread topology (5 pinned vs 6/8 unpinned SMT)
- Tail skip 0/7/6 + MTP K=5 + LLAMA_MTP_TOP_K=1024 + cpu-overlap=0 + dedicated MMV + pregate=6
- FULL 131,072 context with contiguous blk.0..2 CPU prefix (splits=2, FULL CUDA GRAPHS!)
"""
from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SERVER = ROOT / "engine/avalon/build/bin/llama-server"
MODEL = ROOT / "models/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf"
MTP = ROOT / "models/qwen4-iq2s-mtp-blk40-shared.gguf"
VOCAB = ROOT / "engine/avalon/data/draft-vocab/en.bin"
PROFILE = ROOT / "models/moe-cache-ranking.bin"
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

CODE_PROMPT = (
    "Write a concise, bug-free Python 3 class `LRUCache` implementing O(1) "
    "`get(key)` and `put(key, value)` using a doubly linked list and dict, "
    "plus a 4-line self-test asserting eviction order."
)

REASON_PROMPT = (
    "Solve step by step in <=10 lines: A server handles 3.6 tokens per verify step "
    "at 95 ms/step with 80% VRAM expert hits. If we raise hits to 88% cutting step time "
    "by 18 ms and raise verify length to 4.1, what is the new tok/s and speedup factor? "
    "Give the final number to 2 decimal places."
)


def wait_health(port: int, proc: subprocess.Popen, timeout_s: int = 45) -> bool:
    url = f"http://127.0.0.1:{port}/health"
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        if proc.poll() is not None:
            return False
        try:
            with OPENER.open(url, timeout=2) as r:
                if b'"ok"' in r.read():
                    return True
        except Exception:
            pass
        time.sleep(0.5)
    return False


def query(port: int, prompt: str, max_tokens: int = 256) -> dict:
    body = json.dumps({
        "model": "qwen4-35b-a3b",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "seed": 42,
        "cache_prompt": False,
        "chat_template_kwargs": {"enable_thinking": False, "reasoning_effort": "off"},
    }).encode()
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with OPENER.open(req, timeout=120) as r:
        data = json.loads(r.read().decode())
    dt = time.perf_counter() - t0
    tim = data.get("timings", {})
    txt = data["choices"][0]["message"].get("content", "")
    dn = tim.get("draft_n", 0) or 0
    da = tim.get("draft_n_accepted", 0) or 0
    return {
        "wall_s": round(dt, 2),
        "pp": round(tim.get("prompt_per_second", 0.0), 1),
        "tg": round(tim.get("predicted_per_second", 0.0), 2),
        "n_gen": tim.get("predicted_n", 0),
        "draft_acc": round(da / dn, 3) if dn else 0.0,
        "text": txt,
    }


def vram_used_mib() -> int:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True, timeout=5,
        ).strip()
        return int(out.splitlines()[0])
    except Exception:
        return -1


def run_config(name: str, cfg: dict, port: int = 8081) -> dict:
    log_path = ROOT / f"bench/r2_{name}.log"
    env = os.environ.copy()
    cuda_lib = f"{ROOT}/.cuda-toolkit/cuda_root/lib64:{ROOT}/.cuda-toolkit/gcc14/usr/lib/x86_64-linux-gnu"
    env["LD_LIBRARY_PATH"] = f"{cuda_lib}:{env.get('LD_LIBRARY_PATH', '')}"
    env["NO_PROXY"] = "127.0.0.1,localhost"
    env["no_proxy"] = "127.0.0.1,localhost"

    base_env = {
        "GGML_MOE_CACHE_BAND_MB": str(cfg.get("band_mb", 16)),
        "GGML_SCHED_BORROW_COMPUTE": str(cfg.get("borrow", 1)),
        "GGML_CUDA_MOE_ARENA_MB": "0",
        "GGML_CUDA_MOE_PIN": "0",
        "GGML_CUDA_MOE_CACHE_MODE": "on",
        "GGML_CUDA_MOE_CACHE_MIN_EXPERT_KB": "128",
        "GGML_CUDA_MOE_CACHE_RESERVE_MB": str(cfg.get("reserve_mb", 250)),
        "GGML_CUDA_MOE_CACHE_PRELOAD": str(PROFILE),
        "GGML_CUDA_MOE_CACHE_PRELOAD_KV": "1",
        "GGML_CUDA_MOE_CACHE_PRELOAD_FREE": "0",
        "GGML_CUDA_MOE_TAIL_SKIP": str(cfg.get("tail_skip", 0)),
        "GGML_CUDA_MOE_HOSTED_THREADS": str(cfg.get("hosted_threads", 5)),
    }
    for k, v in cfg.get("extra_env", {}).items():
        base_env[k] = str(v)
    for k, v in base_env.items():
        env[k] = v

    ot = cfg.get("ot", r"token_embd\.weight=CPU,blk\.\d+\.ffn_(gate|up|down|gate_up)_exps\.weight=CPU")
    prefix = ["taskset", "-c", "0,2,4,6,8,10"] if cfg.get("pin_pcores", True) else []
    cmd = prefix + [
        str(SERVER),
        "-m", str(MODEL),
        "--alias", "qwen4-35b-a3b",
        "--host", "127.0.0.1",
        "--port", str(port),
        "--jinja",
        "--parallel", "1",
        "-fit", "off",
        "-ngl", "99",
        "-bs",
        "-t", str(cfg.get("threads", 4)),
        "-tb", "6",
        "-c", str(cfg.get("ctx", 65536)),
        "-b", "2048",
        "-ub", str(cfg.get("ub", 512)),
        "-fa", "on",
        "-ctk", "q8_0",
        "-ctv", "q4_0",
        "-ot", ot,
        "--moe-cache-cpu-overlap", str(cfg.get("cpu_overlap", "0")),
        "--spec-type", "ngram-simple,draft-mtp",
        "--spec-draft-n-max", str(cfg.get("draft_max", 4)),
        "--spec-draft-backend-sampling",
        "-ubd", "32",
        "-ctkd", "q8_0",
        "-ctvd", "q4_0",
        "-md", str(MTP),
        "--spec-draft-vocab", str(VOCAB),
        "-cmoed",
        "--ctx-checkpoints", "4",
        "--cache-ram", "512",
        "-lv", "4",
    ]
    log_f = log_path.open("w")
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, env=env)
    res = {"name": name, "ok": False}
    try:
        if not wait_health(port, proc):
            res["error"] = "failed_to_start"
            return res
        r1 = query(port, CODE_PROMPT, 256)
        r2 = query(port, CODE_PROMPT, 256)
        r3 = query(port, REASON_PROMPT, 192)
        vram = vram_used_mib()
        code_ok = ("LRUCache" in r2["text"]) and ("def get" in r2["text"]) and ("def put" in r2["text"])
        math_ok = any(s in r3["text"] for s in ("53.2", "53.3", "53.25", "1.4"))
        res.update({
            "ok": True,
            "cold_tg": r1["tg"],
            "warm_tg": r2["tg"],
            "reason_tg": r3["tg"],
            "pp": r2["pp"],
            "draft_acc": r2["draft_acc"],
            "vram_mib": vram,
            "code_ok": code_ok,
            "math_ok": math_ok,
        })
    except Exception as e:
        res["error"] = str(e)
    finally:
        if proc.poll() is None:
            proc.send_signal(signal.SIGTERM)
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        log_f.close()

    txt = log_path.read_text(errors="replace")
    m = re.search(r"hits=(\d+)/(\d+) \(([\d.]+)%\) used=(\d+)/(\d+).*?evictions=(\d+)", txt)
    if m:
        res["hit_pct"] = float(m.group(3))
        res["slots"] = f"{m.group(4)}/{m.group(5)}"
        res["evictions"] = int(m.group(6))
    mp = re.search(r"preload: (\d+) experts", txt)
    if mp:
        res["preloaded"] = int(mp.group(1))
    ms = re.search(r"splits = (\d+) / (\d+)", txt)
    if ms:
        res["tg_splits"] = int(ms.group(2))
    return res


def main() -> None:
    configs = [
        ("01_borrow_preloadkv_t5", {
            "hosted_threads": 5, "pin_pcores": True, "draft_max": 4, "tail_skip": 0, "reserve_mb": 250,
        }),
        ("02_borrow_h6_noset", {
            "hosted_threads": 6, "pin_pcores": False, "draft_max": 4, "tail_skip": 0, "reserve_mb": 250,
        }),
        ("03_borrow_h8_noset", {
            "hosted_threads": 8, "pin_pcores": False, "draft_max": 4, "tail_skip": 0, "reserve_mb": 250,
        }),
        ("04_tail7_k5_borrow_h6", {
            "hosted_threads": 6, "pin_pcores": False, "draft_max": 5, "tail_skip": 7, "reserve_mb": 250,
            "extra_env": {"LLAMA_MTP_TOP_K": "1024"},
        }),
        ("05_tail6_k5_borrow_h6", {
            "hosted_threads": 6, "pin_pcores": False, "draft_max": 5, "tail_skip": 6, "reserve_mb": 250,
            "extra_env": {"LLAMA_MTP_TOP_K": "1024"},
        }),
        ("06_tail6_k5_dedmmv_h6", {
            "hosted_threads": 6, "pin_pcores": False, "draft_max": 5, "tail_skip": 6, "reserve_mb": 250,
            "extra_env": {
                "LLAMA_MTP_TOP_K": "1024",
                "GGML_CUDA_MOE_CACHE_DEDICATED_MMV": "1",
                "GGML_CUDA_MOE_CACHE_DOWN_DEDICATED_MMV": "1",
            },
        }),
        ("07_tail6_k5_pregate6_h6", {
            "hosted_threads": 6, "pin_pcores": False, "draft_max": 5, "tail_skip": 6, "reserve_mb": 250,
            "extra_env": {
                "LLAMA_MTP_TOP_K": "1024",
                "GGML_CUDA_MOE_PREGATE": "6",
            },
        }),
        ("08_131k_prefix012_split2", {
            "ctx": 131072, "ub": 128, "band_mb": 14, "reserve_mb": 145,
            "hosted_threads": 6, "pin_pcores": False, "draft_max": 5, "tail_skip": 7,
            "ot": r"token_embd\.weight=CPU,blk\.[012]\..*=CPU,blk\.\d+\.ffn_(gate|up|down|gate_up)_exps\.weight=CPU",
            "extra_env": {
                "GGML_CUDA_IDX_K_TYPE": "q4_0",
                "LLAMA_MTP_TOP_K": "1024",
            },
        }),
    ]
    out_path = ROOT / "bench/sweep_avalon_r2.jsonl"
    if out_path.exists():
        out_path.unlink()
    print(f"{'Config':26s} | {'Cold':>6s} | {'Warm':>6s} | {'Reas':>6s} | {'Draft':>5s} | {'Hit%':>5s} | {'Pre':>4s} | {'Slots':>9s} | {'Spl':>3s} | {'VRAM':>4s} | OK")
    print("-" * 116)
    for name, cfg in configs:
        r = run_config(name, cfg)
        with out_path.open("a") as f:
            f.write(json.dumps(r) + "\n")
        if r["ok"]:
            print(
                f"{name:26s} | {r['cold_tg']:6.2f} | {r['warm_tg']:6.2f} | {r['reason_tg']:6.2f} | "
                f"{r['draft_acc']:5.3f} | {r.get('hit_pct',0):5.1f} | {r.get('preloaded',0):4d} | "
                f"{r.get('slots','-'):>9s} | {r.get('tg_splits',-1):3d} | {r['vram_mib']:4d} | C={int(r['code_ok'])} M={int(r['math_ok'])}",
                flush=True,
            )
        else:
            print(f"{name:26s} | FAILED: {r.get('error')}", flush=True)


if __name__ == "__main__":
    main()
