#!/usr/bin/env python3
"""
Controlled A/B benchmark suite for new Strata runtime optimizations, dynamic per-request
routing gear, Qwen4 root prefix-cache fix, /slots/0 RAM-floor fix, and 262K upgrade.
Enforces hard peak_vram_mib <= 3750 safety envelope and real executable quality checks.
"""

import argparse
import copy
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))
from ab_harness import (
    BASE_URL,
    PORT,
    STRATA_PEAK_CFG,
    STRATA_PY,
    VramWatchdog,
    kill_servers,
    patch_strata_args,
    stream_chat,
    wait_health,
)

STRATA_262K_CFG = ROOT / "configs" / "strata_iq2s_262k_peak.json"
OUT_DIR = ROOT / "bench" / "qwen4_opt_campaign" / "v2_opt_sweep"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def check_lru(text: str) -> bool:
    m = re.search(r"```python\s*(.*?)```", text, re.S)
    code = m.group(1) if m else text
    harness = code + """
c = LRUCache(2)
c.put(1, 10); c.put(2, 20)
assert c.get(1) == 10
c.put(3, 30)
assert c.get(2) == -1
assert c.get(3) == 30
print("OK")
"""
    try:
        r = subprocess.run([sys.executable, "-c", harness], capture_output=True, text=True, timeout=5)
        return r.returncode == 0 and "OK" in r.stdout
    except Exception:
        return False


def check_math(text: str) -> bool:
    # (17^5 + 23^3) mod 97 = (1419857 + 12167) mod 97 = 1432024 mod 97 = 13
    return bool(re.search(r"\b13\b", text[-200:]))


def start_strata(
    cfg_path: Path,
    log_path: Path,
    extra_env: Optional[Dict[str, str]] = None,
    slot_dir: Optional[Path] = None,
    timeout_s: float = 150.0,
) -> Tuple[subprocess.Popen, Any]:
    kill_servers()
    env = os.environ.copy()
    env["NO_PROXY"] = "127.0.0.1,localhost"
    env["no_proxy"] = "127.0.0.1,localhost"
    env["PYTHONPATH"] = str(ROOT / "engine" / "strata" / "terminal")
    cuda_lib = ROOT / ".cuda-toolkit" / "cuda_root" / "lib64"
    gcc_lib = ROOT / ".cuda-toolkit" / "gcc14" / "usr" / "lib" / "x86_64-linux-gnu"
    env["LD_LIBRARY_PATH"] = f"{cuda_lib}:{gcc_lib}:{env.get('LD_LIBRARY_PATH', '')}"
    env.setdefault("STRATA_ROUTE_TAIL_SKIP", "0")
    env.setdefault("STRATA_ROUTE_TAIL_SKIP_SSD", "0")
    env.setdefault("STRATA_ROUTE_PRIOR", "0")
    if extra_env:
        env.update(extra_env)

    cmd = [
        str(STRATA_PY), "-m", "serve.server",
        "--engine", "strata",
        "--config", str(cfg_path),
        "--host", "127.0.0.1",
        "--port", str(PORT),
        "--no-api-key",
    ]
    if slot_dir is not None:
        slot_dir.mkdir(parents=True, exist_ok=True)
        cmd.extend(["--slot-save-path", str(slot_dir)])

    log_f = open(log_path, "w")
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, env=env, start_new_session=True)
    if not wait_health(timeout_s):
        try:
            os.killpg(os.getpgid(proc.pid), 15)
        except Exception:
            pass
        log_f.close()
        raise RuntimeError(f"Strata failed to start; see {log_path}")
    return proc, log_f


def stop_strata(proc: subprocess.Popen, log_f: Any):
    try:
        os.killpg(os.getpgid(proc.pid), 15)
        proc.wait(timeout=8)
    except Exception:
        pass
    try:
        log_f.close()
    except Exception:
        pass
    kill_servers()


def parse_done_metrics(log_path: Path) -> Dict[str, Any]:
    txt = log_path.read_text(errors="replace")
    tps = [float(m) for m in re.findall(r"\[strata\] done:.*?\(([\d.]+)\s+tok/s\)", txt)]
    hits = [float(m) for m in re.findall(r"expert cache ([\d.]+)% hit", txt)]
    pcie = [float(m) for m in re.findall(r"\(\+([\d.]+)% of the routed experts over PCIe\)", txt)]
    return {"done_tps": tps, "hit_pct": hits, "pcie_pct": pcie}


def http_json(path: str, method: str = "GET", body: Optional[Dict[str, Any]] = None) -> Tuple[int, Any]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(
        f"{BASE_URL}{path}",
        data=data,
        headers={"Content-Type": "application/json"} if data is not None else {},
        method=method,
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read().decode("utf-8"))
        except Exception:
            return e.code, None


def run_single_arm(
    tag: str,
    base_cfg_path: Path,
    arg_overrides: Dict[str, Optional[str]],
    env_overrides: Dict[str, str],
    temperature: float = 0.6,
    resident_gib: str = "4.00",
    extra_body: Optional[Dict[str, Any]] = None,
    long_prompt_tokens: int = 0,
) -> Dict[str, Any]:
    cfg = json.loads(base_cfg_path.read_text())
    args_ovr = dict(arg_overrides)
    if resident_gib:
        args_ovr["--resident-budget-gib"] = resident_gib
    cfg["args"] = patch_strata_args(cfg["args"], args_ovr)
    cfg["env"] = dict(cfg.get("env", {}))
    cfg["env"].update(env_overrides)
    cfg["reasoning_budget_tokens"] = 256

    cfg_file = OUT_DIR / f"{tag}.cfg.json"
    log_file = OUT_DIR / f"{tag}.log"
    cfg_file.write_text(json.dumps(cfg, indent=2))

    wd = VramWatchdog()
    wd.start()
    result: Dict[str, Any] = {"tag": tag, "ok": False}
    proc = None
    log_f = None
    try:
        proc, log_f = start_strata(cfg_file, log_file, extra_env=env_overrides)
        turns = []
        if long_prompt_tokens > 0:
            needle = "ORBITAL-KEY-7492"
            filler = "def helper_block(x, y):\n    return (x * 31 + y * 17) ^ (x >> 2)\n\n"
            reps = max(20, long_prompt_tokens // 18)
            mid = reps // 2
            body_text = "".join(filler for _ in range(mid)) + f"\n# SECRET_CODE = '{needle}'\n\n" + "".join(filler for _ in range(reps - mid))
            r_long = stream_chat(
                [{"role": "user", "content": body_text + "\nWhat is the exact SECRET_CODE string above? Reply concisely."}],
                max_tokens=160,
                temperature=0.0,
                extra_body={"reasoning_budget_tokens": 128, **(extra_body or {})},
            )
            turns.append({
                "name": "long_prefill",
                "prompt_tokens": r_long["prompt_tokens"],
                "ttft_s": r_long["ttft_s"],
                "wall_prefill_tps": r_long["wall_prefill_tps"],
                "wall_decode_tps": r_long["wall_decode_tps"],
                "passed": needle in (r_long["content"] + r_long["reasoning"]),
            })
        else:
            p1 = "Write a clean Python `LRUCache(capacity: int)` class with O(1) `get(key)` (return -1 if missing) and `put(key, value)` inside a ```python code block. Be concise."
            r1 = stream_chat(
                [{"role": "user", "content": p1}],
                max_tokens=512,
                temperature=temperature,
                extra_body={"reasoning_budget_tokens": 192, **(extra_body or {})},
            )
            turns.append({
                "name": "lru_code",
                "comp_tokens": r1["completion_tokens"],
                "ttft_s": r1["ttft_s"],
                "wall_decode_tps": r1["wall_decode_tps"],
                "passed": check_lru(r1["content"]),
            })

            p2 = "Compute `(17**5 + 23**3) mod 97` step by step and end with the final integer."
            r2 = stream_chat(
                [{"role": "user", "content": p2}],
                max_tokens=512,
                temperature=temperature,
                extra_body={"reasoning_budget_tokens": 256, **(extra_body or {})},
            )
            turns.append({
                "name": "mod_math",
                "comp_tokens": r2["completion_tokens"],
                "ttft_s": r2["ttft_s"],
                "wall_decode_tps": r2["wall_decode_tps"],
                "passed": check_math(r2["content"] + "\n" + r2["reasoning"]),
            })

        metrics = parse_done_metrics(log_file)
        mean_tps = round(sum(t["wall_decode_tps"] for t in turns) / max(1, len(turns)), 2)
        result.update({
            "ok": True,
            "mean_decode_tps": mean_tps,
            "passed": sum(1 for t in turns if t["passed"]),
            "total": len(turns),
            "turns": turns,
            "log_metrics": metrics,
        })
    except Exception as e:
        result["error"] = str(e)
    finally:
        if proc is not None:
            stop_strata(proc, log_f)
        hw = wd.stop()
        result["hw"] = hw
        if hw["safety_tripped"]:
            result["ok"] = False
    print(json.dumps({
        "tag": result["tag"],
        "ok": result["ok"],
        "mean_decode_tps": result.get("mean_decode_tps"),
        "passed": f"{result.get('passed', 0)}/{result.get('total', 0)}",
        "vram": result["hw"]["peak_vram_mib"],
        "hit": result.get("log_metrics", {}).get("hit_pct"),
        "err": result.get("error") or result["hw"]["trip_reason"],
    }), flush=True)
    return result


def cmd_decode_knobs(args):
    # Isolated sweep at temp=0.6 (real production sampling) on pinned 4.0 GiB resident RAM
    arms = [
        ("base_exact", {}, {}),
        ("ram_adapt2", {}, {"STRATA_RAM_ADAPT2": "1"}),
        ("moe_sh9", {}, {"STRATA_MOE_SH9": "1"}),
        ("coupled_draft", {"--coupled-draft": ""}, {}),
        ("adapt_overlap", {}, {"STRATA_ADAPT_OVERLAP": "1"}),
        ("async_launch", {}, {"STRATA_VERIFY_ASYNC_LAUNCH": "1"}),
        ("fuse_wait", {}, {"STRATA_FUSE_WAIT": "1"}),
        ("head_alias_r320", {"--prefill-head-alias": "", "--short-read": "0", "--vram-reserve-mib": "320"}, {}),
        ("head_alias_k8v4", {"--prefill-head-alias": "", "--short-read": "0", "--kv": "k8v4", "--vram-reserve-mib": "320"}, {}),
    ]
    if args.only:
        want = set(args.only.split(","))
        arms = [a for a in arms if a[0] in want]
    rows = []
    for name, a_ovr, e_ovr in arms:
        rows.append(run_single_arm(f"knob_{name}", STRATA_PEAK_CFG, a_ovr, e_ovr, temperature=0.6))
    (OUT_DIR / "decode_knobs.json").write_text(json.dumps(rows, indent=2))


def cmd_routing_gear():
    # 1. Verify zero-reload dynamic per-request gear on a SINGLE Strata server!
    cfg = json.loads(STRATA_PEAK_CFG.read_text())
    cfg["args"] = patch_strata_args(cfg["args"], {"--resident-budget-gib": "4.00"})
    cfg["reasoning_budget_tokens"] = 256
    cfg_file = OUT_DIR / "dynamic_gear.cfg.json"
    log_file = OUT_DIR / "dynamic_gear.log"
    cfg_file.write_text(json.dumps(cfg, indent=2))

    wd = VramWatchdog()
    wd.start()
    out: Dict[str, Any] = {}
    proc = None
    log_f = None
    try:
        proc, log_f = start_strata(cfg_file, log_file, extra_env={"STRATA_ROUTE_TAIL_SKIP": "0", "STRATA_ROUTE_TAIL_SKIP_SSD": "0"})
        st, gear_info = http_json("/moe/gear", "GET")
        out["get_gear"] = {"status": st, "data": gear_info}

        prompt = "Write a clean Python `LRUCache(capacity: int)` class with O(1) `get` and `put` inside a ```python code block. Be concise."
        gears = [
            ("exact_0", {"moe_tail_skip": 0, "moe_tail_skip_ssd": False}),
            ("ssd_fast_3", {"moe_tail_skip": 3, "moe_tail_skip_ssd": True}),
            ("turbo_3", {"moe_tail_skip": 3, "moe_tail_skip_ssd": False}),
            ("back_to_exact_0", {"moe_tail_skip": 0, "moe_tail_skip_ssd": False}),
        ]
        runs = []
        for label, extra in gears:
            r = stream_chat(
                [{"role": "user", "content": prompt}],
                max_tokens=450,
                temperature=0.0,
                extra_body={"reasoning_budget_tokens": 160, **extra},
            )
            runs.append({
                "label": label,
                "wall_decode_tps": r["wall_decode_tps"],
                "comp_tokens": r["completion_tokens"],
                "passed": check_lru(r["content"]),
            })
        out["dynamic_runs"] = runs
        out["log_metrics"] = parse_done_metrics(log_file)
    finally:
        if proc is not None:
            stop_strata(proc, log_f)
        out["hw"] = wd.stop()

    # 2. Test real route_prior_top8 (NE=256, K=8) + STRATA_ROUTE_TAIL_RENORM=1 in ssd-fast / turbo
    out["prior_and_renorm"] = [
        run_single_arm("gear_ssd_fast_base", STRATA_PEAK_CFG, {}, {"STRATA_ROUTE_TAIL_SKIP": "3", "STRATA_ROUTE_TAIL_SKIP_SSD": "1", "STRATA_ROUTE_PRIOR": "0"}, temperature=0.0),
        run_single_arm("gear_ssd_fast_prior1p5", STRATA_PEAK_CFG, {}, {"STRATA_ROUTE_TAIL_SKIP": "3", "STRATA_ROUTE_TAIL_SKIP_SSD": "1", "STRATA_ROUTE_PRIOR": "1.5"}, temperature=0.0),
        run_single_arm("gear_turbo_prior2p0_renorm", STRATA_PEAK_CFG, {}, {"STRATA_ROUTE_TAIL_SKIP": "3", "STRATA_ROUTE_TAIL_SKIP_SSD": "0", "STRATA_ROUTE_PRIOR": "2.0", "STRATA_ROUTE_TAIL_RENORM": "1"}, temperature=0.0),
    ]
    (OUT_DIR / "routing_gear.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2), flush=True)


def cmd_root_cache():
    # Verify our root_at 2-system-turn fix + /slots/0 save/restore with --conversation-cache-min-free-mib 256!
    slot_dir = Path(tempfile.mkdtemp(prefix="strata-slot-verify-"))
    cfg = json.loads(STRATA_PEAK_CFG.read_text())
    cfg["args"] = patch_strata_args(cfg["args"], {
        "--resident-budget-gib": "4.00",
        "--prompt-cache": "6",
        "--conversation-cache-mib": "256",
        "--conversation-cache-min-free-mib": "256",
        "--session-save-reclaim": "",
    })
    cfg_file = OUT_DIR / "root_cache.cfg.json"
    log_file = OUT_DIR / "root_cache.log"
    cfg_file.write_text(json.dumps(cfg, indent=2))

    # ~3500-token system prompt + dummy tools (mirrors Pi's ~4.3K prefix)
    big_sys = "You are a coding assistant.\n" + ("Rule: verify every edit carefully with unit tests and keep diffs clean.\n" * 240)
    tools = [
        {
            "type": "function",
            "function": {
                "name": f"tool_{i}",
                "description": f"Execute helper operation #{i} on workspace files safely with full logging.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Target file path"},
                        "query": {"type": "string", "description": "Pattern or command"},
                    },
                    "required": ["path"],
                },
            },
        }
        for i in range(6)
    ]

    wd = VramWatchdog()
    wd.start()
    out: Dict[str, Any] = {}
    proc = None
    log_f = None
    try:
        proc, log_f = start_strata(cfg_file, log_file, slot_dir=slot_dir)
        # Run 1 (Cold): system + tools + user prompt A
        r1 = stream_chat(
            [{"role": "system", "content": big_sys}, {"role": "user", "content": "Say hello in 5 words."}],
            max_tokens=48,
            temperature=0.0,
            extra_body={"tools": tools, "reasoning_budget_tokens": 32},
        )
        # Turn 2 of Run 1 (advances conversation past Turn 1)
        r1b = stream_chat(
            [
                {"role": "system", "content": big_sys},
                {"role": "user", "content": "Say hello in 5 words."},
                {"role": "assistant", "content": r1["content"] or "Hello there friend today."},
                {"role": "user", "content": "Now count 1 to 3."},
            ],
            max_tokens=48,
            temperature=0.0,
            extra_body={"tools": tools, "reasoning_budget_tokens": 32},
        )
        # Test POST /slots/0?action=save!
        save_st, save_res = http_json("/slots/0?action=save", "POST", {"filename": "test-prefix.bin"})
        saved_files = [p.name for p in slot_dir.glob("*")]

        # Run 2 (Brand-new conversation sharing ONLY the 2-system-turn prefix: tools + big_sys!)
        r2 = stream_chat(
            [{"role": "system", "content": big_sys}, {"role": "user", "content": "What is 2 + 2? Reply with just the number."}],
            max_tokens=32,
            temperature=0.0,
            extra_body={"tools": tools, "reasoning_budget_tokens": 32},
        )
        out = {
            "run1_cold": {"prompt_tokens": r1["prompt_tokens"], "ttft_s": r1["ttft_s"], "prefill_tps": r1["wall_prefill_tps"]},
            "run1_turn2": {"prompt_tokens": r1b["prompt_tokens"], "ttft_s": r1b["ttft_s"]},
            "slot_save": {"status": save_st, "res": save_res, "files": saved_files},
            "run2_new_chat_same_sys": {"prompt_tokens": r2["prompt_tokens"], "ttft_s": r2["ttft_s"], "prefill_tps": r2["wall_prefill_tps"]},
            "root_ttft_speedup": round(r1["ttft_s"] / max(0.01, r2["ttft_s"]), 2),
        }
    finally:
        if proc is not None:
            stop_strata(proc, log_f)
        out["hw"] = wd.stop()
        shutil.rmtree(slot_dir, ignore_errors=True)
    (OUT_DIR / "root_cache.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2), flush=True)


def cmd_262k():
    rows = [
        run_single_arm("262k_base", STRATA_262K_CFG, {}, {}, temperature=0.0, long_prompt_tokens=8000),
        run_single_arm(
            "262k_lm_ramadapt2",
            STRATA_262K_CFG,
            {},
            {"STRATA_PREFILL_LAYER_MAJOR": "1", "STRATA_PREFILL_LM_MARGIN_MIB": "32", "STRATA_RAM_ADAPT": "4", "STRATA_RAM_ADAPT2": "1"},
            temperature=0.0,
            long_prompt_tokens=8000,
        ),
        run_single_arm(
            "262k_head_alias",
            STRATA_262K_CFG,
            {"--prefill-head-alias": "", "--short-read": "0", "--vram-reserve-mib": "420"},
            {"STRATA_PREFILL_LAYER_MAJOR": "1", "STRATA_PREFILL_LM_MARGIN_MIB": "32", "STRATA_RAM_ADAPT": "4", "STRATA_RAM_ADAPT2": "1"},
            temperature=0.0,
            long_prompt_tokens=8000,
        ),
    ]
    (OUT_DIR / "262k_upgrade.json").write_text(json.dumps(rows, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["decode-knobs", "routing-gear", "root-cache", "262k"])
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    if args.cmd == "decode-knobs":
        cmd_decode_knobs(args)
    elif args.cmd == "routing-gear":
        cmd_routing_gear()
    elif args.cmd == "root-cache":
        cmd_root_cache()
    elif args.cmd == "262k":
        cmd_262k()


if __name__ == "__main__":
    main()
