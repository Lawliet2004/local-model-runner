#!/usr/bin/env python3
"""Start a Strata profile, hide three codes in a long prompt and check recall, speed and peak VRAM."""
import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ab_harness as h
from ab_config import server_running

ap = argparse.ArgumentParser()
ap.add_argument("profile")
ap.add_argument("--tokens", type=int, default=110_000)
a = ap.parse_args()
if server_running():
    sys.exit("A model server is already running.")
codes = ["QUARTZ-4417", "HARBOR-9052", "COBALT-2386"]
text = h.make_synthetic_code_context(a.tokens, "UNUSED")
for frac, code, name in zip((0.9, 0.5, 0.1), codes[::-1], ("gamma", "beta", "alpha")):
    at = text.index("# module_", int(len(text) * frac))
    text = text[:at] + f"RELEASE_CODE_{name.upper()} = '{code}'\n\n" + text[at:]
log = h.ROOT / "bench" / "tmp" / f"recall_{a.profile}.log"
log.parent.mkdir(exist_ok=True)
dog = h.VramWatchdog()
dog.start()
proc = subprocess.Popen([str(h.ROOT / "scripts/launch_strata.sh")], env={**os.environ, "PROFILE": a.profile, "MODE": "exact"},
                        stdout=open(log, "w"), stderr=subprocess.STDOUT, start_new_session=True)
try:
    if not h.wait_health(120):
        sys.exit("server did not start:\n" + log.read_text()[-1500:])
    r = h.stream_chat([{"role": "user", "content": text + "\nList the values of RELEASE_CODE_ALPHA, RELEASE_CODE_BETA and RELEASE_CODE_GAMMA."}],
                      max_tokens=400, extra_body={"reasoning_budget_tokens": 200}, timeout_s=1500)
finally:
    h.stop_proc(proc)
    hw = dog.stop()
print(json.dumps({"profile": a.profile, "found": [c for c in codes if c in r["content"]], "prompt_tokens": r["prompt_tokens"],
                  "ttft_s": r["ttft_s"], "prefill_tps": r["wall_prefill_tps"], "decode_tps": r["wall_decode_tps"], "hw": hw,
                  "answer": r["content"][:300]}, indent=2))
