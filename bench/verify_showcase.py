#!/usr/bin/env python3
"""Verify an HTML/JS/WebGL showcase file:
1. Extract all inline <script> blocks and run `node --check`.
2. Render in headless Chrome/Chromium with SwiftShader WebGL enabled,
   capture console errors / uncaught page errors, and take a 1440x900 screenshot.
"""
from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import tempfile
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("html_file", help="Path to HTML file to verify")
    ap.add_argument("--url", default="", help="Optional http:// URL to load (defaults to file://)")
    ap.add_argument("--screenshot", default="", help="Output PNG screenshot path")
    args = ap.parse_args()

    html_path = Path(args.html_file).resolve()
    text = html_path.read_text(encoding="utf-8", errors="replace")
    scripts = re.findall(r"<script(?![^>]*\bsrc=)[^>]*>(.*?)</script>", text, flags=re.S | re.I)
    print(f"HTML: {html_path.name} ({len(text.splitlines())} lines, {len(text)/1024:.1f} KB, {len(scripts)} inline script blocks)")

    for i, sc in enumerate(scripts, 1):
        with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False) as tf:
            tf.write(sc)
            js_path = tf.name
        r = subprocess.run(["node", "--check", js_path], capture_output=True, text=True)
        Path(js_path).unlink(missing_ok=True)
        if r.returncode != 0:
            print(f"FAIL node --check block #{i}:\n{r.stderr}")
            raise SystemExit(1)
        print(f"PASS node --check block #{i}")

    chrome = (
        shutil.which("google-chrome")
        or shutil.which("google-chrome-stable")
        or shutil.which("chromium")
        or shutil.which("chromium-browser")
    )
    if not chrome:
        print("WARN: no chrome/chromium found for headless screenshot")
        return

    target = args.url or html_path.as_uri()
    shot = args.screenshot or str(html_path.with_suffix(".png"))
    cmd = [
        chrome,
        "--headless=new",
        "--no-sandbox",
        "--disable-gpu-sandbox",
        "--ignore-certificate-errors",
        "--enable-unsafe-swiftshader",
        "--use-gl=angle",
        "--use-angle=swiftshader",
        "--window-size=1440,900",
        "--virtual-time-budget=3500",
        "--enable-logging=stderr",
        "--v=0",
        f"--screenshot={shot}",
        target,
    ]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=45)
    err_lines = [
        ln for ln in (r.stderr + "\n" + r.stdout).splitlines()
        if "CONSOLE" in ln and ("ERROR" in ln or "Uncaught" in ln or "TypeError" in ln or "ReferenceError" in ln or "SyntaxError" in ln)
    ]
    print(f"Chrome exit={r.returncode} | console_errors={len(err_lines)} | screenshot={shot} ({Path(shot).stat().st_size if Path(shot).exists() else 0} bytes)")
    for ln in err_lines[:10]:
        print("  ERR:", ln)
    if err_lines:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
