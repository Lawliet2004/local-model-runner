#!/usr/bin/env python3
"""
High-speed, crash-proof, 16-connection parallel HTTP Range downloader for HuggingFace GGUFs.

Features:
- Saturates full link bandwidth even when CDN caps single-connection speed (e.g. 35 KB/s/conn -> 16x).
- Splits file into 4 MiB chunks with a persistent JSON bitmap (.chunks.json) so zero completed chunks
  are ever re-downloaded after stalls, restarts, or network drops.
- Auto-refreshes signed HuggingFace redirect URLs on 403/401/expired links.
- Verifies exact byte size and SHA-256 checksum before declaring completion.
"""

import argparse
import concurrent.futures
import hashlib
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

CHUNK_SIZE = 1 * 1024 * 1024  # 1 MiB per range request for fast checkpointing & high concurrency


def get_auth_headers():
    headers = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) Qwen4Runner/1.0"}
    tok = os.environ.get("HF_TOKEN", "").strip()
    if not tok:
        tok_path = Path.home() / ".cache" / "huggingface" / "token"
        if tok_path.is_file():
            tok = tok_path.read_text().strip()
    if tok:
        headers["Authorization"] = f"Bearer {tok}"
    return headers


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            buf = f.read(8 * 1024 * 1024)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def download_file_parallel(
    url: str,
    dest: Path,
    expected_bytes: int,
    expected_sha: str,
    workers: int = 16,
) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    state_path = dest.with_suffix(dest.suffix + ".chunks.json")
    n_chunks = (expected_bytes + CHUNK_SIZE - 1) // CHUNK_SIZE

    # Check if already complete and verified
    if dest.exists() and dest.stat().st_size == expected_bytes and not state_path.exists():
        print(f"[fast_dl] {dest.name}: already exists at exact size. Verifying SHA-256...", flush=True)
        got = sha256_file(dest)
        if got == expected_sha:
            print(f"[fast_dl] {dest.name}: SHA-256 VERIFIED OK ({got})", flush=True)
            return
        print(f"[fast_dl] {dest.name}: SHA-256 mismatch ({got}); re-downloading.", flush=True)
        dest.unlink()

    # Load or initialize chunk completion bitmap
    done_set = set()
    if state_path.exists() and dest.exists() and dest.stat().st_size == expected_bytes:
        try:
            st = json.loads(state_path.read_text())
            if st.get("expected_bytes") == expected_bytes and st.get("chunk_size") == CHUNK_SIZE:
                done_set = set(st.get("done", []))
        except Exception:
            done_set = set()

    # Pre-allocate sparse/exact-size file if needed
    if not dest.exists() or dest.stat().st_size != expected_bytes:
        with open(dest, "wb") as f:
            f.truncate(expected_bytes)
        done_set = set()

    lock = threading.Lock()
    bytes_written_session = [0]
    t_start = time.time()
    last_save = [time.time()]
    last_log = [0.0]

    fd = os.open(str(dest), os.O_RDWR)

    def save_state():
        tmp = state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps({
            "expected_bytes": expected_bytes,
            "chunk_size": CHUNK_SIZE,
            "done": sorted(done_set),
        }))
        tmp.replace(state_path)

    def fetch_chunk(idx: int) -> None:
        start = idx * CHUNK_SIZE
        end = min(expected_bytes - 1, start + CHUNK_SIZE - 1)
        want = end - start + 1
        attempt = 0
        while True:
            attempt += 1
            headers = get_auth_headers()
            headers["Range"] = f"bytes={start}-{end}"
            req = urllib.request.Request(url, headers=headers)
            try:
                with urllib.request.urlopen(req, timeout=30) as resp:
                    if resp.status not in (200, 206):
                        raise RuntimeError(f"HTTP {resp.status}")
                    buf = bytearray()
                    while len(buf) < want:
                        part = resp.read(min(262144, want - len(buf)))
                        if not part:
                            break
                        buf.extend(part)
                    if len(buf) != want:
                        raise RuntimeError(f"Short read {len(buf)}/{want}")
                os.pwrite(fd, bytes(buf), start)
                with lock:
                    done_set.add(idx)
                    bytes_written_session[0] += want
                    now = time.time()
                    if now - last_save[0] >= 5.0:
                        save_state()
                        last_save[0] = now
                    if now - last_log[0] >= 5.0 or len(done_set) == n_chunks:
                        done_bytes = min(expected_bytes, len(done_set) * CHUNK_SIZE)
                        pct = (done_bytes / expected_bytes) * 100.0
                        elapsed = max(0.1, now - t_start)
                        speed_kbps = (bytes_written_session[0] / elapsed) / 1024.0
                        rem_mb = max(0.0, (expected_bytes - done_bytes) / (1024 * 1024))
                        eta_min = (rem_mb * 1024.0 / speed_kbps / 60.0) if speed_kbps > 1.0 else 9999.0
                        print(
                            f"[fast_dl] {dest.name}: {done_bytes/1e9:.2f}/{expected_bytes/1e9:.2f} GB "
                            f"({pct:.1f}%) | {speed_kbps:.1f} KB/s | ETA {eta_min:.0f}m",
                            flush=True,
                        )
                        last_log[0] = now
                return
            except Exception as e:
                backoff = min(20.0, 1.5 * min(attempt, 10))
                if attempt in (1, 5, 15):
                    print(f"[fast_dl] chunk {idx} retry #{attempt}: {e} (wait {backoff:.1f}s)", flush=True)
                time.sleep(backoff)

    pending = [i for i in range(n_chunks) if i not in done_set]
    print(
        f"[fast_dl] Starting {dest.name}: {len(done_set)}/{n_chunks} chunks cached, "
        f"{len(pending)} remaining ({workers} parallel connections)",
        flush=True,
    )

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(fetch_chunk, i) for i in pending]
            for fut in concurrent.futures.as_completed(futs):
                fut.result()
    finally:
        with lock:
            save_state()
        os.fsync(fd)
        os.close(fd)

    print(f"[fast_dl] {dest.name}: all {n_chunks} chunks downloaded. Verifying SHA-256...", flush=True)
    got = sha256_file(dest)
    if got != expected_sha:
        raise RuntimeError(f"SHA-256 mismatch on {dest.name}: got {got}, expected {expected_sha}")
    state_path.unlink(missing_ok=True)
    print(f"[fast_dl] {dest.name}: SHA-256 VERIFIED OK ({got})", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="16-connection parallel HTTP Range downloader for Qwen4-35B-A3B")
    ap.add_argument("--quant", choices=["UD-IQ1_S", "IQ2_S"], default="UD-IQ1_S",
                    help="Model quant to download (UD-IQ1_S=9.75GB best for single-ch DDR5, IQ2_S=13.39GB)")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent.parent / "models")
    args = ap.parse_args()

    if args.quant == "UD-IQ1_S":
        model_target = (
            "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf",
            args.out_dir / "Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf",
            9752076384,
            "4356054864a5999aabbf931e13198f0c05bc3e9a65f95ab625caa412a2ce25ee",
        )
    else:
        model_target = (
            "https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf",
            args.out_dir / "Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf",
            13386391840,
            "d7d93422aa6c6dc9b98aec2e641f4d623c01345e51a7252056694c794e09af11",
        )

    engram_target = (
        "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file",
        args.out_dir / "Qwen4-35B-A3B-engram-IQ4_NL.gguf_file",
        11520258240,
        "da740466adc6ca45106b7bb1612a6f47be3c0079364be382c299aa001287ba2b",
    )

    for url, dest, size, sha in (model_target, engram_target):
        download_file_parallel(url, dest, size, sha, workers=args.workers)

    print("[fast_dl] ALL FILES DOWNLOADED AND SHA-256 VERIFIED!", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
