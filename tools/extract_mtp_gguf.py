#!/usr/bin/env python3
"""Extract an MTP-only shared GGUF (blk.40.* only, no tok_embd / no output)
from a Qwen4-35B-A3B GGUF shard 1 so Avalon can load it via `-md` with
`--spec-draft-vocab` (FR-Spec 40K English+Code cut LM head) while sharing
`tok_embd` and cutting `output.weight` directly from the target model.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "engine" / "avalon" / "gguf-py"))
import gguf  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    reader = gguf.GGUFReader(args.src)
    arch = reader.get_field("general.architecture").contents()
    writer = gguf.GGUFWriter(args.out, arch)

    # Copy all metadata except split.* and ple.* (MTP-only file has no PLE table)
    skip_prefixes = ("split.", f"{arch}.ple.", f"{arch}.embedding_length_per_layer", "GGUF.")
    for key, field in reader.fields.items():
        if key == "general.architecture" or key.startswith(skip_prefixes):
            continue
        val = field.contents()
        ftype = field.types[0]
        if ftype == gguf.GGUFValueType.ARRAY:
            sub = field.types[1]
            writer.add_array(key, val)
        elif ftype == gguf.GGUFValueType.STRING:
            writer.add_string(key, val)
        elif ftype == gguf.GGUFValueType.BOOL:
            writer.add_bool(key, val)
        elif ftype == gguf.GGUFValueType.UINT8:
            writer.add_uint8(key, val)
        elif ftype == gguf.GGUFValueType.INT8:
            writer.add_int8(key, val)
        elif ftype == gguf.GGUFValueType.UINT16:
            writer.add_uint16(key, val)
        elif ftype == gguf.GGUFValueType.INT16:
            writer.add_int16(key, val)
        elif ftype == gguf.GGUFValueType.UINT32:
            writer.add_uint32(key, val)
        elif ftype == gguf.GGUFValueType.INT32:
            writer.add_int32(key, val)
        elif ftype == gguf.GGUFValueType.FLOAT32:
            writer.add_float32(key, val)
        elif ftype == gguf.GGUFValueType.UINT64:
            writer.add_uint64(key, val)
        elif ftype == gguf.GGUFValueType.INT64:
            writer.add_int64(key, val)
        elif ftype == gguf.GGUFValueType.FLOAT64:
            writer.add_float64(key, val)

    block_count = int(reader.get_field(f"{arch}.block_count").contents())
    n_nextn = int(reader.get_field(f"{arch}.nextn_predict_layers").contents())
    mtp_start = block_count - n_nextn
    mtp_prefixes = tuple(f"blk.{i}." for i in range(mtp_start, block_count))

    copied = 0
    total_bytes = 0
    for t in reader.tensors:
        if not t.name.startswith(mtp_prefixes):
            continue
        # Copy raw bytes verbatim (GGUF shape order reversed from numpy shape)
        writer.add_tensor(t.name, t.data, raw_shape=t.data.shape, raw_dtype=t.tensor_type)
        copied += 1
        total_bytes += int(t.n_bytes)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print(f"Wrote {args.out}: {copied} MTP tensors ({total_bytes / 1048576:.1f} MiB)")


if __name__ == "__main__":
    main()
