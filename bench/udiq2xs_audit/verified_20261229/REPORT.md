# Qwen4-35B-A3B on the RTX 2050 Mobile
29 December 2026 · 4 GB VRAM · 16 GB single-channel DDR5 · NVMe

**Keep GSQ-RCO IQ2_S for everyday coding.** Unsloth UD-IQ2_XS did not demonstrate a reliable speed or correctness improvement. None of the Strata runs reached the target of 35–40 generated tokens per second on the large input.

## Strata with 131,072 tokens available

The source archive used **129,080 actual input tokens** with no prefix reuse. The remaining space allowed for the response and a second turn. First token includes processing the archive. Decode is generated tokens per second after the first token. Total includes both. Warm first is the delay to start a follow-up that reused the conversation.

| Configuration | First token | Output tokens | Decode | Total | Warm first | Recall | Strict JSON | CSV | Extra CSV | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| Unsloth exact | 263.6 s | 700 | 15.67 | 308.3 s | 2.34 s | 3/3 | Pass | 24/24 | 5/10 | 3739 MiB |
| GSQ exact | 269.2 s | 750 | 17.12 | 313.0 s | 2.41 s | 3/3 | Pass | 24/24 | 5/10 | 3731 MiB |
| Unsloth SSD-fast | 263.5 s | 770 | 24.21 | 295.3 s | 2.38 s | 3/3 | Fail | 24/24 | 5/10 | 3711 MiB |
| GSQ SSD-fast | 269.2 s | 1085 | 23.81 | 314.7 s | 2.37 s | 3/3 | Pass | 22/24 | 6/10 | 3713 MiB |

Each long run used one source archive with early, middle and late identifiers, a Python CSV validator and a request for unit tests. The follow-up asked for the three identifiers in a different order. The previous answer already contained them, so the follow-up checks conversation reuse and instruction following. One archive cannot establish broad long-context accuracy.

Both exact runs passed all 24 primary CSV cases and their own 10 generated tests. Both failed the same five extra probes. They accepted a space in the header, a space before a quantity, an unterminated quote and junk after a closing quote. They also rejected bare carriage returns. These probes apply a strict interpretation of the fields and line endings. The malformed quotes are a practical weakness.

Unsloth with SSD-fast reached 24.21 tokens/s, a 55% generation gain over its exact run. End-to-end time dropped by only 12.9 s because the cold prompt took over four minutes. Its 13 generated tests passed. It returned the three identifiers in the correct order but added a Markdown fence, which broke strict JSON parsing. The strict JSON column requires valid plain JSON.

[GSQ SSD-fast](longfast_gsq/results.json) returned valid JSON. Its validator passed its own 15 tests but mishandled the full-width digit ２ and the leading zero in 01. [Unsloth SSD-fast](longfast_ud/results.json) got both cases right. Its 0.40 tokens/s lead on this single input is too small to justify switching. Both fast runs peaked at 85 °C, compared with 84 °C in exact mode. For coding where correctness matters, use exact routing. If the archive is already in the conversation, reusing it saved more time here than changing quantization.

## Short coding tasks

In exact mode both passed 6/6 project tests. Unsloth generated 1,494 tokens in 91.72 s including prompt processing, at **20.04 tokens/s** during generation. GSQ generated 1,798 in 103.94 s at **20.64 tokens/s**. Unsloth's shorter answers saved 12.22 s on this set. Each task ran once per model in the matched exact comparison.

| Exact task | Unsloth tok/s | GSQ tok/s | Unsloth total | GSQ total |
|---|---:|---:|---:|---:|
| code_expr_eval | 16.62 | 21.16 | 12.4 s | 10.9 s |
| t2_dijkstra | 19.31 | 17.73 | 10.8 s | 13.9 s |
| t2_trie_wildcard | 23.02 | 23.27 | 13.0 s | 11.6 s |
| retry_weighted_intervals | 20.06 | 18.91 | 16.5 s | 21.7 s |
| t2_sqlite_kv | 20.41 | 20.35 | 17.8 s | 25.8 s |
| t2_diff_py | 20.14 | 23.17 | 21.2 s | 20.1 s |

Independent tests cover 100 signed divisions, 150 graphs, 500 trie patterns, 130 scheduling problems checked by exhaustive search, SQLite persistence and WAL mode, and 160 diff round trips. Unsloth's exact calculator used floating-point division before truncation and lost precision on (10²⁴ + 27) ÷ −3. GSQ's integer implementation passed that extra case.

### Faster routing

Five interleaved pairs ran short prompts of 67–121 tokens with fresh servers, one warm-up each and up to three missed SSD experts skipped per routing decision. Unsloth delivered **28.69 tokens/s** during generation (71.50 s total) and passed 4/5 tasks. GSQ delivered **29.20 tokens/s** during generation (68.78 s total) and passed 5/5. Unsloth's trie failed the requested single-character wildcard. This mode can change the answer.

| SSD-fast task | GSQ tok/s | Unsloth tok/s | GSQ passed | Unsloth passed |
|---|---:|---:|---|---|
| code_expr_eval | 31.57 | 30.65 | True | True |
| t2_trie_wildcard | 29.7 | 29.06 | True | False |
| t2_dijkstra | 26.4 | 27.91 | True | True |
| retry_weighted_intervals | 28.87 | 26.79 | True | True |
| t2_diff_py | 29.96 | 31.18 | True | True |

The paired geometric mean speed ratio for Unsloth versus GSQ was 0.994 with a 95% interval of 0.930–1.062. The five pairs cover different coding tasks. The range includes a tie. Pooled rates above divide total output by total decode time, including failed answers and excluding warm-ups. See [paired statistics](fast_pair_stats.json).

## Avalon with 65,536 tokens configured

[Unsloth on Avalon](avalon_ud2/results.json) passed 5/5 short tasks at **24.25 tokens/s** pooled, with a peak task rate of 26.73 and 3,621 MiB peak VRAM. Follow-up checks passed, including 4,000 LRU operations, 250 interval inputs and large-integer division. The prompts used 63–76 tokens. This measures short requests with a 64K window configured. Full 64K occupancy was not tested.

The first warm-up failed because the template rejected the launcher's reasoning level of `none`. The successful run used a zero thinking budget, `off` in the request, Unsloth's matching draft file, exact routing, four draft tokens, a 480 MiB reserve and microbatches of 128. The log warned about a draft position mismatch during prefill. Treat this as a compatibility check with conservative memory settings.

## Conditions and verification

- [Unsloth model files](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-IQ2_XS) were already present locally. The first shard matched its published SHA-256. The second is a link to the shared IQ4_NL Engram. Its hash matched the published split after normalizing only the split tensor count from 882 to 912 in memory. Strata loads it separately. No weights were rewritten or fetched again.
- Strata used model-specific packs and MTP, four draft tokens, Q4_0 KV, 16,384 resident KV entries, a 320 MiB VRAM reserve and the existing GSQ expert ranking for both models. The test overrides leave the production settings unchanged. The matched runs used direct reads and 2 GiB of locked expert RAM. Both output heads stayed in host memory over PCIe. Unsloth used 397 MiB for that head and GSQ used 333 MiB.
- Generation used temperature 0, seed 42 and thinking disabled. Generated Python ran inside isolated temporary sandboxes. The Strata short responses had a 1,024-token cap, the archive answer 1,280 and the follow-up 128. Reported rates use the local streaming benchmark. Exact routing means no tail skipping.
- The earlier GSQ run in [full_gsq](full_gsq/results.json) locked only 1 GiB and used buffered reads. The comparison excludes its rates of 15.96 tokens/s on short prompts and 13.30 tokens/s on the archive. [initial_ud](initial_ud/results.json) passed five additional retries with low free RAM and is excluded from timing.
- [Method and hashes](method.json) include prompts and extra checks. [Unsloth exact](full_ud/results.json) and [GSQ exact](direct_gsq/results.json) include responses and hardware readings. Corresponding directories contain engine logs, test settings, CSV results and extra checks. The repository's unit-test counter can reject a passing ten-test suite. The recorded `csv_unittest.txt` files use an independent unittest run.
