# Strata at 131,072 context on the RTX 2050 Mobile

## What the profiler measured

The pinned [profile](prime1/engine_prime1.log) generated 2.66 tokens per verification window in 172.49 ms over 76 windows. Getting 35–40 tokens/s with the same acceptance would require 66.5–76 ms per window. Expert job preparation and dispatch took 69.73 ms, CPU expert work took 25.33 ms and the output head took 32.37 ms on the GPU timeline. The CPU and GPU timelines overlap. Job time includes work besides SSD waits. Even removing the entire 69.73 ms would yield about 26 tokens/s with everything else unchanged.

The [cold diagnostic](profile1/engine_profile1.log) processed 129,080 input tokens. Only 1 GiB of the 2 GiB expert cache was pinned, so it is excluded from comparisons. The [second profile](prime1/results.json) filled the cache from 128,970 tokens, saved 128,971 tokens and ran with the full 2 GiB pinned. Its peak was 3,739 MiB. Both profiles kept all routed experts.

## Predictive SSD reads

The experimental patches target the existing Linux direct I/O path. A router lookahead worker filters out cached experts, reserves staging slots and reads predicted cold expert blobs early. A real request can join a pending read. Failed reads release the reservation so the normal path can retry. Neither patch changes which experts the router selects.

* [First version](../../patches/experimental/direct-first.patch) used the strongest single prediction. It issued 3,145 speculative reads on Dijkstra, of which 1,488 were requested. This screening run fell from 15.82 to 12.77 tokens/s.
* [Second version](../../patches/experimental/direct-votes.patch) combined evidence across verification rows and required a score of 1.8. At most one expert was prefetched per layer. Across the five coding requests, 1,078 of 2,721 speculative reads were requested (39.6%). There were 1,626 unused evictions and zero reported I/O failures. Remaining entries could still be staged. A request for an entry does not prove its read finished early.
* The expert source unit test passed with read limits 0, 1, 2 and 4. It checked byte equality and duplicate, invalid and late predictions. The two patches are alternatives on top of the project's patched Strata checkout at 3c18849. Neither is part of the production patch.

| First series | Decode tokens/s | Speed ratio, 95% interval | Extended tasks passed | Seconds per solved task |
| --- | ---: | --- | ---: | ---: |
| Control | 14.67 | 1.00 | 5/5 | 21.21 |
| Predictive reads, second version | 17.20 | 1.145 (0.845–1.553) | 4/5 | 24.04 |
| Overlap CPU work with cold reads | 14.92 | 1.026 (0.655–1.606) | 5/5 | 20.86 |

Both variants passed the original five tests. The extended [wildcard trie test](exact_1_votes_r1/extra.json) exposed a boolean treated as a dictionary by the generated code. This is a failed quality check. One sample cannot establish that prefetch caused it. Neither speed interval excludes a slowdown. See the [paired results](exact_summary.json) and [extended checks](exact_review.json). Rows with a single test are screening runs.

## Test conditions

* Qwen4-35B-A3B GSQ-RCO-IQ2_S, SSD Engram, RTX 2050 Mobile 4 GB, 16 GB system memory. The control used Q4_0 KV with 16,384 resident cells, a 320 MiB VRAM reserve, a maximum of four MTP drafts, no tail skipping and no routing prior. The trial executable ran with prefetch disabled for controls.
* Each measured task used a fresh server, a short warmup, a restored 128,971-token conversation and a new coding question with room for up to 896 output tokens. Every comparison required strict RAM preflight, 2 GiB pinned and at least 128,000 tokens actually reused. Partial locks, failed restores and startup failures are excluded. No full prefill speed is inferred from these restores.
* Each series alternated the order of variants across Dijkstra, wildcard trie, interval merging, reverse Polish notation and line diff. Generation used temperature zero, seed 42 and thinking disabled. The first task per variant included a separate three-needle recall check. Generated code ran in a sandbox with [additional inputs](extra_cases.json) for graphs, Unicode, intervals, signed division, large integers and diff round trips.
* Throughput is total generated tokens divided by total decode time. The paired ratios and intervals come from the project's `ab_config.verdict` on per-task speeds. Time per solved task includes the coding requests that failed, excluding server startup, snapshot loading and separate recall requests. Background CPU and RAM use varied during this run. The five tasks are a small sample. Greedy answers varied between some launches.
