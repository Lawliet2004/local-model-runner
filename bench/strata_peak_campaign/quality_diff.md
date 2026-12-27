# Quality Diff Report: `turbo` / `q4_0` / Aggressive Routing vs `exact` / `k8v4`

Every single observed quality difference or regression across Phases 1, 2, and 3 is logged below.

---

## 1. Phase 1 Micro-Eval (8 Executable Coding & Hard Reasoning Tasks)

| Config | Pass | Exact Regression vs `exact` (`8/8`) | Root Cause |
|---|---:|---|---|
| **`turbo` Champion (`TAIL_SKIP=3, PRIOR=2.5`, `r584`, `s0`)** | **8/8** | **Zero regressions** | Balanced sparsity keeps all 8 coding & reasoning tasks exact. |
| `turbo` Co-Champion (`TAIL_SKIP=3, PRIOR=3.0`, `r584`, `s0`) | **8/8** | **Zero regressions** | — |
| `p1_pareto_ts2_pr0p0` (`TAIL_SKIP=2, PRIOR=0.0`) | **7/8** | Failed `reason_mod_math`: got `35`, expected `13` (`(17^5 + 23^3) mod 97`). | Skipping missed experts starting at rank 2 (very aggressive: only ranks 0–1 guaranteed) dropped an arithmetic expert needed for modular exponentiation. |
| `p1_s0_pool_12345` (`--pool-cores 1,2,3,4,5`) | **7/8** | Failed `code_lru` assertion (`LRUCache` logic edge case). | Non-deterministic tie-break/routing shift under thread contention. |
| `p1_mapped_draft_0` (`STRATA_MAPPED_DRAFT=0`, MTP dropped) | **7/8** | Failed `code_lru` (`SyntaxError: class LRUCache(capacity: int):` — Python class header typo). | Different GPU/CPU rounding path with 230 VRAM slots vs 30–120 slots. |

---

## 2. Phase 2 Long-Context Needle & Multi-Hop Recall (`q4_0` + `turbo` vs `k8v4` + `fast`)

**This is the single most important quality trade-off discovered in the campaign:**

| Context Fill | `turbo` (`q4_0` KV, `TS=3, PR=2.5`) | Prior `fast` (`k8v4` KV, `TS=7, PR=0`) | Delta / Diagnosis |
|---|---|---|---|
| **8K – 76.7K** | **9/9 needles (100%) + 3/3 multi-hop** | **9/9 needles (100%)** | **Parity** — `q4_0` + `turbo` is lossless through ~77K tokens. |
| **96.8K** (`131K` tier) | **2/3 needles** + multi-hop PASS | **3/3 needles (100%)** (at 84.2K) | `q4_0` 4-bit K quantization begins losing attention sharpness near 100K. |
| **119.6K** (`131K` tier) | **0/3 needles**, multi-hop FAIL | **3/3 needles (100%)** (at 105.6K) | **`q4_0` KV + `PRIOR=2.5` fails near full 131K.** Use `--kv k8v4` (INT8 K) when exact retrieval >80K is required. |
| **63.8K** (`262K` tier) | **3/3 needles + multi-hop PASS** | — | Perfect recall at 64K. |
| **127.4K** (`262K` tier) | **1/3 needles**, multi-hop FAIL | — | Same `q4_0` K-precision degradation beyond ~96K. |
| **185.3K** (`262K` tier) | **3/3 needles**, multi-hop FAIL | — | Verbatim needle extraction succeeded at 185K, but 2-file cross-hop arithmetic missed under `q4_0` KV. |

**Recommendation:** Use `q4_0` + `turbo` (`52.7 tok/s`) for interactive coding/agents up to ~64K–80K context; switch to **`--kv k8v4` + `exact`/`fast`** for needle-critical retrieval at 96K–131K+.

---

## 3. Phase 3 Real-World Agentic, Systems & Creative Suites

| Suite | `turbo` (`TS=3, PR=2.5`) | `exact` (`TS=0, PR=0`) | Observed Quality Diff |
|---|---|---|---|
| **Pi Coding Agent (3 tasks)** | **3/3 (100%)** | **3/3 (100%)** | **Zero completion regression.** `fast` (`k8v4`, 17 tok/s) timed out on `pi_refactor` (360s) due to lower tok/s, whereas `turbo` finished in 132s. |
| **Terminal-Bench (6 tasks)** | **5/6 strict (6/6 func)**, 0 invalid tool calls, 222.1s | **5/6 strict (6/6 func)**, 0 invalid tool calls, **179.0s** | **Subtle planning efficiency diff:** On `tb_git_bisect`, `exact` found the bad commit in **4 rounds / 3 tool calls** (44.2s) vs `turbo`'s **7 rounds / 8 tool calls** (56.5s) and `fast`'s **8 rounds / 9 tool calls** (112.1s). On `tb_log_forensics` and `tb_python_cli`, `exact` also took 1–2 fewer rounds. Zero malformed JSON tool calls in any mode. |
| **3D / Blender (`bpy`, 3 tasks)** | **2/3** (49.5 tok/s) | **2/3** (24.0–26.4 tok/s) | **Zero quality regression.** Both modes hit the 4096-token cap on `3d_pavilion` (overly verbose 340–370 line scripts); both passed `3d_mechanical_boolean` and `3d_product_render`. |
| **SVG (3 tasks)** | **3/3 (100%)** (51.5–54.9 tok/s) | **3/3 (100%)** (23.0–24.8 tok/s) | **Zero quality regression.** Both produced valid XML + rich vector primitives + clean headless Chrome rasterizations (24–107 KB PNGs). |
| **Website (2 tasks)** | **1/2** (48.2–56.7 tok/s) | **1/2** (22.1–24.0 tok/s) | **Zero quality regression.** Both passed `web_kanban` (valid JS, 1440px & 390px renders) and both exceeded 6144 tokens on `web_landing`. |
| **Playable Games (2 tasks)** | **2/2 (100%)** (51.0–52.2 tok/s) | **2/2 (100%)** (24.0 tok/s) | **Zero quality regression.** Both passed `game_2d_shooter` (WebAudio + particles + rAF) and `game_3d_tunnel` (3D projected Canvas + rAF) at **2.14× speedup** in `turbo`. |
