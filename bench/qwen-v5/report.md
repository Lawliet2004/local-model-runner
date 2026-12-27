# Qwen4 35B A3B on RTX 2050 Mobile, 23–24 December 2026

Keep the existing 131,072-token Pi profile with exact routing. No candidate cleared both the +2% decode threshold and the quality checks. No production engine or model changes were applied.

## Sustained cold coding task

All 19 runs processed 129,070 input tokens without prefix reuse. Output included reasoning. The same 384-token reasoning budget was used across these trials to reserve room for code. Production retains 2,048. Rates are medians in tokens per second. Decode uses Strata's output token and decode time counters. Prefill uses input count divided by time to first output. All runs recovered three values. Highest observed VRAM was 3,675 MiB.

| Single change | Runs | Decode | Prefill | Generated test suites passed |
|---|---:|---:|---:|---:|
| Reference | 3 | 15.87 | 124.02 | 0/3 |
| Four pool cores | 3 | 15.42 | 135.97 | 0/3 |
| Suffix draft 0 | 3 | 15.21 | 118.84 | 2/3 |
| Resident KV 2048 | 3 | 15.89 | 122.60 | 1/3 |
| Prefill batch 512 | 1 | 15.37 | 117.99 | 0/1 |
| Draft confidence 0.2 | 3 | 15.61 | 124.77 | 1/3 |
| Draft length 3 | 3 | 15.56 | 119.02 | 1/3 |

The reference ranged from 14.38 to 18.01 decode tok/s. The 0.08% median KV gain is smaller than run variability. The 340 MiB reserve failed to load during screening. Lowering the worker count produced one 147.54 prefill run but regressed median decode. No evidence establishes a hardware upper bound.

## Quality and agent evidence

All 19 generated validators passed 12 independent checks each. Only 5 of 19 passed their own suites. Common disagreements included header-only input and uppercase headers. The checker supplies module aliases for extracted code. The arithmetic calibration measured perplexity on 16 single-digit labels once per profile, with 15/16 correct on the full reference run's separate short calibration. It does not establish corpus perplexity or a general quality-loss percentage.

The Pi launcher completed a separate local repair task in seven model turns. It created a skill and passed four checks. A resumed session fixed quoted CSV handling and passed six checks. See pi-example. No full-context agent endurance claim is implied.

With the standard 2048 reasoning budget, a changed suffix reused 16,384 of 129,076 input tokens. Time to first token fell from 1,153 to 979 seconds. Decode changed from 13.43 to 13.78 tok/s. Both requests recovered 3/3 values. See ../qwen-warm.json.

## Reproduction

1. Run `./scripts/run_pi_qwen4.sh "Create a skill for reviewing Python projects and test it"` from the project root. The launcher uses the installed local Pi provider, starts its own server on 8081, and disables extension discovery to avoid competing server management. The model can use shell and file tools. Work in a disposable project for experiments.
2. Resume with `./scripts/run_pi_qwen4.sh -c -p "Review the last checkpoint and run the regression tests"`. ROUNDS defaults to eight and is a prompt instruction. Pi saves its normal local sessions.
3. Run `.venv-strata/bin/python bench/qwen_campaign.py --hours 9` separately with the GPU free. Repeat the command to resume. Time is checked between trials. The updated campaign applies independent code checks during screening and repeats eligible profiles. This report includes additional full-context trials beyond the original two finalists. See trials.jsonl and checks.jsonl for individual measurements. The saved campaign snapshot records the original screening logic.
4. Run `.venv-strata/bin/python bench/qwen_warm.py` separately to measure prefix reuse. The local runs use port 18092.

The raw trials use failures for basic sanity. See checks.jsonl for subsequent sandboxed code grading. Pilot data and pre-existing CSV rows are excluded from medians. The tests did not profile PCIe or SSD bandwidth, verify shared-memory spill, or isolate kernel bottlenecks. No C++ or CUDA changes were made.
