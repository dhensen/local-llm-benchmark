# Local LLM Benchmark

A lightweight benchmarking framework for evaluating local LLMs on a fixed set of tasks across five categories. Supports both [Ollama](https://ollama.com) and [llama.cpp](https://github.com/ggml-org/llama.cpp) backends.

## What it does

Runs 28 tasks across 5 categories against one or more models, evaluates responses automatically, and produces a scored report. Designed for reproducibility: temperature is fixed at 0.0 and all tasks have deterministic expected outputs or an LLM judge.

**Task categories (28 total):**

| Category              | Tasks | Evaluator              |
| --------------------- | ----- | ---------------------- |
| Math                  | 6     | exact match / regex    |
| Reasoning             | 6     | contains / llm_judge   |
| Coding                | 5     | regex / contains / python_tests (sandboxed execution) |
| Knowledge             | 6     | contains / exact match |
| Instruction following | 5     | regex / llm_judge      |

## Architecture

```
benchmark.py          — CLI entry point
config.yaml           — models, API URL, judge model, timeout, temperature
tasks.yaml            — all 28 task definitions
benchmarks/
  ollama_client.py    — Ollama /api/generate client
  llamacpp_client.py  — llama.cpp /v1/chat/completions client
  runner.py           — orchestrates runs, prints live progress
  evaluators.py       — exact_match, contains, regex, llm_judge, python_tests
  sandbox_harness.py  — runs model-written code for python_tests (inside bubblewrap)
  scoring.py          — aggregates pass/fail into per-model/category scores
  reporter.py         — generates markdown reports
scripts/
  run_llamacpp_suite.py — unattended download → llama-server → benchmark loop (records VRAM)
  repeat_task.py      — repeat one task N times per suite model (1× T=0 + N× T=0.7)
llamacpp_suite.yaml   — model list (HF repo + GGUF files) and llama-server args for the suite
results/              — raw JSON results per run (+ llamacpp_vram.json)
reports/              — markdown reports per run
```

## Usage

```bash
# Run all models from config.yaml
python benchmark.py

# Run specific models
python benchmark.py --models qwen3.5:9b glm-4.7-flash:latest

# Run specific categories only
python benchmark.py --tasks coding math

# Use a different config (e.g. llama.cpp backend)
python benchmark.py --config config_qwen3coder.yaml

# Re-render a report from saved results
python benchmark.py --report-only results/run_X.json

# Merge a new model into an existing run
python benchmark.py --models new-model --merge-into results/run_X.json
```

## llama.cpp backend

Set `api_type: llamacpp` in your config to benchmark models served via `llama-server` instead of Ollama. See `config_qwen3coder.yaml` for an example.

### Unattended llama.cpp suite

`scripts/run_llamacpp_suite.py` benchmarks every model in `llamacpp_suite.yaml` one after another without supervision:

1. downloads the GGUF file(s) straight from Hugging Face (resumable `curl`, retried; later models download while earlier ones are being benchmarked),
2. starts `llama-server` (default `-ngl auto` + `--fit on`, so models larger than VRAM spill MoE experts to system RAM),
3. runs `benchmark.py` against it — the model is its own `llm_judge`,
4. records VRAM use (baseline-subtracted, from amdgpu sysfs) to `results/llamacpp_vram.json`,
5. stops the server and chains the next model in with `--merge-into`, ending with one combined results file + report.

A model that fails to download, load or run is logged and skipped. Logs go to `logs/`.

```bash
# full run, detached so it survives the terminal closing
setsid nohup python scripts/run_llamacpp_suite.py > logs/suite.stdout 2>&1 &

python scripts/run_llamacpp_suite.py --only gemma minicpm   # subset (substring match)
python scripts/run_llamacpp_suite.py --download-only        # just fetch the GGUFs
python scripts/run_llamacpp_suite.py --vram-only            # re-measure VRAM, no benchmark
```

---

## Results

All models benchmarked on 28 tasks (5 categories) on a single **AMD Instinct MI50 (gfx906, 32 GB)**. Scores reflect best run per model. Latency and tok/s are generation-only averages (llama.cpp `timings.predicted_ms`; Ollama `total_duration`). Total runtime is the wall-clock time to work through all 28 tasks, including timeouts and `llm_judge` calls (excludes model download/load in the llama.cpp suite). VRAM is the peak during the benchmark at 32K context (llama.cpp suite only; not recorded for the March runs).

### Grand summary

| Model                              | Run      | Backend   | Score     | Pass  | Avg Latency | Tok/s | Total runtime | VRAM (peak) | Math | Reasoning | Coding | Knowledge | Instruction |
| ---------------------------------- | -------- | --------- | --------- | ----- | ----------- | ----- | ------------- | ----------- | ---- | --------- | ------ | --------- | ----------- |
| minicpm5-15b-a2.5b (Q8_0)          | Dec 2026 | llama.cpp | **100%**  | 28/28 | 1.05s       | 110.9 | 33s           | 16.0 GiB    | 6/6  | 6/6       | 5/5    | 6/6       | 5/5         |
| qwen4-35b-a3b (UD-Q4_K_M)          | Dec 2026 | llama.cpp | **100%**  | 28/28 | 1.47s       | 58.7  | 52s           | 22.6 GiB ¹  | 6/6  | 6/6       | 5/5    | 6/6       | 5/5         |
| gemma-4-26b-a4b (UD-Q4_K_XL)       | Dec 2026 | llama.cpp | **100%**  | 28/28 | 3.20s       | 80.5  | 1m 41s        | 17.3 GiB    | 6/6  | 6/6       | 5/5    | 6/6       | 5/5         |
| inkling-2-mini (UD-Q4_K_XL)        | Dec 2026 | llama.cpp | 96.4%     | 27/28 | 3.09s       | 41.9  | 2m 08s        | 17.8 GiB    | 6/6  | 6/6       | 5/5    | 6/6       | 4/5         |
| qwen3.8-27b (UD-Q4_K_XL)           | Dec 2026 | llama.cpp | 96.4%     | 27/28 | 3.98s       | 25.6  | 2m 15s        | 18.1 GiB    | 6/6  | 6/6       | 5/5    | 6/6       | 4/5         |
| qwen3.6-35b-a3b (UD-Q4_K_XL)       | Dec 2026 | llama.cpp | 96.4%     | 27/28 | 8.10s       | 83.6  | 8m 55s        | 21.5 GiB    | 6/6  | 6/6       | 4/5    | 6/6       | 5/5         |
| qwen3.5:27b                        | Mar 2026 | Ollama    | 96.4%     | 27/28 | 51.4s       | 18.8  | 29m 36s       | —           | 6/6  | 6/6       | 4/5    | 6/6       | 5/5         |
| qwen3-vl:32b                       | Mar 2026 | Ollama    | 96.4%     | 27/28 | 19.3s       | 19.7  | 15m 19s       | —           | 6/6  | 6/6       | 5/5    | 6/6       | 4/5         |
| qwen3.5:9b                         | Mar 2026 | Ollama    | 92.9%     | 26/28 | 13.1s       | 52.7  | 16m 49s       | —           | 6/6  | 6/6       | 3/5    | 6/6       | 5/5         |
| qwen3-coder-next (80B IQ2_XS)      | Mar 2026 | llama.cpp | 92.9%     | 26/28 | 0.64s       | 47.6  | 30s           | —           | 6/6  | 6/6       | 5/5    | 4/6       | 5/5         |
| glm-4.7-flash                      | Mar 2026 | Ollama    | 89.3%     | 25/28 | 6.9s        | 56.3  | 4m 23s        | —           | 6/6  | 6/6       | 5/5    | 4/6       | 4/5         |
| qwen3.5:35b                        | Mar 2026 | Ollama    | 89.3%     | 25/28 | 17.2s       | 44.9  | 23m 30s       | —           | 6/6  | 6/6       | 3/5    | 6/6       | 4/5         |
| qwen3-coder (30B Q4_K_XL)          | Mar 2026 | llama.cpp | 89.3%     | 25/28 | 0.23s       | 101.1 | 11s           | —           | 6/6  | 6/6       | 5/5    | 4/6       | 4/5         |

¹ The Qwen4 GGUF is 32.8 GiB — larger than the card. llama.cpp's `--fit` keeps 22.6 GiB on the GPU and the remaining MoE experts in system RAM; it still runs at ~59 tok/s.

Full December run: [`results/run_2026-12-06T01-45-49.json`](results/run_2026-12-06T01-45-49.json) / [`reports/report_2026-12-06T01-45-49.md`](reports/report_2026-12-06T01-45-49.md). VRAM detail (loaded vs. peak, GGUF size): [`results/llamacpp_vram.json`](results/llamacpp_vram.json).

### December 2026 run (llama.cpp, latest models)

Built from llama.cpp master `7258196bf` (2026-12-05) with `GGML_HIP=ON`, `GPU_TARGETS=gfx906`, ROCm 10.2. GGUFs from Hugging Face (Unsloth quants unless noted); server args: `--jinja --ctx-size 32768 --flash-attn on --parallel 1`, temperature 0.

| Model              | Released   | HF repo                                                                                      | Quant      | GGUF size | VRAM loaded | VRAM peak |
| ------------------ | ---------- | -------------------------------------------------------------------------------------------- | ---------- | --------- | ----------- | --------- |
| Qwen4-35B-A3B      | 2026-12-03 | [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)                | UD-Q4_K_M  | 32.8 GiB  | 22.4 GiB    | 22.6 GiB  |
| MiniCPM5-15B-A2.5B | 2026-11-18 | [openbmb/MiniCPM5-15B-A2.5B-GGUF](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-GGUF)      | Q8_0       | 14.9 GiB  | 15.9 GiB    | 16.0 GiB  |
| Inkling-2-Mini     | 2026-11-17 | [unsloth/Inkling-2-Mini-GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF)              | UD-Q4_K_XL | 16.4 GiB  | 17.7 GiB    | 17.8 GiB  |
| Qwen3.8-27B        | 2026-08-05 | [unsloth/Qwen3.8-27B-GGUF](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)                    | UD-Q4_K_XL | 16.5 GiB  | 18.0 GiB    | 18.1 GiB  |
| Qwen3.6-35B-A3B    | 2026-04-15 | [unsloth/Qwen3.6-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF)            | UD-Q4_K_XL | 20.8 GiB  | 21.4 GiB    | 21.5 GiB  |
| gemma-4-26B-A4B-it | 2026-04    | [unsloth/gemma-4-26B-A4B-it-GGUF](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF)      | UD-Q4_K_XL | 15.8 GiB  | 17.2 GiB    | 17.3 GiB  |

Considered but skipped: GLM-5.3-Flash (320B) and DeepSeek-V4.1-Flash (750B) are far beyond 32 GB VRAM + 31 GB RAM; GigaChat4-37B-A4B has no llama.cpp support yet.

### Palindrome deep-dive: does the code actually work?

`coding_palindrome_check` used to pass on a regex for `def is_palindrome(s)` — an empty function body would have passed. It now uses the **`python_tests`** evaluator: the code from the answer is executed in a [bubblewrap](https://github.com/containers/bubblewrap) sandbox (read-only filesystem, no network, private `/tmp`, 1 GiB memory / 20s CPU cap, 2s per test case) and `is_palindrome` is called on 15 cases (`"Racecar"`, `"Noon"`, `""`, `"abca"`, `"123"`, …). The prompt only says "ignore case", so no scored case depends on spaces/punctuation; two unscored cases (`"A man, a plan, a canal: Panama"`, `"nurses run"`) record whether a model also strips them.

**1. Stored answers re-scored by execution** (no re-run): every answer that passed the old regex — all 7 March models and 5 of the 6 December models — also passes all 15 tests, so earlier scores stand. Only qwen3-vl:32b also normalises punctuation/spaces. qwen3.6-35b-a3b has no answer to test (300s timeout).

**2. Repeated runs** — `python scripts/repeat_task.py coding_palindrome_check`: 1 run at T=0 plus 5 at T=0.7 per model ([`results/repeat_coding_palindrome_check_2026-12-06T01-59-51.json`](results/repeat_coding_palindrome_check_2026-12-06T01-59-51.json)):

| Model                        | Passed (15/15 tests) | Median latency | Notes |
| ---------------------------- | -------------------- | -------------- | ----- |
| minicpm5-15b-a2.5b (Q8_0)    | 6/6                  | 1.6s           | |
| qwen4-35b-a3b (UD-Q4_K_M)    | 6/6                  | 4.1s           | |
| gemma-4-26b-a4b (UD-Q4_K_XL) | 6/6                  | 4.3s           | |
| inkling-2-mini (UD-Q4_K_XL)  | 6/6                  | 6.3s           | |
| qwen3.8-27b (UD-Q4_K_XL)     | 5/6                  | 8.0s           | one T=0.7 run forgot to lower-case: `is_palindrome("Racecar")` → `False` (11/15) — valid code the old regex would have passed |
| qwen3.6-35b-a3b (UD-Q4_K_XL) | 0/1                  | —              | runaway generation again on the T=0 run (no answer after ~140s, killed); remaining 5 runs skipped |

Takeaway: qwen3.6-35b-a3b's runaway on this prompt is reproducible, not a one-off; qwen3.8-27b is correct at T=0 but not perfectly robust under sampling. The other `coding_*` tasks (`fizzbuzz`, `reverse_string`, `fibonacci`, `list_comprehension`) still only check the signature/a substring and are candidates for `python_tests` too.

### Notes

- **The suite is close to saturated.** Three December models score 28/28 and the other three lose one task each — two of those three misses are evaluator strictness, not wrong answers. The tasks now mostly separate models on speed and VRAM; harder tasks are needed to rank the top tier.
- **minicpm5-15b-a2.5b** — best all-round result on this card: perfect score, fastest (111 tok/s, 1.05s avg) and the smallest footprint (16 GiB at Q8_0, leaving half the card free).
- **qwen4-35b-a3b** — perfect score and very terse answers (lowest latency of the larger models) despite being bigger than VRAM; partial CPU offload costs little because only 3B parameters are active per token.
- **gemma-4-26b-a4b** — perfect score at 80 tok/s in 17 GiB; a strong non-Qwen option.
- **qwen3.8-27b / inkling-2-mini** — the only miss for both is `instruction_json_output`: they returned valid compact JSON (`{"name":"Alice","age":30}`) but the evaluator substring-matches `"name": "Alice"` with a space. Effectively 28/28. Qwen3.8-27B is dense, hence the lowest tok/s (25.6).
- **qwen3.6-35b-a3b** — fast tokens (84 tok/s) but verbose: highest average latency of the December runs, and it hit the 300s timeout on `coding_palindrome_check` (runaway generation, same pattern as qwen3.5:27b in March).
- **Self-judging:** in the llama.cpp runs each model is its own `llm_judge` (3 of 28 tasks). Verdicts were spot-checked and look correct, but treat those three tasks with that in mind.
- **qwen3.5:27b / qwen3-vl:32b** (March) — top March scores but slow; qwen3.5:27b has a known runaway generation issue on some coding tasks (timeouts at 300s).
- **qwen3-coder-next (80B MoE)** (March) — matches the 9B score at near-zero latency (0.64s avg). Knowledge failures (`speed_of_light`, `dna_bases`) appear to be a formatting issue with this eval rather than model capability.
- **qwen3-coder (30B MoE)** (March) — 101 tok/s, lowest latency of the March runs. Same knowledge blind spots as the 80B coder.
- **qwen3.5:9b** (March) — best Ollama model for speed/quality tradeoff; beats the 35B on score. Coding failures are timeouts, not wrong answers.
- **glm-4.7-flash** (March) — fastest Ollama model (6.9s avg), clean coding sweep, no timeouts.

### Backends

| Backend   | Models                                          | API                                         |
| --------- | ----------------------------------------------- | ------------------------------------------- |
| Ollama    | glm-4.7-flash, qwen3.5:9b/27b/35b, qwen3-vl:32b | `http://localhost:11434/api/generate`       |
| llama.cpp | qwen3-coder (30B), qwen3-coder-next (80B); all December 2026 models | `http://localhost:8002/v1/chat/completions` |
