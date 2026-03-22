# Local LLM Benchmark

A lightweight benchmarking framework for evaluating local LLMs on a fixed set of tasks across five categories. Supports both [Ollama](https://ollama.com) and [llama.cpp](https://github.com/ggml-org/llama.cpp) backends.

## What it does

Runs 28 tasks across 5 categories against one or more models, evaluates responses automatically, and produces a scored report. Designed for reproducibility: temperature is fixed at 0.0 and all tasks have deterministic expected outputs or an LLM judge.

**Task categories (28 total):**

| Category              | Tasks | Evaluator              |
| --------------------- | ----- | ---------------------- |
| Math                  | 6     | exact match / regex    |
| Reasoning             | 6     | contains / llm_judge   |
| Coding                | 5     | regex / llm_judge      |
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
  evaluators.py       — exact_match, contains, regex, llm_judge
  scoring.py          — aggregates pass/fail into per-model/category scores
  reporter.py         — generates markdown reports
results/              — raw JSON results per run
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

---

## Results

All models benchmarked on 28 tasks (5 categories). Scores reflect best run per model. Latency and tok/s are generation-only averages (llama.cpp `timings.predicted_ms`; Ollama `total_duration`).

### Grand summary

| Model                         | Score     | Pass  | Avg Latency | Tok/s | Math | Reasoning | Coding | Knowledge | Instruction |
| ----------------------------- | --------- | ----- | ----------- | ----- | ---- | --------- | ------ | --------- | ----------- |
| qwen3.5:27b                   | **96.4%** | 27/28 | 51.4s       | 18.8  | 6/6  | 6/6       | 4/5    | 6/6       | 5/5         |
| qwen3-vl:32b                  | **96.4%** | 27/28 | 19.3s       | 19.7  | 6/6  | 6/6       | 5/5    | 6/6       | 4/5         |
| qwen3.5:9b                    | 92.9%     | 26/28 | 13.1s       | 52.7  | 6/6  | 6/6       | 3/5    | 6/6       | 5/5         |
| qwen3-coder-next (80B IQ2_XS) | 92.9%     | 26/28 | 0.64s       | 47.6  | 6/6  | 6/6       | 5/5    | 4/6       | 5/5         |
| glm-4.7-flash                 | 89.3%     | 25/28 | 6.9s        | 56.3  | 6/6  | 6/6       | 5/5    | 4/6       | 4/5         |
| qwen3.5:35b                   | 89.3%     | 25/28 | 17.2s       | 44.9  | 6/6  | 6/6       | 3/5    | 6/6       | 4/5         |
| qwen3-coder (30B Q4_K_XL)     | 89.3%     | 25/28 | 0.23s       | 101.1 | 6/6  | 6/6       | 5/5    | 4/6       | 4/5         |

### Notes

- **qwen3.5:27b / qwen3-vl:32b** — top scores but slow; qwen3.5:27b has a known runaway generation issue on some coding tasks (timeouts at 300s).
- **qwen3-coder-next (80B MoE)** — matches the 9B score at near-zero latency (0.64s avg). Runs via llama.cpp on an AMD Instinct MI50 (32GB). Knowledge failures (`speed_of_light`, `dna_bases`) appear to be a formatting issue with this eval rather than model capability.
- **qwen3-coder (30B MoE)** — fastest raw throughput at 101 tok/s. Lowest latency overall. Same knowledge blind spots as the 80B coder.
- **qwen3.5:9b** — best Ollama model for speed/quality tradeoff; beats the 35B on score. Coding failures are timeouts, not wrong answers.
- **glm-4.7-flash** — fastest Ollama model (6.9s avg), clean coding sweep, no timeouts.

### Backends

| Backend   | Models                                          | API                                         |
| --------- | ----------------------------------------------- | ------------------------------------------- |
| Ollama    | glm-4.7-flash, qwen3.5:9b/27b/35b, qwen3-vl:32b | `http://localhost:11434/api/generate`       |
| llama.cpp | qwen3-coder (30B), qwen3-coder-next (80B)       | `http://localhost:8002/v1/chat/completions` |
