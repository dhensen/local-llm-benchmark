"""Orchestrates benchmark runs across models and tasks."""

import sys
import time
from datetime import datetime, timezone

from benchmarks import ollama_client, llamacpp_client, evaluators


def _client(config: dict):
    if config.get("api_type") == "llamacpp":
        return llamacpp_client, llamacpp_client.LlamaCppError
    return ollama_client, ollama_client.OllamaError


def run_benchmark(models: list[str], tasks: list[dict], config: dict) -> list[dict]:
    """Run all tasks against all models. Returns flat list of result dicts."""
    run_id = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H-%M-%S")
    results = []
    total = len(models) * len(tasks)
    n = 0

    for model in models:
        print(f"\n{'━' * 60}")
        print(f"  Model: {model}")
        print(f"{'━' * 60}")

        for task in tasks:
            n += 1
            task_id = task["id"]
            category = task["category"]
            prompt = task["prompt"]
            system = task.get("system_prompt")
            temperature = task.get("temperature_override", config.get("temperature", 0.0))

            prefix = f"[{n:>3}/{total}] {category}/{task_id}"
            print(f"  {prefix} ... ", end="", flush=True)

            timestamp = datetime.now(timezone.utc).isoformat()
            t0 = time.monotonic()
            error = None
            response_text = ""
            passed = False
            detail = ""
            latency = None
            tps = None
            eval_tokens = None

            client, ClientError = _client(config)
            try:
                raw = client.generate(
                    model=model,
                    prompt=prompt,
                    system=system,
                    temperature=temperature,
                    timeout=config.get("timeout_seconds", 120),
                    api_base=config.get("ollama_api_base", "http://localhost:11434"),
                )
                response_text = raw.get("response", "")
                latency = raw.get("latency_seconds")
                tps = raw.get("tokens_per_second")
                eval_tokens = raw.get("eval_count")

                passed, detail = evaluators.evaluate(response_text, task, config)

            except ClientError as e:
                error = str(e)
                print(f"ERROR: {e}", file=sys.stderr)
            except Exception as e:
                error = f"Unexpected error: {e}"
                print(f"ERROR: {e}", file=sys.stderr)

            wall_seconds = time.monotonic() - t0

            status = "PASS" if passed else ("ERROR" if error else "FAIL")
            tps_str = f"{tps:.1f} tok/s" if tps else "—"
            lat_str = f"{latency:.2f}s" if latency else "—"
            print(f"{status}  ({lat_str}, {tps_str})")

            results.append(
                {
                    "run_id": run_id,
                    "model": model,
                    "task_id": task_id,
                    "category": category,
                    "prompt": prompt,
                    "response": response_text,
                    "passed": passed,
                    "evaluator": task.get("evaluator"),
                    "detail": detail,
                    "latency_seconds": latency,
                    "wall_seconds": wall_seconds,
                    "tokens_per_second": tps,
                    "eval_token_count": eval_tokens,
                    "error": error,
                    "timestamp": timestamp,
                }
            )

    return results
