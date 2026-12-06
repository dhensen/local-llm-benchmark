"""HTTP client for llama.cpp server (OpenAI-compatible /v1/chat/completions)."""

import time
import requests


class LlamaCppError(Exception):
    pass


def generate(
    model: str,
    prompt: str,
    system: str | None,
    temperature: float,
    timeout: int,
    api_base: str,
) -> dict:
    """Call /v1/chat/completions and return a response dict compatible with ollama_client.

    Returns a dict with at least:
        response          (str)         - the model's text output
        eval_count        (int | None)  - number of output tokens
        tokens_per_second (float | None)
        latency_seconds   (float)
    """
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "stream": False,
    }

    t0 = time.monotonic()
    try:
        resp = requests.post(
            f"{api_base}/v1/chat/completions",
            json=payload,
            timeout=timeout,
        )
    except requests.ConnectionError:
        raise LlamaCppError(
            f"Could not connect to llama.cpp server at {api_base}. Is it running?"
        )
    except requests.Timeout:
        raise LlamaCppError(
            f"Request timed out after {timeout}s (model={model})"
        )
    wall_seconds = time.monotonic() - t0

    if resp.status_code != 200:
        raise LlamaCppError(
            f"llama.cpp server returned HTTP {resp.status_code}: {resp.text[:200]}"
        )

    data = resp.json()

    response_text = data["choices"][0]["message"]["content"]
    usage = data.get("usage", {})
    eval_count = usage.get("completion_tokens")

    # llama.cpp includes a timings block with precise server-side stats
    timings = data.get("timings", {})
    if timings.get("predicted_per_second"):
        tokens_per_second = timings["predicted_per_second"]
    elif eval_count and wall_seconds:
        tokens_per_second = eval_count / wall_seconds
    else:
        tokens_per_second = None

    if timings.get("predicted_ms"):
        latency_seconds = timings["predicted_ms"] / 1000
    else:
        latency_seconds = wall_seconds

    return {
        "response": response_text,
        "eval_count": eval_count,
        "tokens_per_second": tokens_per_second,
        "latency_seconds": latency_seconds,
    }


def list_local_models(api_base: str) -> list[str]:
    """Return the model id(s)/alias(es) served by llama-server (/v1/models)."""
    try:
        resp = requests.get(f"{api_base}/v1/models", timeout=10)
    except requests.ConnectionError:
        raise LlamaCppError(
            f"Could not connect to llama.cpp server at {api_base}. Is it running?"
        )
    if resp.status_code != 200:
        raise LlamaCppError(f"llama.cpp /v1/models returned HTTP {resp.status_code}")
    names = []
    for m in resp.json().get("data", []):
        names.append(m["id"])
        names.extend(m.get("aliases", []) or [])
    return names
