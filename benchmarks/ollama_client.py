"""HTTP client for the Ollama API."""

import requests


class OllamaError(Exception):
    pass


def generate(
    model: str,
    prompt: str,
    system: str | None,
    temperature: float,
    timeout: int,
    api_base: str,
) -> dict:
    """Call /api/generate and return the response dict.

    Returns a dict with at least:
        response         (str)   - the model's text output
        eval_count       (int)   - number of output tokens
        eval_duration    (int)   - nanoseconds spent generating tokens
        total_duration   (int)   - total end-to-end nanoseconds
        tokens_per_second (float | None)
        latency_seconds  (float)
    """
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": temperature},
    }
    if system:
        payload["system"] = system

    try:
        resp = requests.post(
            f"{api_base}/api/generate",
            json=payload,
            timeout=timeout,
        )
    except requests.ConnectionError:
        raise OllamaError(
            f"Could not connect to Ollama at {api_base}. Is it running?"
        )
    except requests.Timeout:
        raise OllamaError(
            f"Request timed out after {timeout}s (model={model})"
        )

    if resp.status_code != 200:
        raise OllamaError(
            f"Ollama returned HTTP {resp.status_code}: {resp.text[:200]}"
        )

    data = resp.json()

    eval_count = data.get("eval_count", 0)
    eval_duration = data.get("eval_duration", 0)
    total_duration = data.get("total_duration", 0)

    if eval_duration and eval_duration > 0:
        tokens_per_second = eval_count / (eval_duration / 1_000_000_000)
    else:
        tokens_per_second = None

    latency_seconds = total_duration / 1_000_000_000 if total_duration else None

    data["tokens_per_second"] = tokens_per_second
    data["latency_seconds"] = latency_seconds
    return data


def list_local_models(api_base: str) -> list[str]:
    """Return list of model name strings available locally."""
    try:
        resp = requests.get(f"{api_base}/api/tags", timeout=10)
    except requests.ConnectionError:
        raise OllamaError(
            f"Could not connect to Ollama at {api_base}. Is it running?"
        )
    if resp.status_code != 200:
        raise OllamaError(f"Ollama /api/tags returned HTTP {resp.status_code}")
    return [m["name"] for m in resp.json().get("models", [])]
