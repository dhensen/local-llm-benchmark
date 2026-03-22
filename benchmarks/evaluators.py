"""Evaluator functions: each returns True (pass) or False (fail)."""

import re
from benchmarks import ollama_client, llamacpp_client


def _client(config: dict):
    if config.get("api_type") == "llamacpp":
        return llamacpp_client, llamacpp_client.LlamaCppError
    return ollama_client, ollama_client.OllamaError


def _eval_exact_match(response: str, task: dict, config: dict) -> tuple[bool, str]:
    expected = task["expected"]
    actual = response.strip()
    passed = actual.lower() == expected.lower()
    detail = f"expected={repr(expected)}, got={repr(actual)}" if not passed else ""
    return passed, detail


def _eval_contains(response: str, task: dict, config: dict) -> tuple[bool, str]:
    expected = task["expected"]
    passed = expected.lower() in response.lower()
    detail = f"substring {repr(expected)} not found in response" if not passed else ""
    return passed, detail


def _eval_regex(response: str, task: dict, config: dict) -> tuple[bool, str]:
    pattern = task["pattern"]
    match = re.search(pattern, response, re.MULTILINE | re.DOTALL)
    passed = match is not None
    detail = f"pattern {repr(pattern)} did not match" if not passed else ""
    return passed, detail


def _eval_llm_judge(response: str, task: dict, config: dict) -> tuple[bool, str]:
    judge_model = config.get("judge_model")
    if not judge_model:
        return False, "No judge_model configured"

    judge_prompt = task["judge_prompt"].format(response=response)

    client, ClientError = _client(config)
    try:
        result = client.generate(
            model=judge_model,
            prompt=judge_prompt,
            system="You are a strict evaluator. Answer only 'pass' or 'fail'.",
            temperature=0.0,
            timeout=config.get("timeout_seconds", 60),
            api_base=config.get("ollama_api_base", "http://localhost:11434"),
        )
        judge_response = result["response"].strip().lower()
        passed = "pass" in judge_response
        detail = f"judge ({judge_model}) said: {repr(result['response'].strip())}"
        return passed, detail
    except ClientError as e:
        return False, f"Judge call failed: {e}"


_EVALUATORS = {
    "exact_match": _eval_exact_match,
    "contains": _eval_contains,
    "regex": _eval_regex,
    "llm_judge": _eval_llm_judge,
}


def evaluate(response: str, task: dict, config: dict) -> tuple[bool, str]:
    """Dispatch to the appropriate evaluator.

    Returns (passed: bool, detail: str).
    detail is an explanation string (non-empty only on failure or for llm_judge).
    """
    evaluator_name: str = task["evaluator"]
    if evaluator_name not in _EVALUATORS:
        raise ValueError(f"Unknown evaluator: {repr(evaluator_name)}")
    return _EVALUATORS[evaluator_name](response, task, config)
