"""Evaluator functions: each returns True (pass) or False (fail)."""

import json
import re
import resource
import shutil
import subprocess
import tempfile
from pathlib import Path

from benchmarks import ollama_client, llamacpp_client

_HARNESS = Path(__file__).with_name("sandbox_harness.py")
_CODE_BLOCK = re.compile(r"```(?:python|py)?[ \t]*\n(.*?)```", re.DOTALL | re.IGNORECASE)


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


def extract_code(response: str) -> str:
    """Python code from a response: all fenced blocks joined, else the raw text."""
    blocks = _CODE_BLOCK.findall(response)
    return "\n\n".join(blocks) if blocks else response


def _limit_resources():
    resource.setrlimit(resource.RLIMIT_AS, (1 << 30, 1 << 30))  # 1 GiB address space
    resource.setrlimit(resource.RLIMIT_CPU, (20, 20))


def run_python_tests(response: str, task: dict) -> dict:
    """Execute model-written code in a sandbox and run task["tests"] against it.

    The code runs under bubblewrap: read-only filesystem, no network, private /tmp,
    with CPU, memory and wall-clock limits. Returns the harness JSON plus "passed"/"total".
    """
    if not shutil.which("bwrap"):
        raise RuntimeError("python_tests evaluator needs bubblewrap (bwrap) for sandboxing")
    with tempfile.TemporaryDirectory(prefix="bench_sandbox_") as work:
        (Path(work) / "solution.py").write_text(extract_code(response))
        (Path(work) / "cases.json").write_text(json.dumps({
            "function": task["function"],
            "tests": task["tests"],
            "info_tests": task.get("info_tests", []),
        }))
        cmd = ["bwrap", "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc",
               "--tmpfs", "/tmp", "--dir", "/tmp/work", "--bind", work, "/tmp/work",
               "--chdir", "/tmp/work", "--unshare-all", "--die-with-parent", "--new-session",
               "python3", "-I", str(_HARNESS), "solution.py", "cases.json"]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30,
                                  preexec_fn=_limit_resources)
        except subprocess.TimeoutExpired:
            return {"loaded": False, "error": "sandbox timed out", "tests": [],
                    "info_tests": [], "passed": 0, "total": len(task["tests"])}
    try:
        result = json.loads(proc.stdout.strip().splitlines()[-1])
    except (IndexError, json.JSONDecodeError):
        result = {"loaded": False, "error": f"harness crashed: {proc.stderr.strip()[-300:]}",
                  "tests": [], "info_tests": []}
    result["passed"] = sum(t["ok"] for t in result["tests"])
    result["total"] = len(task["tests"])
    return result


def _eval_python_tests(response: str, task: dict, config: dict) -> tuple[bool, str]:
    r = run_python_tests(response, task)
    if not r["loaded"]:
        return False, f"code did not load: {r['error']}"
    failed = [t for t in r["tests"] if not t["ok"]]
    if failed:
        shown = "; ".join(f"{task['function']}({', '.join(map(repr, t['args']))}) -> {t['got']}, "
                          f"expected {t['expected']!r}" for t in failed[:3])
        return False, f"{r['passed']}/{r['total']} tests passed; {shown}"
    return True, f"{r['passed']}/{r['total']} tests passed"


_EVALUATORS = {
    "exact_match": _eval_exact_match,
    "contains": _eval_contains,
    "regex": _eval_regex,
    "llm_judge": _eval_llm_judge,
    "python_tests": _eval_python_tests,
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
