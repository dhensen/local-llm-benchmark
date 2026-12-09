"""Aggregate raw results into scores by model and category."""

import re
from datetime import datetime

_TIMEOUT_RE = re.compile(r"timed out after (\d+(?:\.\d+)?)s")


def compute_scores(results: list[dict]) -> dict:
    """Compute per-model, per-category scores from a flat list of result dicts."""
    models = list(dict.fromkeys(r["model"] for r in results))
    categories = list(dict.fromkeys(r["category"] for r in results))
    task_ids = list(dict.fromkeys(r["task_id"] for r in results))

    per_model = {}
    for model in models:
        model_results = [r for r in results if r["model"] == model]

        overall = _score_group(model_results)
        overall["total_runtime"] = total_runtime(model_results)
        by_category = {}
        for cat in categories:
            cat_results = [r for r in model_results if r["category"] == cat]
            if cat_results:
                by_category[cat] = _score_group(cat_results)

        per_model[model] = {
            "overall": overall,
            "by_category": by_category,
        }

    # Task-level pass rates across all models
    task_pass_rates = {}
    for task_id in task_ids:
        task_results = [r for r in results if r["task_id"] == task_id]
        passed_models = [r["model"] for r in task_results if r["passed"]]
        task_pass_rates[task_id] = {
            "passed": len(passed_models),
            "total": len(task_results),
            "models_passed": passed_models,
        }

    return {
        "per_model": per_model,
        "task_pass_rates": task_pass_rates,
        "categories": categories,
        "models": models,
    }


def _score_group(results: list[dict]) -> dict:
    total = len(results)
    passed = sum(1 for r in results if r["passed"])
    score = passed / total if total > 0 else 0.0

    latencies = [r["latency_seconds"] for r in results if r["latency_seconds"] is not None]
    tps_values = [r["tokens_per_second"] for r in results if r["tokens_per_second"] is not None]

    return {
        "passed": passed,
        "total": total,
        "score": score,
        "avg_latency": sum(latencies) / len(latencies) if latencies else None,
        "avg_tokens_per_sec": sum(tps_values) / len(tps_values) if tps_values else None,
    }


def total_runtime(model_results: list[dict]) -> float | None:
    """Wall-clock seconds one model spent on its tasks, timeouts and judge calls included.

    Uses the per-task `wall_seconds` the runner records. Results from before that
    field existed are reconstructed from the task start timestamps: a task lasted
    until the next one started; the last task falls back to its reported latency,
    or to the timeout it hit.
    """
    if not model_results:
        return None
    ordered = sorted(model_results, key=lambda r: r.get("timestamp") or "")
    total = 0.0
    for i, r in enumerate(ordered):
        wall = r.get("wall_seconds")
        if wall is None:
            nxt = ordered[i + 1] if i + 1 < len(ordered) else None
            if nxt and nxt.get("run_id") == r.get("run_id") and r.get("timestamp") and nxt.get("timestamp"):
                wall = (
                    datetime.fromisoformat(nxt["timestamp"])
                    - datetime.fromisoformat(r["timestamp"])
                ).total_seconds()
            elif r.get("latency_seconds") is not None:
                wall = r["latency_seconds"]
            else:
                m = _TIMEOUT_RE.search(r.get("error") or "")
                if not m:
                    return None
                wall = float(m.group(1))
        total += wall
    return total


def format_duration(seconds: float | None) -> str:
    """Render seconds as e.g. '41s', '8m 38s' or '1h 02m'."""
    if seconds is None:
        return "—"
    s = round(seconds)
    if s < 60:
        return f"{s}s"
    if s < 3600:
        return f"{s // 60}m {s % 60:02d}s"
    return f"{s // 3600}h {s % 3600 // 60:02d}m"
