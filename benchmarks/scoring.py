"""Aggregate raw results into scores by model and category."""


def compute_scores(results: list[dict]) -> dict:
    """Compute per-model, per-category scores from a flat list of result dicts."""
    models = list(dict.fromkeys(r["model"] for r in results))
    categories = list(dict.fromkeys(r["category"] for r in results))
    task_ids = list(dict.fromkeys(r["task_id"] for r in results))

    per_model = {}
    for model in models:
        model_results = [r for r in results if r["model"] == model]

        overall = _score_group(model_results)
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
