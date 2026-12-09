"""Generate markdown benchmark reports."""

from datetime import datetime, timezone

from benchmarks.scoring import format_duration, total_runtime


def generate_report(run_data: dict) -> str:
    """Render a markdown report from a complete run data dict."""
    run_id = run_data["run_id"]
    started_at = run_data.get("started_at", "")
    finished_at = run_data.get("finished_at", "")
    results = run_data["results"]
    scores = run_data["scores"]

    models = scores["models"]
    categories = scores["categories"]
    per_model = scores["per_model"]
    task_pass_rates = scores["task_pass_rates"]

    lines = []

    # Header
    lines.append(f"# Benchmark Report — {run_id.replace('T', ' ').replace('-', ':', 2)}")
    lines.append("")
    if started_at and finished_at:
        lines.append(f"**Started:** {started_at}  ")
        lines.append(f"**Finished:** {finished_at}")
        lines.append("")

    # Summary table
    lines.append("## Summary")
    lines.append("")

    cat_headers = " | ".join(f"{_fmt_cat(c)}" for c in categories)
    header = f"| Model | Overall | {cat_headers} | Avg Latency | Avg Tok/s | Total Runtime |"
    sep = f"|{'|'.join(['---'] * (len(categories) + 5))}|"
    lines.append(header)
    lines.append(sep)

    # Sort models by overall score descending
    sorted_models = sorted(
        models,
        key=lambda m: per_model[m]["overall"]["score"],
        reverse=True,
    )

    for model in sorted_models:
        ms = per_model[model]
        overall = ms["overall"]
        overall_str = f"{overall['score']*100:.1f}% ({overall['passed']}/{overall['total']})"

        cat_cells = []
        for cat in categories:
            cs = ms["by_category"].get(cat)
            if cs:
                cat_cells.append(f"{cs['score']*100:.0f}% ({cs['passed']}/{cs['total']})")
            else:
                cat_cells.append("—")

        lat = overall.get("avg_latency")
        tps = overall.get("avg_tokens_per_sec")
        lat_str = f"{lat:.2f}s" if lat is not None else "—"
        tps_str = f"{tps:.1f}" if tps is not None else "—"

        # Recomputed from the raw results so runs saved before the field existed get it too
        runtime_str = format_duration(total_runtime([r for r in results if r["model"] == model]))

        cat_str = " | ".join(cat_cells)
        lines.append(f"| `{model}` | **{overall_str}** | {cat_str} | {lat_str} | {tps_str} | {runtime_str} |")

    lines.append("")
    lines.append("Total Runtime is wall-clock time for all of a model's tasks, including timeouts and judge calls.")
    lines.append("")

    # Per-category task breakdown
    lines.append("## Task Results")
    lines.append("")

    for cat in categories:
        lines.append(f"### {_fmt_cat(cat)}")
        lines.append("")

        cat_tasks = list(dict.fromkeys(
            r["task_id"] for r in results if r["category"] == cat
        ))

        model_header = " | ".join(f"`{m}`" for m in models)
        lines.append(f"| Task | {model_header} |")
        lines.append(f"|{'|'.join(['---'] * (len(models) + 1))}|")

        for task_id in cat_tasks:
            task_results_by_model = {
                r["model"]: r for r in results if r["task_id"] == task_id
            }
            cells = []
            for model in models:
                r = task_results_by_model.get(model)
                if r is None:
                    cells.append("—")
                elif r.get("error"):
                    cells.append("ERROR")
                elif r["passed"]:
                    cells.append("PASS")
                else:
                    cells.append("FAIL")
            cells_str = " | ".join(cells)
            lines.append(f"| `{task_id}` | {cells_str} |")

        lines.append("")

    # Per-model failure details
    lines.append("## Failure Details")
    lines.append("")

    for model in sorted_models:
        model_results = [r for r in results if r["model"] == model]
        failures = [r for r in model_results if not r["passed"]]

        overall = per_model[model]["overall"]
        lines.append(f"### `{model}` — {overall['score']*100:.1f}% ({overall['passed']}/{overall['total']})")
        lines.append("")

        if not failures:
            lines.append("All tasks passed.")
        else:
            for r in failures:
                if r.get("error"):
                    lines.append(f"- **`{r['task_id']}`** — ERROR: {r['error']}")
                else:
                    detail = r.get("detail", "")
                    prompt_snip = r["prompt"][:80].replace("\n", " ")
                    resp_snip = r["response"][:120].replace("\n", " ") if r["response"] else "(empty)"
                    lines.append(f"- **`{r['task_id']}`**")
                    lines.append(f"  - Prompt: *{prompt_snip}{'…' if len(r['prompt']) > 80 else ''}*")
                    lines.append(f"  - Response: `{resp_snip}{'…' if len(r['response']) > 120 else ''}`")
                    if detail:
                        lines.append(f"  - Detail: {detail}")

        lines.append("")

    # Hardest tasks (failed by most models)
    lines.append("## Task Difficulty")
    lines.append("")
    lines.append("Tasks sorted by pass rate (hardest first):")
    lines.append("")
    lines.append("| Task | Pass Rate | Models Passed |")
    lines.append("|---|---|---|")

    sorted_tasks = sorted(
        task_pass_rates.items(),
        key=lambda x: x[1]["passed"] / x[1]["total"] if x[1]["total"] else 0,
    )
    for task_id, tpr in sorted_tasks:
        rate = f"{tpr['passed']}/{tpr['total']}"
        passed_models = ", ".join(f"`{m}`" for m in tpr["models_passed"]) or "none"
        lines.append(f"| `{task_id}` | {rate} | {passed_models} |")

    lines.append("")
    lines.append("---")
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    lines.append(f"*Generated by ollama-model-benchmark on {now} · Run ID: `{run_id}`*")

    return "\n".join(lines) + "\n"


def _fmt_cat(category: str) -> str:
    return category.replace("_", " ").title()
