#!/usr/bin/env python3
"""Ollama model benchmarking CLI."""

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml

from benchmarks import ollama_client, runner, scoring, reporter


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def load_tasks(path: str) -> list[dict]:
    with open(path) as f:
        data = yaml.safe_load(f)
    return data["tasks"]


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark Ollama models on defined tasks.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python benchmark.py                                   Run all models from config.yaml
  python benchmark.py --models qwen3.5:27b              Run a specific model
  python benchmark.py --tasks math reasoning            Only run math and reasoning tasks
  python benchmark.py --report-only results/run_X.json  Re-render report from saved results
  python benchmark.py --list-models                     List locally available Ollama models
        """,
    )
    parser.add_argument(
        "--models", nargs="+", metavar="MODEL",
        help="Models to benchmark (overrides config.yaml)",
    )
    parser.add_argument(
        "--tasks", nargs="+", metavar="CATEGORY",
        help="Task categories to include (e.g. math coding). Default: all",
    )
    parser.add_argument(
        "--config", default="config.yaml", metavar="FILE",
        help="Path to config file (default: config.yaml)",
    )
    parser.add_argument(
        "--tasks-file", default="tasks.yaml", metavar="FILE",
        help="Path to tasks file (default: tasks.yaml)",
    )
    parser.add_argument(
        "--report-only", metavar="RESULTS_FILE",
        help="Re-render a markdown report from a saved results JSON file",
    )
    parser.add_argument(
        "--no-report", action="store_true",
        help="Skip generating the markdown report",
    )
    parser.add_argument(
        "--list-models", action="store_true",
        help="List locally available Ollama models and exit",
    )

    args = parser.parse_args()

    # Load config
    try:
        config = load_config(args.config)
    except FileNotFoundError:
        print(f"Error: config file not found: {args.config}", file=sys.stderr)
        sys.exit(1)

    api_base = config.get("ollama_api_base", "http://localhost:11434")

    # --list-models
    if args.list_models:
        try:
            models = ollama_client.list_local_models(api_base)
            print("Locally available Ollama models:")
            for m in models:
                print(f"  {m}")
        except ollama_client.OllamaError as e:
            print(f"Error: {e}", file=sys.stderr)
            sys.exit(1)
        return

    # --report-only: just re-render a report from an existing results file
    if args.report_only:
        results_path = Path(args.report_only)
        if not results_path.exists():
            print(f"Error: results file not found: {results_path}", file=sys.stderr)
            sys.exit(1)
        with open(results_path) as f:
            run_data = json.load(f)
        report_text = reporter.generate_report(run_data)
        reports_dir = Path(config.get("reports_dir", "reports"))
        reports_dir.mkdir(parents=True, exist_ok=True)
        report_path = reports_dir / f"report_{run_data['run_id']}.md"
        report_path.write_text(report_text)
        print(f"Report written to: {report_path}")
        return

    # Determine models to run
    models_to_run = args.models if args.models else config.get("models", [])
    if not models_to_run:
        print("Error: no models specified. Set 'models' in config.yaml or use --models.", file=sys.stderr)
        sys.exit(1)

    # Validate models are available locally
    try:
        available = ollama_client.list_local_models(api_base)
    except ollama_client.OllamaError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

    missing = [m for m in models_to_run if m not in available]
    if missing:
        print(f"Error: the following models are not pulled locally: {missing}", file=sys.stderr)
        print(f"Available models: {available}", file=sys.stderr)
        print("Run: ollama pull <model>", file=sys.stderr)
        sys.exit(1)

    # Load and filter tasks
    try:
        all_tasks = load_tasks(args.tasks_file)
    except FileNotFoundError:
        print(f"Error: tasks file not found: {args.tasks_file}", file=sys.stderr)
        sys.exit(1)

    if args.tasks:
        tasks_to_run = [t for t in all_tasks if t["category"] in args.tasks]
        if not tasks_to_run:
            available_cats = sorted(set(t["category"] for t in all_tasks))
            print(f"Error: no tasks found for categories: {args.tasks}", file=sys.stderr)
            print(f"Available categories: {available_cats}", file=sys.stderr)
            sys.exit(1)
    else:
        tasks_to_run = all_tasks

    # Print run info
    print(f"\nOllama Benchmark")
    print(f"{'━' * 60}")
    print(f"  Models  : {', '.join(models_to_run)}")
    print(f"  Tasks   : {len(tasks_to_run)} tasks across "
          f"{len(set(t['category'] for t in tasks_to_run))} categories")
    print(f"  API     : {api_base}")
    print(f"  Temp    : {config.get('temperature', 0.0)}")
    print(f"{'━' * 60}")

    started_at = datetime.now(timezone.utc).isoformat()

    # Run benchmark
    results = runner.run_benchmark(models_to_run, tasks_to_run, config)

    finished_at = datetime.now(timezone.utc).isoformat()

    # Compute scores
    scores = scoring.compute_scores(results)

    # Extract run_id from first result
    run_id = results[0]["run_id"] if results else datetime.now(timezone.utc).strftime("%Y-%m-%dT%H-%M-%S")

    run_data = {
        "run_id": run_id,
        "started_at": started_at,
        "finished_at": finished_at,
        "config": {
            "models": models_to_run,
            "temperature": config.get("temperature", 0.0),
            "judge_model": config.get("judge_model"),
            "ollama_api_base": api_base,
        },
        "results": results,
        "scores": scores,
    }

    # Save results JSON
    results_dir = Path(config.get("results_dir", "results"))
    results_dir.mkdir(parents=True, exist_ok=True)
    results_path = results_dir / f"run_{run_id}.json"
    with open(results_path, "w") as f:
        json.dump(run_data, f, indent=2)

    print(f"\n{'━' * 60}")
    print(f"  Results saved: {results_path}")

    # Print quick summary to terminal
    print(f"\n  {'Model':<30} {'Score':>8}  {'Avg Latency':>12}  {'Avg Tok/s':>10}")
    print(f"  {'-'*30} {'-'*8}  {'-'*12}  {'-'*10}")

    sorted_models = sorted(
        models_to_run,
        key=lambda m: scores["per_model"][m]["overall"]["score"],
        reverse=True,
    )
    for model in sorted_models:
        ms = scores["per_model"][model]["overall"]
        score_str = f"{ms['score']*100:.1f}% ({ms['passed']}/{ms['total']})"
        lat = ms.get("avg_latency")
        tps = ms.get("avg_tokens_per_sec")
        lat_str = f"{lat:.2f}s" if lat is not None else "—"
        tps_str = f"{tps:.1f}" if tps is not None else "—"
        print(f"  {model:<30} {score_str:>8}  {lat_str:>12}  {tps_str:>10}")

    # Generate report
    if not args.no_report:
        reports_dir = Path(config.get("reports_dir", "reports"))
        reports_dir.mkdir(parents=True, exist_ok=True)
        report_text = reporter.generate_report(run_data)
        report_path = reports_dir / f"report_{run_id}.md"
        report_path.write_text(report_text)
        print(f"\n  Report:  {report_path}")

    print(f"{'━' * 60}\n")


if __name__ == "__main__":
    main()
