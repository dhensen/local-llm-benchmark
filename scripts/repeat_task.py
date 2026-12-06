#!/usr/bin/env python3
"""Repeat one benchmark task several times on every model of the llama.cpp suite.

Each model is served with llama-server (same args as the suite), then the task is
sent once at temperature 0 and --repeats more times at --temperature. Every answer
is evaluated with the task's own evaluator (e.g. python_tests executes the code).

Usage:
  python scripts/repeat_task.py coding_palindrome_check [--repeats 5] [--temperature 0.7]
      [--only qwen4 gemma]
Writes results/repeat_<task>_<timestamp>.json and prints a summary table.
"""

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from benchmarks import evaluators, llamacpp_client  # noqa: E402
from run_llamacpp_suite import LOG_DIR, download_model, stop_server, wait_healthy  # noqa: E402
import subprocess  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("task_id")
    ap.add_argument("--repeats", type=int, default=5, help="runs at --temperature (plus 1 at temp 0)")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--suite", default=str(REPO_ROOT / "llamacpp_suite.yaml"))
    ap.add_argument("--only", nargs="+", help="substring filter on model names")
    args = ap.parse_args()

    suite = yaml.safe_load(open(args.suite))
    tasks = yaml.safe_load(open(REPO_ROOT / "tasks.yaml"))["tasks"]
    task = next(t for t in tasks if t["id"] == args.task_id)
    models = suite["models"]
    if args.only:
        models = [m for m in models if any(o in m["name"] for o in args.only)]
    LOG_DIR.mkdir(exist_ok=True)
    port = suite["port"]
    api = f"http://127.0.0.1:{port}"
    runs = [0.0] + [args.temperature] * args.repeats
    out = {"task_id": args.task_id, "evaluator": task["evaluator"],
           "started_at": datetime.now(timezone.utc).isoformat(), "runs_per_model": runs,
           "results": []}

    for m in models:
        paths = download_model(m, Path(suite["models_dir"]))
        cmd = [suite["llama_server"], "--model", str(paths[0]), "--alias", m["name"],
               "--host", "127.0.0.1", "--port", str(port),
               *suite.get("common_args", []), *m.get("args", [])]
        log = open(LOG_DIR / "repeat_server.log", "w")
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
        try:
            if not wait_healthy(port, proc):
                print(f"{m['name']}: server failed to start", flush=True)
                continue
            for i, temp in enumerate(runs):
                rec = {"model": m["name"], "run": i, "temperature": temp}
                try:
                    raw = llamacpp_client.generate(model=m["name"], prompt=task["prompt"],
                                                   system=task.get("system"), temperature=temp,
                                                   timeout=suite["timeout_seconds"], api_base=api)
                    passed, detail = evaluators.evaluate(raw["response"], task, {})
                    rec.update(response=raw["response"], passed=passed, detail=detail,
                               latency_seconds=raw["latency_seconds"],
                               tokens=raw["eval_count"], error=None)
                    if task["evaluator"] == "python_tests":
                        r = evaluators.run_python_tests(raw["response"], task)
                        rec["tests_passed"], rec["tests_total"] = r["passed"], r["total"]
                        rec["info_tests"] = [t["got"] for t in r["info_tests"]]
                except llamacpp_client.LlamaCppError as e:
                    rec.update(response=None, passed=False, detail="", error=str(e))
                out["results"].append(rec)
                status = "PASS" if rec["passed"] else "FAIL"
                extra = rec.get("detail") or rec.get("error") or ""
                print(f"{m['name']:32} run {i} T={temp:<3} {status}  "
                      f"{rec.get('latency_seconds') or 0:6.1f}s  {extra[:90]}", flush=True)
        finally:
            stop_server(proc)
            log.close()
            time.sleep(5)  # let VRAM free before the next model

    out["finished_at"] = datetime.now(timezone.utc).isoformat()
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H-%M-%S")
    path = REPO_ROOT / "results" / f"repeat_{args.task_id}_{stamp}.json"
    path.write_text(json.dumps(out, indent=2) + "\n")

    print(f"\nSummary ({args.task_id}, 1x T=0 + {args.repeats}x T={args.temperature}):")
    for m in models:
        rs = [r for r in out["results"] if r["model"] == m["name"]]
        if not rs:
            continue
        lat = [r["latency_seconds"] for r in rs if r.get("latency_seconds")]
        print(f"  {m['name']:32} {sum(r['passed'] for r in rs)}/{len(rs)} passed, "
              f"{sum(1 for r in rs if r['error'])} errors/timeouts, "
              f"median latency {sorted(lat)[len(lat)//2] if lat else 0:.1f}s")
    print(f"Results: {path}")


if __name__ == "__main__":
    main()
