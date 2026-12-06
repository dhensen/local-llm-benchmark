#!/usr/bin/env python3
"""Unattended llama.cpp benchmark suite.

For every model in llamacpp_suite.yaml:
  1. download its GGUF file(s) from Hugging Face (resumable, retried),
  2. start llama-server, wait until healthy,
  3. run benchmark.py against it (model is its own llm_judge),
  4. stop the server.

Results are chained with --merge-into so the suite ends with one combined
results/run_<id>.json + reports/report_<id>.md. A model that fails to download,
load or run is logged and skipped. Downloads for later models run in a
background thread while earlier models are being benchmarked.

Usage:
  python scripts/run_llamacpp_suite.py [--suite llamacpp_suite.yaml] [--only NAME ...]
      [--download-only] [--merge-into results/run_X.json]
"""

import argparse
import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import requests
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
LOG_DIR = REPO_ROOT / "logs"


def log(msg: str) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG_DIR / "suite.log", "a") as f:
        f.write(line + "\n")


def hf_file_size(repo: str, path: str) -> int | None:
    r = requests.head(f"https://huggingface.co/{repo}/resolve/main/{path}",
                      allow_redirects=True, timeout=60)
    return int(r.headers["Content-Length"]) if r.ok and "Content-Length" in r.headers else None


def download_model(model: dict, models_dir: Path) -> list[Path]:
    """Download every file of a model; return local paths. Raises on failure."""
    local = []
    for rel in model["files"]:
        dest = models_dir / model["repo"].replace("/", "__") / Path(rel).name
        dest.parent.mkdir(parents=True, exist_ok=True)
        expected = None
        for attempt in range(1, 6):
            try:
                expected = hf_file_size(model["repo"], rel)
                break
            except requests.RequestException as e:
                log(f"  HEAD failed ({e}), retry {attempt}")
                time.sleep(10 * attempt)
        if expected and dest.exists() and dest.stat().st_size == expected:
            local.append(dest)
            continue
        url = f"https://huggingface.co/{model['repo']}/resolve/main/{rel}"
        for attempt in range(1, 9):
            log(f"  downloading {rel} (attempt {attempt})")
            rc = subprocess.call(["curl", "-sSL", "--fail", "-C", "-", "--retry", "5",
                                  "--retry-delay", "10", "-o", str(dest), url])
            if rc == 0 and (not expected or dest.stat().st_size == expected):
                break
            if rc == 33:  # range not satisfiable -> corrupt partial, restart
                dest.unlink(missing_ok=True)
            time.sleep(15 * attempt)
        else:
            raise RuntimeError(f"download failed: {model['repo']}/{rel}")
        local.append(dest)
    return local


def wait_healthy(port: int, proc: subprocess.Popen, timeout: int = 900) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            return False
        try:
            if requests.get(f"http://127.0.0.1:{port}/health", timeout=5).status_code == 200:
                return True
        except requests.RequestException:
            pass
        time.sleep(3)
    return False


def stop_server(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


VRAM_SYSFS = sorted(Path("/sys/class/drm").glob("card*/device/mem_info_vram_used"))
VRAM_FILE = REPO_ROOT / "results" / "llamacpp_vram.json"


def vram_used() -> int:
    """Bytes of VRAM in use on the first GPU, read from the amdgpu sysfs counter."""
    return int(VRAM_SYSFS[0].read_text()) if VRAM_SYSFS else 0


class VramSampler(threading.Thread):
    """Tracks peak VRAM use every 0.5s until stopped."""

    def __init__(self):
        super().__init__(daemon=True)
        self.peak = 0
        self._stop_evt = threading.Event()

    def run(self):
        while not self._stop_evt.is_set():
            self.peak = max(self.peak, vram_used())
            time.sleep(0.5)

    def stop(self):
        self._stop_evt.set()
        self.join()


def settled_vram(timeout: float = 60.0) -> int:
    """Wait until VRAM use stops dropping (previous server fully released), return it."""
    last = vram_used()
    t0 = time.time()
    while time.time() - t0 < timeout:
        time.sleep(2)
        now = vram_used()
        if abs(now - last) < 64 * 2**20:
            return now
        last = now
    return last


def record_vram(alias: str, entry: dict) -> None:
    data = json.loads(VRAM_FILE.read_text()) if VRAM_FILE.exists() else {}
    data[alias] = entry
    VRAM_FILE.parent.mkdir(exist_ok=True)
    VRAM_FILE.write_text(json.dumps(data, indent=2) + "\n")


def newest_result() -> Path | None:
    runs = sorted((REPO_ROOT / "results").glob("run_*.json"), key=os.path.getmtime)
    return runs[-1] if runs else None


def benchmark_model(model: dict, paths: list[Path], suite: dict, merge_into: Path | None) -> Path | None:
    port = suite["port"]
    alias = model["name"]
    safe = alias.replace(" ", "_").replace("/", "_").replace("(", "").replace(")", "")
    server_log = open(LOG_DIR / f"server_{safe}.log", "w")
    cmd = [suite["llama_server"], "--model", str(paths[0]), "--alias", alias,
           "--host", "127.0.0.1", "--port", str(port),
           *suite.get("common_args", []), *model.get("args", [])]
    baseline = settled_vram()
    log(f"  starting server: {' '.join(cmd)}")
    proc = subprocess.Popen(cmd, stdout=server_log, stderr=subprocess.STDOUT)
    sampler = VramSampler()
    sampler.start()
    try:
        if not wait_healthy(port, proc):
            log(f"  server failed to become healthy (rc={proc.poll()}); see {server_log.name}")
            return None
        time.sleep(2)
        loaded = vram_used() - baseline
        log(f"  server healthy, VRAM after load: {loaded/2**30:.1f} GiB")
        cfg = {
            "api_type": "llamacpp",
            "ollama_api_base": f"http://127.0.0.1:{port}",
            "models": [alias],
            "judge_model": alias,
            "timeout_seconds": suite["timeout_seconds"],
            "temperature": suite["temperature"],
            "results_dir": "results",
            "reports_dir": "reports",
        }
        with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as tf:
            yaml.safe_dump(cfg, tf)
        before = newest_result()
        bench = [sys.executable, "benchmark.py", "--config", tf.name, "--models", alias]
        if merge_into:
            bench += ["--merge-into", str(merge_into)]
        with open(LOG_DIR / f"bench_{safe}.log", "w") as bl:
            rc = subprocess.call(bench, cwd=REPO_ROOT, stdout=bl, stderr=subprocess.STDOUT)
        os.unlink(tf.name)
        after = newest_result()
        if rc != 0 or after is None or after == before:
            log(f"  benchmark failed (rc={rc}); see logs/bench_{safe}.log")
            return None
        sampler.stop()
        peak = sampler.peak - baseline
        record_vram(alias, {
            "vram_loaded_gib": round(loaded / 2**30, 2),
            "vram_peak_gib": round(peak / 2**30, 2),
            "gguf_size_gib": round(sum(p.stat().st_size for p in paths) / 2**30, 2),
            "ctx_size": int(cmd[cmd.index("--ctx-size") + 1]) if "--ctx-size" in cmd else None,
        })
        log(f"  VRAM peak during benchmark: {peak/2**30:.1f} GiB")
        data = json.loads(after.read_text())
        ov = data["scores"]["per_model"][alias]["overall"]
        log(f"  DONE {alias}: {ov['passed']}/{ov['total']} -> {after.name}")
        return after
    finally:
        if sampler.is_alive():
            sampler.stop()
        stop_server(proc)
        server_log.close()


def measure_vram_only(model: dict, paths: list[Path], suite: dict) -> None:
    """Load the model, send one short generation, record loaded/peak VRAM; no benchmark."""
    port = suite["port"]
    cmd = [suite["llama_server"], "--model", str(paths[0]), "--alias", model["name"],
           "--host", "127.0.0.1", "--port", str(port),
           *suite.get("common_args", []), *model.get("args", [])]
    baseline = settled_vram()
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    sampler = VramSampler()
    sampler.start()
    try:
        if not wait_healthy(port, proc):
            log(f"  [vram-only] server failed for {model['name']}")
            return
        time.sleep(2)
        loaded = vram_used() - baseline
        requests.post(f"http://127.0.0.1:{port}/v1/chat/completions", timeout=300, json={
            "messages": [{"role": "user", "content":
                          "Write a Python function that checks whether a string is a palindrome."}],
            "temperature": 0.0})
        sampler.stop()
        peak = sampler.peak - baseline
        record_vram(model["name"], {
            "vram_loaded_gib": round(loaded / 2**30, 2),
            "vram_peak_gib": round(peak / 2**30, 2),
            "gguf_size_gib": round(sum(p.stat().st_size for p in paths) / 2**30, 2),
            "ctx_size": int(cmd[cmd.index("--ctx-size") + 1]) if "--ctx-size" in cmd else None,
            "note": "measured with --vram-only (single generation)",
        })
        log(f"  [vram-only] {model['name']}: loaded {loaded/2**30:.1f} GiB, peak {peak/2**30:.1f} GiB")
    finally:
        if sampler.is_alive():
            sampler.stop()
        stop_server(proc)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default=str(REPO_ROOT / "llamacpp_suite.yaml"))
    ap.add_argument("--only", nargs="+", help="substring filter on model names")
    ap.add_argument("--download-only", action="store_true")
    ap.add_argument("--vram-only", action="store_true",
                    help="only (re)measure VRAM per model, no benchmark")
    ap.add_argument("--merge-into", help="existing results file to merge the first model into")
    args = ap.parse_args()

    LOG_DIR.mkdir(exist_ok=True)
    suite = yaml.safe_load(open(args.suite))
    models = suite["models"]
    if args.only:
        models = [m for m in models if any(o in m["name"] for o in args.only)]
    models_dir = Path(suite["models_dir"])

    # Background downloader: fetch models in order, signal each when ready.
    ready: dict[str, threading.Event] = {m["name"]: threading.Event() for m in models}
    paths: dict[str, list[Path] | Exception] = {}

    def downloader():
        for m in models:
            log(f"[download] {m['name']}")
            try:
                paths[m["name"]] = download_model(m, models_dir)
                log(f"[download] ready: {m['name']}")
            except Exception as e:  # noqa: BLE001
                paths[m["name"]] = e
                log(f"[download] FAILED {m['name']}: {e}")
            ready[m["name"]].set()

    t = threading.Thread(target=downloader, daemon=True)
    t.start()
    if args.download_only:
        t.join()
        return

    if args.vram_only:
        for m in models:
            ready[m["name"]].wait()
            p = paths[m["name"]]
            if not isinstance(p, Exception):
                measure_vram_only(m, p, suite)
        return

    merge_into = Path(args.merge_into) if args.merge_into else None
    summary = []
    for m in models:
        ready[m["name"]].wait()
        p = paths[m["name"]]
        if isinstance(p, Exception):
            summary.append((m["name"], "download failed"))
            continue
        log(f"[bench] {m['name']}")
        try:
            out = benchmark_model(m, p, suite, merge_into)
        except Exception as e:  # noqa: BLE001
            log(f"  crashed: {e}")
            out = None
        if out:
            merge_into = out
            summary.append((m["name"], "ok"))
        else:
            summary.append((m["name"], "failed"))
    log("SUITE FINISHED")
    for name, status in summary:
        log(f"  {name}: {status}")
    log(f"  combined results: {merge_into}")


if __name__ == "__main__":
    main()
