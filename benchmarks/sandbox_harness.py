"""Runs inside the bwrap sandbox: load model-written code, call a function on test cases.

Usage: python3 -I sandbox_harness.py <solution.py> <cases.json>
cases.json: {"function": name, "tests": [[args, expected], ...], "info_tests": [...]}
Prints one JSON line: {"loaded": bool, "error": str|None, "tests": [...], "info_tests": [...]}
"""

import contextlib
import io
import json
import signal
import sys


class CaseTimeout(Exception):
    pass


def _alarm(_signum, _frame):
    raise CaseTimeout()


def run_cases(fn, cases):
    out = []
    timed_out = False
    for args, expected in cases:
        if not isinstance(args, list):
            args = [args]
        if timed_out:  # don't burn the CPU budget on a function that hangs
            out.append({"args": args, "expected": expected, "got": "skipped (earlier timeout)", "ok": False})
            continue
        signal.signal(signal.SIGALRM, _alarm)
        signal.alarm(2)
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                got = fn(*args)
            ok = got == expected and type(got) is type(expected)
            out.append({"args": args, "expected": expected, "got": repr(got), "ok": ok})
        except CaseTimeout:
            timed_out = True
            out.append({"args": args, "expected": expected, "got": "timeout (2s)", "ok": False})
        except Exception as e:  # noqa: BLE001
            out.append({"args": args, "expected": expected,
                        "got": f"{type(e).__name__}: {e}"[:200], "ok": False})
        finally:
            signal.alarm(0)
    return out


def main():
    code = open(sys.argv[1]).read()
    spec = json.load(open(sys.argv[2]))
    ns: dict = {"__name__": "solution"}
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            exec(compile(code, "solution.py", "exec"), ns)
    except BaseException as e:  # noqa: BLE001
        print(json.dumps({"loaded": False, "error": f"{type(e).__name__}: {e}"[:300],
                          "tests": [], "info_tests": []}))
        return
    fn = ns.get(spec["function"])
    if not callable(fn):
        print(json.dumps({"loaded": False, "error": f"function {spec['function']!r} not defined",
                          "tests": [], "info_tests": []}))
        return
    print(json.dumps({"loaded": True, "error": None,
                      "tests": run_cases(fn, spec["tests"]),
                      "info_tests": run_cases(fn, spec.get("info_tests", []))}))


if __name__ == "__main__":
    main()
