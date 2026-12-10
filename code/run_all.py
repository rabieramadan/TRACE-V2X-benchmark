"""Cross-platform runner for the benchmark job lists (replaces runall.sh / runall2.sh).

Usage (from any folder):
    python code/run_all.py            # jobs.txt  -> the 312 protocol x model x seed runs
    python code/run_all.py jobs2.txt  # feature-family study
    python code/run_all.py jobs.txt --workers 2 --limit 1   # quick check: first line only
"""
import argparse
import shlex
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent


def build(line):
    parts = shlex.split(line)
    data, name, rest = parts[0], parts[1], parts[2:]
    if "--jobs" not in rest:
        rest = ["--jobs"] + rest
    return [sys.executable, "-W", "ignore", str(HERE / "core.py"), "--data", data, "--name", name] + rest


def run(i, cmd):
    log = HERE / "logs" / f"job_{i:03d}.log"
    with open(log, "w") as fh:
        rc = subprocess.call(cmd, cwd=HERE, stdout=fh, stderr=subprocess.STDOUT)
    print(f"[{'ok' if rc == 0 else 'FAIL'}] {i:03d} {' '.join(cmd[4:8])}", flush=True)
    return rc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jobs", nargs="?", default="jobs.txt")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    lines = [l for l in (HERE / a.jobs).read_text().splitlines() if l.strip()]
    if a.limit:
        lines = lines[: a.limit]
    (HERE / "logs").mkdir(exist_ok=True)
    with ThreadPoolExecutor(a.workers) as ex:
        rcs = list(ex.map(lambda p: run(*p), enumerate(map(build, lines))))
    print(f"done: {rcs.count(0)} ok, {len(rcs) - rcs.count(0)} failed")


if __name__ == "__main__":
    main()
