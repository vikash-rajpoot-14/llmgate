"""Run the Locust plan and print the stats Locust wrote.

Point BENCH_HOST at the mock or at the gateway. This script does not invent
numbers: it shells out to Locust and reprints the CSV row for
``/v1/chat/completions``. The checked-in CSVs under docs/benchmarks came
from this entry point.
"""

from __future__ import annotations

import csv
import os
import subprocess
import sys
from pathlib import Path


def main() -> None:
    host = os.environ.get("BENCH_HOST", "http://127.0.0.1:8000")
    label = os.environ.get("BENCH_LABEL", "run")
    users = os.environ.get("BENCH_USERS", "20")
    spawn = os.environ.get("BENCH_SPAWN", "10")
    duration = os.environ.get("BENCH_DURATION", "30s")
    out = Path(os.environ.get("BENCH_OUT", f"/tmp/llmgate-bench-{label}"))
    out.parent.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        "-m",
        "locust",
        "-f",
        str(Path(__file__).with_name("locustfile.py")),
        "--headless",
        "-u",
        users,
        "-r",
        spawn,
        "-t",
        duration,
        "--host",
        host,
        "--csv",
        str(out),
        "--only-summary",
    ]
    completed = subprocess.run(command, check=False)
    stats = Path(f"{out}_stats.csv")
    if not stats.is_file():
        raise SystemExit(completed.returncode or 1)
    with stats.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    chosen = next((row for row in rows if row.get("Name") == "/v1/chat/completions"), rows[-1])
    print(f"label={label}")
    for key in (
        "Request Count",
        "Failure Count",
        "Requests/s",
        "Average Response Time",
        "Min Response Time",
        "Max Response Time",
        "50%",
        "95%",
        "99%",
    ):
        print(f"{key}={chosen.get(key, '')}")
    if completed.returncode != 0:
        raise SystemExit(completed.returncode)


if __name__ == "__main__":
    main()
