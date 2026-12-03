"""Run the C++ replay on each day folder and stack the results.

    python -m pipeline.features [--last-second 240]

Writes data/work/features.csv: one row per contract per second, t = 1 .. last_second.
"""

from __future__ import annotations

import argparse
import shutil
import signal
import subprocess
from pathlib import Path

import pandas as pd

REPLAY = Path(__file__).resolve().parents[1] / "build" / "replay"
WORK = Path("data/work")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--last-second", type=int, default=240)
    ap.add_argument("--days", nargs="*", help="only (re)build these day folders")
    a = ap.parse_args()
    build(a.last_second, set(a.days) if a.days else None)


def build(last_second: int = 240, only_days: set[str] | None = None) -> None:
    a = argparse.Namespace(last_second=last_second)
    if not REPLAY.exists():
        raise SystemExit("build the replay first: cmake -S . -B build && cmake --build build")
    parts = []
    for day in sorted((WORK / "days").iterdir()):
        contracts, events, cb = (
            day / n for n in ("contracts.csv", "poly_events.csv.gz", "cb_trades.csv")
        )
        out = day / "features.csv"
        # Already built (its raw inputs may since have been deleted to save disk): keep it.
        if out.exists() and (
            (only_days is not None and day.name not in only_days)
            or not events.exists()
            or out.stat().st_mtime > events.stat().st_mtime
        ):
            parts.append(out)
            print(f"{day.name}: {_rows(out) // a.last_second} contracts (kept)")
            continue
        if not all(f.exists() for f in (contracts, events, cb)):
            print(f"skip {day.name}: missing input")
            continue
        # The event file stays compressed on disk; gzip streams it into the replay.
        unzip = subprocess.Popen(["gzip", "-dc", str(events)], stdout=subprocess.PIPE)
        subprocess.run(
            [str(REPLAY), str(contracts), "-", str(cb), str(out), str(a.last_second)],
            stdin=unzip.stdout,
            check=True,
        )
        unzip.stdout.close()
        # The replay stops reading after the day's last sample, so gzip may be cut off by a
        # closed pipe (SIGPIPE); that is expected. Any other gzip failure is a broken file.
        if unzip.wait() not in (0, -signal.SIGPIPE):
            out.unlink(missing_ok=True)
            raise SystemExit(f"gzip failed on {events}")
        parts.append(out)
        print(f"{day.name}: {_rows(out) // a.last_second} contracts")
    # Stack the day files as text: the full table (millions of rows) never sits in memory.
    with open(WORK / "features.csv", "w") as dst:
        for i, part in enumerate(parts):
            with open(part) as src:
                header = src.readline()
                if i == 0:
                    dst.write(header)
                shutil.copyfileobj(src, dst)


def _rows(path) -> int:
    with open(path) as f:
        return sum(1 for _ in f) - 1


if __name__ == "__main__":
    main()
