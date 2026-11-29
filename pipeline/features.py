"""Run the C++ replay on each day folder and stack the results.

    python -m pipeline.features [--last-second 240]

Writes data/work/features.csv: one row per contract per second, t = 1 .. last_second.
"""

from __future__ import annotations

import argparse
import signal
import subprocess
from pathlib import Path

import pandas as pd

REPLAY = Path(__file__).resolve().parents[1] / "build" / "replay"
WORK = Path("data/work")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--last-second", type=int, default=240)
    a = ap.parse_args()
    if not REPLAY.exists():
        raise SystemExit("build the replay first: cmake -S . -B build && cmake --build build")
    parts = []
    for day in sorted((WORK / "days").iterdir()):
        contracts, events, cb = (
            day / n for n in ("contracts.csv", "poly_events.csv.gz", "cb_trades.csv")
        )
        if not all(f.exists() for f in (contracts, events, cb)):
            print(f"skip {day.name}: missing input")
            continue
        out = day / "features.csv"
        if out.exists() and out.stat().st_mtime > events.stat().st_mtime:
            parts.append(pd.read_csv(out))  # already built on an earlier run
            print(f"{day.name}: {len(parts[-1]) // a.last_second} contracts (kept)")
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
        parts.append(pd.read_csv(out))
        print(f"{day.name}: {len(parts[-1]) // a.last_second} contracts")
    pd.concat(parts).to_csv(WORK / "features.csv", index=False)


if __name__ == "__main__":
    main()
