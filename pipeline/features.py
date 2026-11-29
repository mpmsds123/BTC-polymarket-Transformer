"""Run the C++ replay on each day folder and stack the results.

    python -m pipeline.features [--last-second 240]

Writes data/work/features.csv: one row per contract per second, t = 1 .. last_second.
"""

from __future__ import annotations

import argparse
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
        files = [day / n for n in ("contracts.csv", "poly_events.csv", "cb_trades.csv")]
        if not all(f.exists() for f in files):
            print(f"skip {day.name}: missing input")
            continue
        out = day / "features.csv"
        subprocess.run(
            [str(REPLAY), *map(str, files), str(out), str(a.last_second)], check=True
        )
        parts.append(pd.read_csv(out))
        print(f"{day.name}: {len(parts[-1]) // a.last_second} contracts")
    pd.concat(parts).to_csv(WORK / "features.csv", index=False)


if __name__ == "__main__":
    main()
