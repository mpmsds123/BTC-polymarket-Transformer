"""Build features for a long date range on a small disk, one day at a time.

    python -m pipeline.batch --start 2026-10-31 --end 2026-11-29

A raw day of Polymarket data is ~4-5 GB compressed. For each day D this keeps only the raw
files of D-1 and D on disk (a contract's first book snapshots can sit in the previous day's
file), runs prepare and the C++ replay for D alone, keeps D's feature rows, and deletes D's
intermediate event file. Days already built are skipped, so the run can be stopped and
restarted. Needs data/raw/gamma_markets.json and the Coinbase trades for the whole range
(pipeline.fetch gamma --start/--end and pipeline.fetch coinbase).
"""

from __future__ import annotations

import argparse
import shutil
from datetime import date, timedelta

from pipeline import features, prepare
from pipeline.fetch import fetch_polymarket


def days(start: str, end: str) -> list[str]:
    d0, d1 = date.fromisoformat(start), date.fromisoformat(end)
    return [(d0 + timedelta(n)).isoformat() for n in range((d1 - d0).days + 1)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--last-second", type=int, default=240)
    ap.add_argument("--no-download", action="store_true", help="use raw files already on disk")
    a = ap.parse_args()

    prepare.split_coinbase()  # one pass, so each day below reads only its own trades
    for day in days(a.start, a.end):
        folder = prepare.WORK / "days" / day
        if (folder / "features.csv").exists():
            print(f"{day}: already built")
            continue
        prev = (date.fromisoformat(day) - timedelta(1)).isoformat()
        for old in prepare.POLY.glob("*"):  # days before D-1 are finished: free their space
            if old.is_dir() and old.name < prev:
                shutil.rmtree(old)
        if not a.no_download:
            fetch_polymarket(prev, day)
        if not (prepare.POLY / day / "BTC_clob.jsonl.gz").exists():
            print(f"{day}: not in the public capture, skipped")
            continue
        prepare.main(only_days={day})
        features.build(a.last_second, only_days={day})
        for f in ("poly_events.csv.gz", "cb_trades.csv"):
            (folder / f).unlink(missing_ok=True)
        print(f"{day}: done")
    features.build(a.last_second, only_days=set())  # stack every built day
    prepare.write_contract_list()


if __name__ == "__main__":
    main()
