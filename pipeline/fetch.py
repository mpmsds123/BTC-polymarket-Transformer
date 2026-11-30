"""Download the raw inputs. Run on a machine with internet access.

    python -m pipeline.fetch polymarket --start 2026-11-14 --end 2026-11-27
    python -m pipeline.fetch gamma
    python -m pipeline.fetch coinbase --start 2026-11-14 --end 2026-11-27

polymarket: daily BTC order-book and Chainlink files from the public Hugging Face capture
    polydata5/polymarket-updown-5m-ws (gated: accept its terms on the dataset page and set
    HF_TOKEN). Files land in data/raw/hf/data/<date>/.
gamma: market metadata (which token is "Up", final outcome) for every condition ID seen in
    those files, from Polymarket's public Gamma API -> data/raw/gamma_markets.json.
coinbase: every BTC-USD trade in the date range from Coinbase Exchange's public REST API
    -> data/raw/coinbase_btc_usd.csv (ts_ms, price, size, taker_sign).
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import re
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import requests

RAW = Path("data/raw")
POLY = RAW / "hf" / "data"  # <day>/BTC_clob.jsonl.gz, <day>/BTC_rtds.jsonl.gz
HF_REPO = "polydata5/polymarket-updown-5m-ws"
GAMMA_URL = "https://gamma-api.polymarket.com/markets"
COINBASE_URL = "https://api.exchange.coinbase.com/products/BTC-USD/trades"


def days(start: str, end: str) -> list[str]:
    d0, d1 = date.fromisoformat(start), date.fromisoformat(end)
    return [(d0 + timedelta(n)).isoformat() for n in range((d1 - d0).days + 1)]


# ---------------------------------------------------------------- Polymarket (Hugging Face)


def fetch_polymarket(start: str, end: str) -> None:
    from huggingface_hub import hf_hub_download

    token = os.environ.get("HF_TOKEN")
    for day in days(start, end):
        for kind in ("clob", "rtds"):
            name = f"data/{day}/BTC_{kind}.jsonl.gz"
            if (RAW / "hf" / name).exists():
                print(f"have {name}")
                continue
            try:  # files land in data/raw/hf/data/<day>/, not in the shared HF cache
                hf_hub_download(
                    HF_REPO, name, repo_type="dataset", token=token, local_dir=RAW / "hf"
                )
            except Exception as exc:  # a day missing from the capture is skipped, not fatal
                print(f"skip {name}: {exc.__class__.__name__}")
                continue
            print(f"got {name}")


# ---------------------------------------------------------------- Gamma market metadata


MARKET_ID = re.compile(r'market\\?"\s*:\s*\\?"(0x[0-9a-fA-F]{64})')


def condition_ids() -> list[str]:
    """Every market (condition ID) mentioned in the downloaded order-book files."""
    seen: set[str] = set()
    for path in sorted(POLY.glob("*/BTC_clob.jsonl.gz")):
        with gzip.open(path, "rt") as f:
            for line in f:
                seen.update(MARKET_ID.findall(line))
        print(f"  scanned {path.parent.name}: {len(seen)} markets so far")
    return sorted(seen)


def fetch_gamma(batch: int = 20) -> None:
    cache = RAW / "condition_ids.txt"  # the scan reads every order-book file, so keep its result
    if cache.exists():
        ids = cache.read_text().split()
    else:
        ids = condition_ids()
        cache.write_text("\n".join(ids))
    print(f"{len(ids)} condition IDs in the Polymarket files")
    out: list[dict] = []
    for i in range(0, len(ids), batch):
        # Gamma leaves settled markets out unless closed=true is asked for
        params = [("condition_ids", c) for c in ids[i : i + batch]]
        params += [("closed", "true"), ("limit", str(batch))]
        r = requests.get(GAMMA_URL, params=params, timeout=30)
        r.raise_for_status()
        out.extend(r.json())
        time.sleep(0.2)
    (RAW / "gamma_markets.json").write_text(json.dumps(out))
    print(f"saved {len(out)} markets")


def fetch_gamma_by_date(start: str, end: str, batch: int = 20) -> None:
    """Every 5-minute window from start to end (UTC) has the slug btc-updown-5m-<start s>,
    so markets can be looked up directly. Merges into gamma_markets.json."""
    t0 = int(datetime.fromisoformat(start).replace(tzinfo=timezone.utc).timestamp())
    t1 = int((datetime.fromisoformat(end) + timedelta(days=1)).replace(tzinfo=timezone.utc)
             .timestamp())
    slugs = [f"btc-updown-5m-{t}" for t in range(t0, t1, 300)]
    path = RAW / "gamma_markets.json"
    have = {m["conditionId"]: m for m in json.loads(path.read_text())} if path.exists() else {}
    before = len(have)
    for i in range(0, len(slugs), batch):
        params = [("slug", s_) for s_ in slugs[i : i + batch]]
        params += [("closed", "true"), ("limit", str(batch))]
        r = requests.get(GAMMA_URL, params=params, timeout=30)
        r.raise_for_status()
        for m in r.json():
            have[m["conditionId"]] = m
        time.sleep(0.2)
    path.write_text(json.dumps(list(have.values())))
    print(f"{len(slugs)} windows looked up; {len(have) - before} new markets, {len(have)} total")


# ---------------------------------------------------------------- Coinbase trades


def _cb_get(session: requests.Session, after: int | None, limit: int) -> list[dict]:
    params: dict[str, int] = {"limit": limit}
    if after is not None:
        params["after"] = after  # returns trades with trade_id < after, newest first
    for attempt in range(6):
        r = session.get(COINBASE_URL, params=params, timeout=30)
        if r.status_code == 429:
            time.sleep(1 + attempt)
            continue
        r.raise_for_status()
        return r.json()
    raise RuntimeError("Coinbase kept rate-limiting")


def _ts_ms(iso: str) -> int:
    return int(datetime.fromisoformat(iso.replace("Z", "+00:00")).timestamp() * 1000)


def _first_id_at_or_after(session: requests.Session, target_ms: int, latest: int) -> int:
    """Binary search on trade_id: the first trade at or after target_ms."""
    lo, hi = 1, latest
    while lo < hi:
        mid = (lo + hi) // 2
        tr = _cb_get(session, mid + 1, 1)  # the trade with id == mid (or the nearest below)
        if _ts_ms(tr[0]["time"]) < target_ms:
            lo = mid + 1
        else:
            hi = mid
        time.sleep(0.12)
    return lo


def fetch_coinbase(start: str, end: str, name: str = "coinbase_btc_usd") -> None:
    """Pages backwards from the end of the range. If an unfinished file exists (no .done
    marker), it resumes below the oldest trade already saved instead of starting over."""
    t0 = int(datetime.fromisoformat(start).replace(tzinfo=timezone.utc).timestamp() * 1000)
    t1 = int(
        (datetime.fromisoformat(end) + timedelta(days=1)).replace(tzinfo=timezone.utc).timestamp()
        * 1000
    )
    dest = RAW / f"{name}.csv"  # pipeline.prepare reads every data/raw/coinbase*.csv
    done_marker = RAW / f"{name}.done"
    s = requests.Session()
    latest = int(_cb_get(s, None, 1)[0]["trade_id"])
    first = _first_id_at_or_after(s, t0, latest)

    resume_ms = None
    if dest.exists() and not done_marker.exists():
        data = dest.read_bytes()
        if data and not data.endswith(b"\n"):  # killed mid-write: drop the partial last row
            dest.write_bytes(data[: data.rfind(b"\n") + 1])
        with open(dest) as f:
            next(f, None)
            stamps = [int(line.split(",", 1)[0]) for line in f if line.strip()]
        resume_ms = min(stamps) if stamps else None
    if resume_ms is not None:
        # Trades are numbered in time order, so every id below the first trade at the oldest
        # saved timestamp is older than everything already in the file: no gap, no repeat.
        after = _first_id_at_or_after(s, resume_ms, latest)
        n = len(stamps)
        mode = "a"
        print(f"resuming below {datetime.fromtimestamp(resume_ms / 1000, tz=timezone.utc)}"
              f" with {n:,} trades already saved")
    else:
        after = _first_id_at_or_after(s, t1, latest)  # first trade after the range
        n = 0
        mode = "w"
    print(f"Coinbase trade ids {first}..{after - 1} ({after - first:,} trades to fetch)")

    with open(dest, mode, newline="") as f:
        w = csv.writer(f)
        if mode == "w":
            w.writerow(["ts_ms", "price", "size", "taker_sign"])
        while after > first:
            page = _cb_get(s, after, 1000)
            if not page:
                break
            for tr in page:
                if int(tr["trade_id"]) < first:
                    continue
                # Coinbase reports the maker's side; the taker traded the other way.
                taker = -1 if tr["side"] == "buy" else 1
                w.writerow([_ts_ms(tr["time"]), tr["price"], tr["size"], taker])
                n += 1
            after = int(page[-1]["trade_id"])
            if n % 200_000 < 1000:
                print(f"  {n:,} trades")
            time.sleep(0.11)
    done_marker.write_text(f"{start} {end} {n}\n")
    print(f"saved {n:,} trades to {dest}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("polymarket", "coinbase"):
        p = sub.add_parser(name)
        p.add_argument("--start", required=True)
        p.add_argument("--end", required=True)
        if name == "coinbase":
            p.add_argument("--name", default="coinbase_btc_usd", help="file name, no extension")
    g = sub.add_parser("gamma")
    g.add_argument("--start", help="look markets up by date (slug) instead of scanning files")
    g.add_argument("--end")
    a = ap.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)
    if a.cmd == "polymarket":
        fetch_polymarket(a.start, a.end)
    elif a.cmd == "gamma":
        fetch_gamma_by_date(a.start, a.end) if a.start else fetch_gamma()
    else:
        fetch_coinbase(a.start, a.end, a.name)


if __name__ == "__main__":
    main()
