"""Turn the raw downloads into the three flat files the C++ replay reads.

    python -m pipeline.prepare

data/work/contracts.csv                  every contract: window_start_s, up_token, outcome_up
data/work/days/<day>/contracts.csv       the contracts whose window opens that UTC day
data/work/days/<day>/poly_events.csv.gz  ts_ms, seq, token, kind, side, price, size ("Up" only)
data/work/days/<day>/cb_trades.csv       ts_ms, price, size, taker_sign

One folder per day keeps the replay's memory to one day of events. Every Polymarket event
is routed by its token, and each token belongs to exactly one contract, so no contract loses
events at midnight; each day's Coinbase file also carries the previous day's last
two minutes, which the 60-second features and the start price need. Token IDs are replaced
by short integers.

The outcome comes from Gamma's settled prices. As an independent check, the outcome is also
recomputed from the Chainlink feed in the same capture (60-second TWAP at the window end vs
the spot price at the window start, which is the market's stated rule); the agreement rate
is printed and contracts where the two disagree are dropped.
"""

from __future__ import annotations

import csv
import gzip
import json

try:  # several times faster on the large Polymarket files; optional
    import orjson

    loads = orjson.loads
except ImportError:
    loads = json.loads
import shutil
from bisect import bisect_right
from datetime import datetime, timezone
from pathlib import Path

RAW = Path("data/raw")
POLY = RAW / "hf" / "data"
WORK = Path("data/work")
SLUG_PREFIX = "btc-updown-5m-"
WINDOW_S = 300
CB_CARRY_S = 120
MIN_FREE_GB = 4  # below this, processed raw files are removed (see _free_disk_if_needed)


def _as_list(value: object) -> list:
    return json.loads(value) if isinstance(value, str) else list(value or [])


def load_contracts() -> dict[str, dict]:
    """Up token and settled outcome per contract, keyed by condition ID."""
    out: dict[str, dict] = {}
    for m in json.loads((RAW / "gamma_markets.json").read_text()):
        slug = m.get("slug", "")
        if not slug.startswith(SLUG_PREFIX):
            continue
        outcomes = _as_list(m.get("outcomes"))
        tokens = _as_list(m.get("clobTokenIds"))
        prices = _as_list(m.get("outcomePrices"))
        if "Up" not in outcomes or len(tokens) != len(outcomes):
            continue
        i = outcomes.index("Up")
        settled = None
        if len(prices) == len(outcomes) and {str(p) for p in prices} <= {"0", "1"}:
            settled = int(str(prices[i]) == "1")
        out[m["conditionId"]] = {
            "window_start_s": int(slug[len(SLUG_PREFIX) :]),
            "up_token": str(tokens[i]),
            "gamma_outcome": settled,
        }
    return out


def chainlink_outcomes(windows: list[int]) -> dict[int, int]:
    """Up/Down from the capture's own Chainlink feed: TWAP60 at end >= spot at start."""
    spot: list[tuple[int, float]] = []
    twap: list[tuple[int, float]] = []
    for path in sorted(POLY.glob("*/BTC_rtds.jsonl.gz")):
        with gzip.open(path, "rt") as f:
            for line in f:
                raw = loads(line).get("raw")
                if not raw:
                    continue
                msg = _payload(raw)
                if not isinstance(msg, dict):
                    continue
                topic = msg.get("topic")
                target = (
                    spot
                    if topic == "crypto_prices_chainlink"
                    else twap if topic == "crypto_prices_twap_sixty" else None
                )
                if target is None or msg.get("type") != "update":
                    continue
                p = msg.get("payload") or {}
                if "timestamp" in p and "value" in p:
                    target.append((int(p["timestamp"]), float(p["value"])))
    spot.sort()
    twap.sort()
    st, tt = [t for t, _ in spot], [t for t, _ in twap]

    def at(series: list[tuple[int, float]], times: list[int], ms: int) -> float | None:
        k = bisect_right(times, ms) - 1
        return series[k][1] if k >= 0 and ms - times[k] <= 5000 else None

    out: dict[int, int] = {}
    for w in windows:
        s0 = at(spot, st, w * 1000)
        t1 = at(twap, tt, (w + WINDOW_S) * 1000)
        if s0 is not None and t1 is not None:
            out[w] = int(t1 >= s0)
    return out


class DayWriter:
    """One CSV writer per day folder, opened on first use."""

    def __init__(self, name: str, header: list[str]) -> None:
        self.name, self.header = name, header
        self.files: dict[str, object] = {}
        self.writers: dict[str, csv.writer] = {}

    def row(self, day: str, values: list) -> None:
        if day not in self.writers:
            d = WORK / "days" / day
            d.mkdir(parents=True, exist_ok=True)
            fh = (
                gzip.open(d / self.name, "wt", compresslevel=1, newline="")
                if self.name.endswith(".gz")
                else open(d / self.name, "w", newline="")
            )
            self.files[day] = fh
            self.writers[day] = csv.writer(fh)
            self.writers[day].writerow(self.header)
        self.writers[day].writerow(values)

    def close(self) -> None:
        for fh in self.files.values():
            fh.close()


def _payload(raw):
    """A captured websocket frame; keep-alive frames (e.g. plain "PONG") are not JSON."""
    try:
        return loads(raw)
    except ValueError:
        return None


def _day(ts_s: float) -> str:
    return datetime.fromtimestamp(ts_s, tz=timezone.utc).date().isoformat()


def write_events(token_day: dict[str, tuple[int, str]]) -> int:
    """token_day: raw Up token -> (short id, day of its contract)."""
    out = DayWriter("poly_events.csv.gz", ["ts_ms", "seq", "token", "kind", "side", "price", "size"])
    n = seq = 0
    done: list[Path] = []
    for path in sorted(POLY.glob("*/BTC_clob.jsonl.gz")):
        _free_disk_if_needed(done)
        with gzip.open(path, "rt") as f:
            for line in f:
                raw = loads(line).get("raw")
                if not raw:
                    continue
                msg = _payload(raw)
                for m in msg if isinstance(msg, list) else [msg]:
                    if not isinstance(m, dict) or m.get("timestamp") is None:
                        continue
                    et, ts = m.get("event_type"), int(m["timestamp"])
                    if et == "book" and m.get("asset_id") in token_day:
                        tid, day = token_day[m["asset_id"]]
                        seq += 1
                        out.row(day, [ts, seq, tid, "R", "", "", ""])
                        for side, key in (("B", "bids"), ("A", "asks")):
                            for lvl in m.get(key) or []:
                                seq += 1
                                out.row(day, [ts, seq, tid, "L", side, lvl["price"], lvl["size"]])
                        n += 1
                    elif et == "price_change":
                        for pc in m.get("price_changes") or []:
                            if pc.get("asset_id") not in token_day:
                                continue
                            tid, day = token_day[pc["asset_id"]]
                            side = "B" if pc.get("side") == "BUY" else "A"
                            seq += 1
                            out.row(day, [ts, seq, tid, "L", side, pc["price"], pc["size"]])
                            n += 1
                    elif et == "last_trade_price" and m.get("asset_id") in token_day:
                        tid, day = token_day[m["asset_id"]]
                        seq += 1
                        out.row(day, [ts, seq, tid, "T", "", m["price"], m["size"]])
                        n += 1
        done.append(path)
        print(f"  {path.parent.name}: {n:,} events so far")
    out.close()
    return n


def _free_disk_if_needed(done: list[Path]) -> None:
    """Safety valve for small servers: below MIN_FREE_GB, delete raw order-book files of
    days already processed, except the most recent one (a contract's events can sit in the
    previous day's file). The raw files are a public download and can be fetched again."""
    if shutil.disk_usage(WORK).free >= MIN_FREE_GB * 1e9:
        return
    for old in done[:-1]:
        if old.exists():
            old.unlink()
            print(f"  low disk: deleted processed raw file {old.parent.name}/{old.name}")


CB_DAYS = RAW / "cb_days"


def split_coinbase() -> None:
    """One pass over every Coinbase download into data/raw/cb_days/<day>.csv (each day also
    holding the previous day's last two minutes), so a one-day build reads one small file.
    Skipped when the split is newer than every download."""
    sources = sorted(RAW.glob("coinbase*.csv"))
    marker = CB_DAYS / ".built"
    if marker.exists() and all(p.stat().st_mtime < marker.stat().st_mtime for p in sources):
        return
    if CB_DAYS.exists():
        shutil.rmtree(CB_DAYS)
    CB_DAYS.mkdir(parents=True)
    handles: dict[str, tuple] = {}

    def put(day: str, row: list[str]) -> None:
        if day not in handles:
            f = open(CB_DAYS / f"{day}.csv", "w", newline="")
            w = csv.writer(f)
            w.writerow(["ts_ms", "price", "size", "taker_sign"])
            handles[day] = (f, w)
        handles[day][1].writerow(row)

    for path in sources:
        with open(path) as f:
            r = csv.reader(f)
            next(r)
            for row in r:
                ts_s = int(row[0]) / 1000
                day = _day(ts_s)
                put(day, row)
                nxt = _day(ts_s + CB_CARRY_S)
                if nxt != day:
                    put(nxt, row)
    for f, _ in handles.values():
        f.close()
    marker.touch()
    print(f"split Coinbase trades into {len(handles)} day files")


def write_coinbase(days: set[str]) -> int:
    """Every coinbase*.csv download (each covers its own date range) routed into day files."""
    out = DayWriter("cb_trades.csv", ["ts_ms", "price", "size", "taker_sign"])
    n = 0
    if (CB_DAYS / ".built").exists():  # pre-split by pipeline.batch: read only these days
        for day in sorted(days):
            path = CB_DAYS / f"{day}.csv"
            if not path.exists():
                continue
            with open(path) as f:
                r = csv.reader(f)
                next(r)
                for row in r:
                    out.row(day, row)
                    if _day(int(row[0]) / 1000) == day:
                        n += 1
        out.close()
        return n
    for path in sorted(RAW.glob("coinbase*.csv")):
        with open(path) as f:
            r = csv.reader(f)
            next(r)
            for row in r:
                ts_s = int(row[0]) / 1000
                day = _day(ts_s)
                if day in days:
                    out.row(day, row)
                    n += 1
                nxt = _day(ts_s + CB_CARRY_S)  # last two minutes also go to the next day
                if nxt != day and nxt in days:
                    out.row(nxt, row)
    out.close()
    return n


def write_contract_list() -> None:
    """data/work/contracts.csv: every day folder's contracts, stacked."""
    with open(WORK / "contracts.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["window_start_s", "up_token", "outcome_up"])
        for day_file in sorted((WORK / "days").glob("*/contracts.csv")):
            with open(day_file) as g:
                r = csv.reader(g)
                next(r)
                w.writerows(r)


def main(only_days: set[str] | None = None) -> None:
    """only_days: write just these days' folders and keep the rest of data/work (used by
    pipeline.batch, which holds two raw days on disk at a time). Default: rebuild everything."""
    if only_days is None and WORK.exists():
        shutil.rmtree(WORK)
    WORK.mkdir(parents=True, exist_ok=True)
    raw_days = sorted(p.name for p in POLY.iterdir() if p.is_dir())
    keep = set(raw_days) if only_days is None else set(only_days) & set(raw_days)
    contracts = load_contracts()
    windows = sorted(c["window_start_s"] for c in contracts.values())
    chain = chainlink_outcomes(windows)

    rows, agree, checked, dropped = [], 0, 0, 0
    for c in sorted(contracts.values(), key=lambda c: c["window_start_s"]):
        g, k = c["gamma_outcome"], chain.get(c["window_start_s"])
        if g is not None and k is not None:
            checked += 1
            agree += g == k
            if g != k:
                dropped += 1
                continue
        outcome = g if g is not None else k
        if outcome is None or _day(c["window_start_s"]) not in keep:
            continue
        rows.append((c["window_start_s"], c["up_token"], outcome))

    token_day = {tok: (i + 1, _day(ws)) for i, (ws, tok, _) in enumerate(rows)}
    per_day = DayWriter("contracts.csv", ["window_start_s", "up_token", "outcome_up"])
    for ws, tok, outcome in rows:
        tid, day = token_day[tok]
        per_day.row(day, [ws, tid, outcome])
    per_day.close()
    write_contract_list()
    n = write_events(token_day)
    n_cb = write_coinbase({day for _, day in token_day.values()})

    shown = sorted(keep)
    print(f"days: {shown[0]} .. {shown[-1]} ({len(shown)})" if shown else "no days")
    print(f"contracts with an outcome: {len(rows)}")
    if checked:
        print(
            f"Gamma vs Chainlink outcome agreement: {agree}/{checked} "
            f"({agree / checked:.1%}); {dropped} disagreeing contracts dropped"
        )
    print(f"Polymarket book/trade events kept: {n:,}; Coinbase trades: {n_cb:,}")


if __name__ == "__main__":
    main()
