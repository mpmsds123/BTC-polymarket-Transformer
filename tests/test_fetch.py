"""The Coinbase downloader against a fake API: it must return every trade in the date range
exactly once, oldest-first order not required, and flip Coinbase's maker side to the taker's."""

from __future__ import annotations

import csv
from datetime import datetime, timezone

import pipeline.fetch as fetch

DAY0 = int(datetime(2026, 11, 1, tzinfo=timezone.utc).timestamp())
N = 30_000  # one trade every 10 s from 2026-10-31 00:00 for ~3.5 days


def _trade(i: int) -> dict:
    ts = DAY0 - 86_400 + i * 10
    iso = datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000000Z")
    return {"trade_id": i, "time": iso, "price": "90000.00", "size": "0.01",
            "side": "buy" if i % 2 else "sell"}


def fake_get(_session, after, limit):
    hi = N + 1 if after is None else min(after, N + 1)  # ids strictly below `after`
    return [_trade(i) for i in range(hi - 1, max(hi - 1 - limit, 0), -1)]


def test_coinbase_range(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(fetch, "_cb_get", fake_get)
    monkeypatch.setattr(fetch.time, "sleep", lambda s: None)
    monkeypatch.setattr(fetch, "RAW", tmp_path)
    fetch.fetch_coinbase("2026-11-01", "2026-11-02")
    with open(tmp_path / "coinbase_btc_usd.csv") as f:
        rows = list(csv.DictReader(f))
    ts = sorted(int(r["ts_ms"]) // 1000 for r in rows)
    assert ts[0] == DAY0 and ts[-1] == DAY0 + 2 * 86_400 - 10
    assert len(ts) == len(set(ts)) == 2 * 8_640
    first = next(r for r in rows if int(r["ts_ms"]) // 1000 == DAY0)
    trade_id = (DAY0 - (DAY0 - 86_400)) // 10
    assert int(first["taker_sign"]) == (-1 if trade_id % 2 else 1)  # maker buy -> taker sold


def test_condition_id_scan(tmp_path, monkeypatch) -> None:
    import gzip
    import json

    cid = "0x" + "ab" * 32
    day = tmp_path / "2026-11-01"
    day.mkdir()
    frames = [
        {"recv_ts": 1.0, "raw": json.dumps({"event_type": "book", "market": cid, "asset_id": "1"})},
        {"recv_ts": 2.0, "raw": json.dumps([{"event_type": "book", "market": cid}])},
        {"recv_ts": 3.0, "event": "connect", "raw": None},
    ]
    with gzip.open(day / "BTC_clob.jsonl.gz", "wt") as f:
        f.write("\n".join(json.dumps(x) for x in frames) + "\n")
    monkeypatch.setattr(fetch, "POLY", tmp_path)
    assert fetch.condition_ids() == [cid]


def test_coinbase_resume(tmp_path, monkeypatch) -> None:
    """An interrupted download resumes below its oldest saved trade: same rows as a clean run."""
    monkeypatch.setattr(fetch, "_cb_get", fake_get)
    monkeypatch.setattr(fetch.time, "sleep", lambda s: None)
    monkeypatch.setattr(fetch, "RAW", tmp_path)
    fetch.fetch_coinbase("2026-11-01", "2026-11-02")
    full = (tmp_path / "coinbase_btc_usd.csv").read_text().splitlines()
    (tmp_path / "coinbase_btc_usd.done").unlink()
    (tmp_path / "coinbase_btc_usd.csv").write_text("\n".join(full[:7001]) + "\n" + full[7001][:9])  # cut mid-row
    fetch.fetch_coinbase("2026-11-01", "2026-11-02")
    resumed = (tmp_path / "coinbase_btc_usd.csv").read_text().splitlines()
    assert sorted(resumed[1:]) == sorted(full[1:])
