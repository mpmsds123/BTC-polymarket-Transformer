"""Write a small fake market in the exact raw formats the pipeline downloads.

The fake BTC price is a random walk; the Polymarket book quotes a probability computed from
a stale (15-second-old) price, so fresh Coinbase trades carry information the book has not
priced yet. The known midpoint of every quote is saved to truth_mid.csv so the tests can
check the C++ book reconstruction against it. Nothing here is evidence about real markets.
"""

from __future__ import annotations

import csv
import gzip
import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

WINDOW_S = 300
SIGMA = 1.0e-4  # per-second volatility of log price
LAG_S = 15  # the book prices BTC this many seconds late


def _phi(x: float) -> float:
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def _env(ts_s: float, payload: object) -> str:
    return json.dumps({"recv_ts": ts_s, "event": None, "raw": json.dumps(payload)})


def make(root: Path, days: int = 6, hours_per_day: int = 4, seed: int = 7) -> None:
    rng = np.random.default_rng(seed)
    raw = root / "data" / "raw"
    (raw / "hf" / "data").mkdir(parents=True, exist_ok=True)
    day0 = datetime(2026, 11, 1, tzinfo=timezone.utc)

    gamma, cb_rows, truth = [], [], []
    log_p = math.log(90_000.0)
    for d in range(days):
        day = day0 + timedelta(days=d)
        start_s = int(day.timestamp())
        n_s = hours_per_day * 3600 + WINDOW_S + 120
        steps = rng.normal(0, SIGMA, n_s)
        path = np.exp(log_p + np.cumsum(steps))  # price at second start_s - 60 + k
        log_p = math.log(path[-1])
        t0 = start_s - 60

        def px(sec: float) -> float:
            k = int(sec - t0)
            return float(path[min(max(k, 0), len(path) - 1)])

        for k in range(len(path)):
            for j in range(rng.integers(1, 4)):  # 1-3 Coinbase trades a second
                ts_ms = (t0 + k) * 1000 + int(rng.integers(0, 1000))
                sign = 1 if rng.random() < 0.5 else -1
                cb_rows.append([ts_ms, f"{path[k]:.2f}", f"{rng.exponential(0.05):.6f}", sign])

        clob, rtds = [], []
        for k in range(len(path)):  # Chainlink spot and 60-second TWAP once a second
            ts = (t0 + k) * 1000
            twap = float(np.mean(path[max(0, k - 59) : k + 1]))
            for topic, val in (
                ("crypto_prices_chainlink", float(path[k])),
                ("crypto_prices_twap_sixty", twap),
            ):
                payload = {"symbol": "btc/usd", "timestamp": ts, "value": val}
                rtds.append(
                    _env(ts / 1000, {"topic": topic, "type": "update", "payload": payload})
                )

        for w in range(hours_per_day * 12):
            ws = start_s + w * WINDOW_S
            cond = f"0xcond{ws}"
            up, down = f"{ws}1", f"{ws}2"
            s0 = px(ws)
            twap_end = float(np.mean([px(ws + WINDOW_S - j) for j in range(60)]))
            outcome = int(twap_end >= s0)
            gamma.append(
                {
                    "conditionId": cond,
                    "slug": f"btc-updown-5m-{ws}",
                    "outcomes": json.dumps(["Up", "Down"]),
                    "clobTokenIds": json.dumps([up, down]),
                    "outcomePrices": json.dumps(["1", "0"] if outcome else ["0", "1"]),
                }
            )
            prev = None
            for tick in range(-60, WINDOW_S, 2):  # requote every 2 seconds
                ts = ws + tick
                stale = px(ts - LAG_S) if tick > LAG_S else s0
                rem = max(WINDOW_S - tick, 1)
                p = _phi(math.log(stale / s0) / (SIGMA * math.sqrt(rem + 30)))
                mid = min(max(round(p, 2), 0.02), 0.98)
                bid, ask = round(mid - 0.01, 2), round(mid + 0.01, 2)
                ts_ms = ts * 1000 + 500
                if prev is None:
                    clob.append(
                        _env(
                            ts + 0.5,
                            [
                                {
                                    "event_type": "book",
                                    "market": cond,
                                    "asset_id": tok,
                                    "timestamp": str(ts_ms),
                                    "bids": [{"price": f"{b:.2f}", "size": "100"}],
                                    "asks": [{"price": f"{a:.2f}", "size": "80"}],
                                }
                                for tok, b, a in ((up, bid, ask), (down, 1 - ask, 1 - bid))
                            ],
                        )
                    )
                else:
                    pb, pa = prev
                    changes = []
                    if pb != bid:
                        changes += [(pb, "0", "BUY"), (bid, "100", "BUY")]
                    if pa != ask:
                        changes += [(pa, "0", "SELL"), (ask, "80", "SELL")]
                    if changes:
                        clob.append(
                            _env(
                                ts + 0.5,
                                {
                                    "event_type": "price_change",
                                    "market": cond,
                                    "timestamp": str(ts_ms),
                                    "price_changes": [
                                        {"asset_id": up, "price": f"{q:.2f}", "size": s, "side": sd}
                                        for q, s, sd in changes
                                    ]
                                    + [  # the Down token moves too; the pipeline must drop it
                                        {
                                            "asset_id": down,
                                            "price": f"{1 - q:.2f}",
                                            "size": s,
                                            "side": "SELL" if sd == "BUY" else "BUY",
                                        }
                                        for q, s, sd in changes
                                    ],
                                },
                            )
                        )
                    if rng.random() < 0.3:
                        clob.append(
                            _env(
                                ts + 0.6,
                                {
                                    "event_type": "last_trade_price",
                                    "market": cond,
                                    "asset_id": up,
                                    "price": f"{ask:.2f}",
                                    "size": "10",
                                    "side": "BUY",
                                    "timestamp": str(ts_ms + 100),
                                },
                            )
                        )
                prev = (bid, ask)
                truth.append([ws, ts_ms, up, (bid + ask) / 2])

        out = raw / "hf" / "data" / day.date().isoformat()
        out.mkdir(parents=True, exist_ok=True)
        with gzip.open(out / "BTC_clob.jsonl.gz", "wt") as f:
            f.write("\n".join(clob) + "\n")
        with gzip.open(out / "BTC_rtds.jsonl.gz", "wt") as f:
            f.write("\n".join(rtds) + "\n")

    (raw / "gamma_markets.json").write_text(json.dumps(gamma))
    with open(raw / "coinbase_btc_usd.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ts_ms", "price", "size", "taker_sign"])
        w.writerows(cb_rows)
    with open(root / "truth_mid.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["window_start_s", "ts_ms", "token", "mid"])
        w.writerows(truth)


if __name__ == "__main__":
    make(Path("."))
