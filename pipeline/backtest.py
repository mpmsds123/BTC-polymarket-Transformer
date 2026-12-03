"""Is the forecast worth money after the spread and Polymarket's fee?

    python -m pipeline.backtest [--test-days 2] [--delay 5] [--max-shares 100] [--fee-rate 0.05]

Decision: at second 240 - delay, the logistic book + Coinbase model (trained on the earlier
days exactly as in pipeline.evaluate, but at that second) gives q = P(Up).
Fill: `delay` seconds later, at second 240, against the quotes then standing:
  buy Up   at the best ask a,        expected value per share  q - a       - fee(a)
  buy Down at 1 - best bid b,        expected value per share  b - q       - fee(1 - b)
(the Down token is the complement of Up, so buying Down at 1 - b mirrors selling Up at b).
Trade the side whose expected value clears the threshold, size = min(max_shares, size shown
at that price). Hold to expiry: a share pays $1 if its side wins.

Fee, per Polymarket's schedule for BTC 5-minute markets (taker only):
  fee = shares x fee_rate x p x (1 - p)

Writes results/backtest.csv and results/backtest_summary.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from pipeline.evaluate import BOOK, COINBASE, WORK, load, read_features

OUT = Path("results")
FILL_SECOND = 240


def fee(shares: np.ndarray, p: np.ndarray, rate: float) -> np.ndarray:
    return shares * rate * p * (1 - p)


def trades(q, ask, ask_size, bid, bid_size, y, threshold, max_shares, rate) -> pd.DataFrame:
    """One row per contract traded; contracts with no side worth trading are left out."""
    ev_up = q - ask - rate * ask * (1 - ask)
    ev_dn = bid - q - rate * bid * (1 - bid)
    ev_up = np.where(np.isnan(ask), -np.inf, ev_up)
    ev_dn = np.where(np.isnan(bid), -np.inf, ev_dn)
    up = ev_up >= ev_dn
    ev = np.where(up, ev_up, ev_dn)
    go = ev > threshold
    price = np.where(up, ask, 1 - bid)
    shown = np.where(up, ask_size, bid_size)
    shares = np.minimum(max_shares, np.nan_to_num(shown))
    win = np.where(up, y == 1, y == 0)
    cost = shares * price + fee(shares, price, rate)
    pnl = shares * win - cost
    t = pd.DataFrame(
        {"side": np.where(up, "Up", "Down"), "price": price, "shares": shares,
         "expected_edge": ev, "won": win, "cost": cost, "pnl": pnl}
    )
    return t[go & (shares > 0)]


def summarise(t: pd.DataFrame, n_contracts: int, seed: int = 0) -> dict:
    if t.empty:
        return {"trades": 0, "contracts": n_contracts}
    rng = np.random.default_rng(seed)
    boot = rng.choice(t["pnl"].to_numpy(), size=(2000, len(t)), replace=True).sum(axis=1)
    return {
        "contracts": n_contracts,
        "trades": int(len(t)),
        "win_rate": float(t["won"].mean()),
        "avg_price": float(t["price"].mean()),
        "shares": float(t["shares"].sum()),
        "cost": float(t["cost"].sum()),
        "pnl": float(t["pnl"].sum()),
        "return_on_cost": float(t["pnl"].sum() / t["cost"].sum()),
        "pnl_lo95": float(np.quantile(boot, 0.025)),
        "pnl_hi95": float(np.quantile(boot, 0.975)),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-days", type=int, default=2)
    ap.add_argument("--delay", type=int, default=5, help="seconds from decision to fill")
    ap.add_argument("--max-shares", type=float, default=100)
    ap.add_argument("--fee-rate", type=float, default=0.05)
    a = ap.parse_args()
    decide = FILL_SECOND - a.delay

    f = load(decide)  # two-sided book at the decision second, as in pipeline.evaluate
    days = sorted(f["day"].unique())
    test_days = set(days[-a.test_days :])
    train, test = f[~f["day"].isin(test_days)], f[f["day"].isin(test_days)]
    cols = BOOK + COINBASE
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    model.fit(train[cols], train["outcome_up"])
    q = model.predict_proba(test[cols])[:, 1]

    raw = read_features({FILL_SECOND})
    fill = raw[raw["t"] == FILL_SECOND].set_index("window_start_s")
    fill = fill.reindex(test["window_start_s"].to_numpy())
    quotes = dict(
        ask=fill["poly_ask"].to_numpy(), ask_size=fill["poly_ask_size"].to_numpy(),
        bid=fill["poly_bid"].to_numpy(), bid_size=fill["poly_bid_size"].to_numpy(),
    )
    y = test["outcome_up"].to_numpy()

    rows, logs = [], {}
    for label, rate in (("fee as charged", a.fee_rate), ("no fee", 0.0)):
        for thr in (0.0, 0.02, 0.05):
            t = trades(q, **quotes, y=y, threshold=thr, max_shares=a.max_shares, rate=rate)
            s = summarise(t, len(test))
            rows.append({"fees": label, "min_edge": thr, **s})
            if label == "fee as charged" and thr == 0.0:
                logs = t
    table = pd.DataFrame(rows)

    OUT.mkdir(exist_ok=True)
    table.to_csv(OUT / "backtest.csv", index=False)
    logs.assign(window_start_s=test["window_start_s"].to_numpy()[logs.index]).to_csv(
        OUT / "backtest_trades.csv", index=False
    )
    summary = {
        "decision_second": decide,
        "fill_second": FILL_SECOND,
        "fee_rate": a.fee_rate,
        "max_shares": a.max_shares,
        "test_days": [str(d) for d in sorted(test_days)],
        "rows": rows,
    }
    (OUT / "backtest_summary.json").write_text(json.dumps(summary, indent=2))

    print(
        f"decide at t={decide}s, fill at t={FILL_SECOND}s against the standing quotes, "
        f"up to {a.max_shares:g} shares, fee rate {a.fee_rate}, {len(test)} test contracts"
    )
    show = ["fees", "min_edge", "trades", "win_rate", "avg_price", "cost", "pnl",
            "return_on_cost", "pnl_lo95", "pnl_hi95"]
    print(table.reindex(columns=show).to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
