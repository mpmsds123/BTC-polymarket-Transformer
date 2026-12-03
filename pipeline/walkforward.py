"""Walk-forward test over every available day, with one trading rule fixed in advance.

    python -m pipeline.walkforward [--first-train-days 14] [--step-days 7]

Each week: train the logistic book + Coinbase model on all earlier days, then score and trade
the next `step-days` days, which the model has not seen. Every day after the first training
window is tested exactly once.

Fixed rule (the "> fee" row of pipeline.backtest, chosen before this run): decide at t = 235 s,
fill at t = 240 s against the standing quotes, trade the side whose expected value per share
beats Polymarket's taker fee, up to 100 shares or the size shown, hold to expiry.

Uncertainty is computed by resampling whole days (contracts on one day share market
conditions), not single trades.

Writes results/walkforward_trades.csv, results/walkforward_weeks.csv and
results/walkforward_summary.json.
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

from pipeline.backtest import FILL_SECOND, trades
from pipeline.evaluate import BOOK, COINBASE, WORK, load, read_features, per_contract_log_loss

OUT = Path("results")
COLS = BOOK + COINBASE


def fit(train: pd.DataFrame):
    m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    return m.fit(train[COLS], train["outcome_up"])


def day_bootstrap(values: pd.Series, days: pd.Series, n: int = 5000, seed: int = 0) -> tuple:
    """Total of `values` with a 95% interval from resampling whole days."""
    per_day = values.groupby(days).sum()
    rng = np.random.default_rng(seed)
    draws = rng.choice(per_day.to_numpy(), size=(n, len(per_day)), replace=True).sum(axis=1)
    return float(per_day.sum()), float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))


def day_bootstrap_mean(values: pd.Series, days: pd.Series, n: int = 5000, seed: int = 0):
    """Mean of `values` per contract with a 95% interval from resampling whole days."""
    g = values.groupby(days)
    sums, counts = g.sum().to_numpy(), g.count().to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(sums), size=(n, len(sums)))
    draws = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
    return float(sums.sum() / counts.sum()), float(np.quantile(draws, 0.025)), float(
        np.quantile(draws, 0.975))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--first-train-days", type=int, default=14)
    ap.add_argument("--step-days", type=int, default=7)
    ap.add_argument("--delay", type=int, default=5)
    ap.add_argument("--max-shares", type=float, default=100)
    ap.add_argument("--fee-rate", type=float, default=0.05)
    a = ap.parse_args()

    decide = load(FILL_SECOND - a.delay)  # decision rows: two-sided book at t = 235 s
    score = load(FILL_SECOND)  # forecast rows: two-sided book at t = 240 s
    raw = read_features({FILL_SECOND})
    fill = raw[raw["t"] == FILL_SECOND].set_index("window_start_s")
    days = sorted(decide["day"].unique())
    if len(days) <= a.first_train_days:
        raise SystemExit(f"need more than {a.first_train_days} days, have {len(days)}")

    trade_rows, score_rows, weeks = [], [], []
    for start in range(a.first_train_days, len(days), a.step_days):
        test_days, first = days[start : start + a.step_days], days[start]
        # Trading model (t = 235 s) and forecast model (t = 240 s), both trained on the past only.
        tr, te = decide[decide["day"] < first], decide[decide["day"].isin(test_days)]
        q = fit(tr).predict_proba(te[COLS])[:, 1]
        f = fill.reindex(te["window_start_s"].to_numpy())
        t = trades(
            q, f["poly_ask"].to_numpy(), f["poly_ask_size"].to_numpy(),
            f["poly_bid"].to_numpy(), f["poly_bid_size"].to_numpy(),
            te["outcome_up"].to_numpy(), threshold=0.0, max_shares=a.max_shares, rate=a.fee_rate,
        )
        t = t.assign(window_start_s=te["window_start_s"].to_numpy()[t.index],
                     day=te["day"].to_numpy()[t.index])
        trade_rows.append(t)

        str_, ste = score[score["day"] < first], score[score["day"].isin(test_days)]
        y = ste["outcome_up"].to_numpy()
        p = fit(str_).predict_proba(ste[COLS])[:, 1]
        score_rows.append(pd.DataFrame({
            "day": ste["day"].to_numpy(),
            "ll_model": per_contract_log_loss(y, p),
            "ll_market": per_contract_log_loss(y, ste["p_market"].to_numpy()),
        }))
        weeks.append({
            "test_from": str(first), "test_to": str(test_days[-1]), "train_days": start,
            "contracts": len(te), "trades": len(t), "cost": float(t["cost"].sum()),
            "pnl": float(t["pnl"].sum()),
        })

    tr_all = pd.concat(trade_rows, ignore_index=True)
    sc_all = pd.concat(score_rows, ignore_index=True)
    pnl, lo, hi = day_bootstrap(tr_all["pnl"], tr_all["day"])
    per_trade = tr_all["pnl"]
    gap = sc_all["ll_model"] - sc_all["ll_market"]
    g_mean, g_lo, g_hi = day_bootstrap_mean(gap, sc_all["day"])
    n_sc = len(sc_all)
    test_days_all = sorted(sc_all["day"].unique())
    summary = {
        "rule": "edge > fee, decide t=235 s, fill t=240 s, <=100 shares, hold to expiry",
        "fee_rate": a.fee_rate,
        "test_days": len(test_days_all),
        "test_from": str(test_days_all[0]),
        "test_to": str(test_days_all[-1]),
        "trades": int(len(tr_all)),
        "win_rate": float(tr_all["won"].mean()),
        "cost": float(tr_all["cost"].sum()),
        "pnl": pnl,
        "return_on_cost": pnl / float(tr_all["cost"].sum()),
        "pnl_day_bootstrap_95": [lo, hi],
        "t_per_trade": float(per_trade.mean() / (per_trade.std(ddof=1) / np.sqrt(len(per_trade)))),
        "profitable_weeks": int(sum(w["pnl"] > 0 for w in weeks)),
        "weeks": len(weeks),
        "scored_contracts": n_sc,
        "log_loss_gap_vs_market": g_mean,
        "log_loss_gap_day_bootstrap_95": [g_lo, g_hi],
    }
    OUT.mkdir(exist_ok=True)
    tr_all.to_csv(OUT / "walkforward_trades.csv", index=False)
    pd.DataFrame(weeks).to_csv(OUT / "walkforward_weeks.csv", index=False)
    (OUT / "walkforward_summary.json").write_text(json.dumps(summary, indent=2))

    print(pd.DataFrame(weeks).to_string(index=False, float_format=lambda x: f"{x:.1f}"))
    for k, v in summary.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
