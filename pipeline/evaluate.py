"""Does Coinbase order flow improve on Polymarket's own odds with 60 seconds left?

    python -m pipeline.evaluate [--cutoff 240] [--test-days 4]

Reads data/work/features.csv (written by the C++ replay), keeps one row per contract at the
cutoff second, trains on the earlier days and scores the later days only:

  market            the Up token's order-book midpoint, taken as the probability
  logit: book       logistic regression on the book alone (midpoint, spread, imbalance, prints)
  logit: book + CB  the same plus Coinbase return, flow, trade count and volatility

Scores: log loss and Brier (lower is better), AUC. The gap to the market and to the
book-only model gets a 95% interval from a paired bootstrap over test contracts.
Writes results/results.csv and results/summary.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

WORK = Path("data/work")
OUT = Path("results")
EPS = 0.01  # a 1-cent floor/ceiling: a quoted 0 or 1 is never a literal certainty

BOOK = ["logit_mid", "poly_spread", "poly_imbalance", "poly_trades_10s"]
COINBASE = [
    "cb_ret_bp",
    "cb_ret_10s_bp",
    "cb_flow_10s",
    "cb_flow_60s",
    "cb_trades_10s",
    "cb_rv_60s_bp",
    "cb_ret_over_vol",
]


def read_features(keep_t) -> pd.DataFrame:
    """Rows of data/work/features.csv whose second t passes `keep_t` (a set of seconds or a
    function of the t column), read in chunks so the full table never sits in memory."""
    parts = []
    for chunk in pd.read_csv(WORK / "features.csv", chunksize=500_000):
        mask = chunk["t"].isin(keep_t) if isinstance(keep_t, (set, list)) else keep_t(chunk["t"])
        parts.append(chunk[mask])
    return pd.concat(parts, ignore_index=True)


def load(cutoff: int) -> pd.DataFrame:
    f = read_features({cutoff})
    f = f.dropna(subset=["poly_mid", "cb_ret_bp"])
    p = f["poly_mid"].clip(EPS, 1 - EPS)
    f["p_market"] = p
    f["logit_mid"] = np.log(p / (1 - p))
    # Move since the window opened, in units of recent volatility: the natural scale for
    # "is BTC far enough above its start price that Up is close to locked in".
    f["cb_ret_over_vol"] = f["cb_ret_bp"] / f["cb_rv_60s_bp"].replace(0, np.nan)
    f = f.replace([np.inf, -np.inf], np.nan).dropna(subset=BOOK + COINBASE)
    f["day"] = pd.to_datetime(f["window_start_s"], unit="s", utc=True).dt.date
    return f


def scores(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return {
        "log_loss": log_loss(y, p, labels=[0, 1]),
        "brier": brier_score_loss(y, p),
        "auc": roc_auc_score(y, p) if len(set(y)) == 2 else float("nan"),
    }


def per_contract_log_loss(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def bootstrap_gap(a: np.ndarray, b: np.ndarray, n: int = 2000, seed: int = 0) -> tuple:
    """Mean of (a - b) with a 95% paired-bootstrap interval; negative means a is better."""
    rng = np.random.default_rng(seed)
    d = a - b
    means = rng.choice(d, size=(n, len(d)), replace=True).mean(axis=1)
    return float(d.mean()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cutoff", type=int, default=240, help="seconds since window start")
    ap.add_argument("--test-days", type=int, default=4)
    a = ap.parse_args()

    f = load(a.cutoff)
    days = sorted(f["day"].unique())
    if len(days) <= a.test_days:
        raise SystemExit(f"need more than {a.test_days} days, have {len(days)}")
    test_days = set(days[-a.test_days :])
    train, test = f[~f["day"].isin(test_days)], f[f["day"].isin(test_days)]
    y_tr, y_te = train["outcome_up"].to_numpy(), test["outcome_up"].to_numpy()

    preds = {"market": test["p_market"].to_numpy()}
    for name, cols in (("logit: book", BOOK), ("logit: book + CB", BOOK + COINBASE)):
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
        model.fit(train[cols], y_tr)
        preds[name] = model.predict_proba(test[cols])[:, 1]

    rows = [{"model": k, **scores(y_te, v)} for k, v in preds.items()]
    table = pd.DataFrame(rows)
    ll = {k: per_contract_log_loss(y_te, v) for k, v in preds.items()}
    gaps = {
        "book + CB vs market": bootstrap_gap(ll["logit: book + CB"], ll["market"]),
        "book + CB vs book": bootstrap_gap(ll["logit: book + CB"], ll["logit: book"]),
    }

    OUT.mkdir(exist_ok=True)
    table.to_csv(OUT / "results.csv", index=False)
    summary = {
        "cutoff_second": a.cutoff,
        "train_days": [str(d) for d in days[: -a.test_days]],
        "test_days": [str(d) for d in days[-a.test_days :]],
        "train_contracts": int(len(train)),
        "test_contracts": int(len(test)),
        "test_up_rate": float(y_te.mean()),
        "log_loss_gaps": {k: dict(zip(("mean", "lo95", "hi95"), v)) for k, v in gaps.items()},
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))

    print(
        f"train {len(train)} contracts ({len(days) - a.test_days} days), "
        f"test {len(test)} contracts ({a.test_days} days), cutoff t={a.cutoff}s"
    )
    print(table.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    for k, (m, lo, hi) in gaps.items():
        print(f"log-loss gap, {k}: {m:+.4f}  [95% CI {lo:+.4f}, {hi:+.4f}]")


if __name__ == "__main__":
    main()
