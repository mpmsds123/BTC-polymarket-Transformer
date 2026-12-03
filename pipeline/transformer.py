"""A small transformer over each contract's first four minutes, against the same baselines.

    python -m pipeline.transformer [--cutoff 240] [--test-days 2] [--seeds 5] [--epochs 300]

Uses the same contracts, the same cutoff and the same train / test days as
pipeline.evaluate, so every row of the table is scored on identical test contracts.

Input: one step every 5 seconds from t = 5 to t = cutoff (48 steps), each with the
Polymarket book fields and, for the full model, the Coinbase fields at that second.
Output: P(Up). The model starts from the market's own price at the cutoff and learns a
correction to it: final logit = market logit + head(transformer state).

Writes results/transformer.csv, results/transformer_summary.json and, for the full model,
models/transformer.pt with models/manifest.json (data hash, days, settings, git commit).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from pipeline.evaluate import (
    read_features,
    BOOK,
    COINBASE,
    EPS,
    WORK,
    bootstrap_gap,
    load,
    per_contract_log_loss,
    scores,
)
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

OUT = Path("results")
MODELS = Path("models")
STEP = 5  # seconds between steps

SEQ_BOOK = ["logit_mid", "two_sided", "poly_spread", "poly_imbalance", "log_trades"]
SEQ_CB = [
    "cb_ret_bp",
    "cb_ret_10s_bp",
    "cb_flow_10s",
    "cb_flow_60s",
    "log_cb_trades",
    "cb_rv_60s_bp",
    "cb_ret_over_vol",
]


def sequences(features: pd.DataFrame, windows: np.ndarray, cutoff: int) -> pd.DataFrame:
    """Per-step inputs for the given contracts; gaps in the book are filled, not dropped."""
    f = features[features["window_start_s"].isin(windows)]
    f = f[(f["t"] % STEP == 0) & (f["t"] <= cutoff)].sort_values(["window_start_s", "t"]).copy()
    f["two_sided"] = f["poly_mid"].notna().astype(float)
    p = f["poly_mid"].clip(EPS, 1 - EPS)
    f["logit_mid"] = np.log(p / (1 - p))
    # A one-sided book has no midpoint: carry the last two-sided one forward, else 0 (= 50%).
    f["logit_mid"] = f.groupby("window_start_s")["logit_mid"].ffill().fillna(0.0)
    f["poly_spread"] = f["poly_spread"].fillna(1.0)
    f["poly_imbalance"] = f["poly_imbalance"].fillna(0.0)
    f["log_trades"] = np.log1p(f["poly_trades_10s"])
    f["log_cb_trades"] = np.log1p(f["cb_trades_10s"])
    rv = f["cb_rv_60s_bp"].replace(0, np.nan)
    f["cb_ret_over_vol"] = (f["cb_ret_bp"] / rv).clip(-20, 20)
    f[SEQ_CB] = f[SEQ_CB].fillna(0.0)
    return f


def to_tensor(seq: pd.DataFrame, windows: np.ndarray, cols: list[str], steps: int) -> np.ndarray:
    x = seq.set_index(["window_start_s", "t"])[cols]
    idx = pd.MultiIndex.from_product([windows, range(STEP, steps * STEP + 1, STEP)])
    return x.reindex(idx).to_numpy(dtype=np.float32).reshape(len(windows), steps, len(cols))


class SeqModel(nn.Module):
    def __init__(self, n_in: int, steps: int, d: int = 32, layers: int = 2, heads: int = 4):
        super().__init__()
        self.inp = nn.Linear(n_in, d)
        self.pos = nn.Parameter(torch.zeros(1, steps, d))
        layer = nn.TransformerEncoderLayer(
            d, heads, dim_feedforward=2 * d, dropout=0.1, batch_first=True
        )
        self.enc = nn.TransformerEncoder(layer, layers)
        self.head = nn.Linear(d, 1)
        nn.init.zeros_(self.head.weight)  # untrained model = the market's own price
        nn.init.zeros_(self.head.bias)

    def forward(self, x: torch.Tensor, market_logit: torch.Tensor) -> torch.Tensor:
        h = self.enc(self.inp(x) + self.pos)
        return market_logit + self.head(h[:, -1]).squeeze(-1)


def fit_one(xtr, mtr, ytr, xva, mva, yva, seed: int, epochs: int, patience: int) -> SeqModel:
    torch.manual_seed(seed)
    model = SeqModel(xtr.shape[-1], xtr.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    lossf = nn.BCEWithLogitsLoss()
    best, best_state, wait = float("inf"), None, 0
    gen = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        model.train()
        for b in torch.randperm(len(xtr), generator=gen).split(64):
            opt.zero_grad()
            lossf(model(xtr[b], mtr[b]), ytr[b]).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            val = lossf(model(xva, mva), yva).item()
        if val < best - 1e-5:
            best, wait = val, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model


def run_variant(seq, cols, tr_w, va_w, te_w, y, mkt, steps, seeds, epochs, patience):
    """Train `seeds` models on the training days (last one held out for early stopping);
    return the averaged test probability, the models and the scaling used."""
    xs = {k: to_tensor(seq, w, cols, steps) for k, w in (("tr", tr_w), ("va", va_w), ("te", te_w))}
    mu = xs["tr"].reshape(-1, len(cols)).mean(0)
    sd = xs["tr"].reshape(-1, len(cols)).std(0) + 1e-6
    t = {k: torch.tensor((v - mu) / sd) for k, v in xs.items()}
    tm = {k: torch.tensor(mkt[k], dtype=torch.float32) for k in mkt}
    ty = {k: torch.tensor(y[k], dtype=torch.float32) for k in y}
    models, probs = [], []
    for s in range(seeds):
        m = fit_one(t["tr"], tm["tr"], ty["tr"], t["va"], tm["va"], ty["va"], s, epochs, patience)
        with torch.no_grad():
            probs.append(torch.sigmoid(m(t["te"], tm["te"])).numpy())
        models.append(m)
    return np.mean(probs, axis=0), models, (mu, sd)


def git_commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except Exception:
        return "unknown"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cutoff", type=int, default=240)
    ap.add_argument("--test-days", type=int, default=2)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--patience", type=int, default=30)
    a = ap.parse_args()
    steps = a.cutoff // STEP

    f = load(a.cutoff)  # the exact contracts pipeline.evaluate scores
    days = sorted(f["day"].unique())
    if len(days) <= a.test_days + 1:
        raise SystemExit(f"need more than {a.test_days + 1} days, have {len(days)}")
    test_days, val_day = days[-a.test_days :], days[-a.test_days - 1]
    tr, va = f[f["day"] < val_day], f[f["day"] == val_day]
    fit, te = f[f["day"] <= val_day], f[f["day"].isin(test_days)]

    w = {k: d["window_start_s"].to_numpy() for k, d in (("tr", tr), ("va", va), ("te", te))}
    y = {k: d["outcome_up"].to_numpy() for k, d in (("tr", tr), ("va", va), ("te", te))}
    mkt = {k: d["logit_mid"].to_numpy() for k, d in (("tr", tr), ("va", va), ("te", te))}

    # Baselines, trained on all training days as in pipeline.evaluate.
    preds = {"market": te["p_market"].to_numpy()}
    for name, cols in (("logit: book", BOOK), ("logit: book + CB", BOOK + COINBASE)):
        m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
        m.fit(fit[cols], fit["outcome_up"])
        preds[name] = m.predict_proba(te[cols])[:, 1]

    raw = read_features(lambda t: (t % STEP == 0) & (t <= a.cutoff))
    seq = sequences(raw, f["window_start_s"].to_numpy(), a.cutoff)
    args = (w["tr"], w["va"], w["te"], y, mkt, steps, a.seeds, a.epochs, a.patience)
    preds["transformer: book"], _, _ = run_variant(seq, SEQ_BOOK, *args)
    preds["transformer: book + CB"], models, (mu, sd) = run_variant(seq, SEQ_BOOK + SEQ_CB, *args)

    y_te = y["te"]
    table = pd.DataFrame([{"model": k, **scores(y_te, v)} for k, v in preds.items()])
    ll = {k: per_contract_log_loss(y_te, v) for k, v in preds.items()}
    pairs = (
        ("transformer: book + CB", "market"),
        ("transformer: book + CB", "transformer: book"),
        ("transformer: book + CB", "logit: book + CB"),
    )
    gaps = {f"{a_} vs {b_}": bootstrap_gap(ll[a_], ll[b_]) for a_, b_ in pairs}

    OUT.mkdir(exist_ok=True)
    table.to_csv(OUT / "transformer.csv", index=False)
    summary = {
        "cutoff_second": a.cutoff,
        "step_seconds": STEP,
        "train_days": [str(d) for d in days if d < val_day],
        "early_stopping_day": str(val_day),
        "test_days": [str(d) for d in test_days],
        "contracts": {"train": len(tr), "early_stopping": len(va), "test": len(te)},
        "seeds": a.seeds,
        "log_loss_gaps": {k: dict(zip(("mean", "lo95", "hi95"), v)) for k, v in gaps.items()},
    }
    (OUT / "transformer_summary.json").write_text(json.dumps(summary, indent=2))

    MODELS.mkdir(exist_ok=True)
    torch.save(
        {
            "inputs": SEQ_BOOK + SEQ_CB,
            "mean": mu.tolist(),
            "std": sd.tolist(),
            "steps": steps,
            "states": [m.state_dict() for m in models],
        },
        MODELS / "transformer.pt",
    )
    manifest = {
        "features_csv_sha256": hashlib.sha256((WORK / "features.csv").read_bytes()).hexdigest(),
        "git_commit": git_commit(),
        "command": f"python -m pipeline.transformer --cutoff {a.cutoff} --test-days "
        f"{a.test_days} --seeds {a.seeds} --epochs {a.epochs} --patience {a.patience}",
        **{k: summary[k] for k in ("train_days", "early_stopping_day", "test_days")},
    }
    (MODELS / "manifest.json").write_text(json.dumps(manifest, indent=2))

    print(
        f"train {len(tr)} + early-stopping {len(va)} contracts, test {len(te)} contracts "
        f"({', '.join(map(str, test_days))}), cutoff t={a.cutoff}s, {a.seeds} seeds"
    )
    print(table.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    for k, (m_, lo, hi) in gaps.items():
        print(f"log-loss gap, {k}: {m_:+.4f}  [95% CI {lo:+.4f}, {hi:+.4f}]")


if __name__ == "__main__":
    main()
