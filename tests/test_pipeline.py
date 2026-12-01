"""End-to-end checks on a fake market: prepare -> C++ replay -> evaluate.

1. The replay's midpoint equals the midpoint actually quoted at every second.
2. No look-ahead: deleting every event at or after a cutoff leaves every feature row up to
   that cutoff unchanged.
3. Outcomes from Gamma and from the Chainlink feed agree, and the Down token is filtered out.
4. The evaluation runs and, on a market built to lag, the Coinbase model beats the book.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
REPLAY = REPO / "build" / "replay"
sys.path.insert(0, str(REPO / "tests"))
from make_synthetic import make  # noqa: E402


def run(args: list[str], cwd: Path) -> str:
    env = {**os.environ, "PYTHONPATH": str(REPO)}
    out = subprocess.run(args, cwd=cwd, env=env, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr + out.stdout
    return out.stdout + out.stderr


@pytest.fixture(scope="module")
def world(tmp_path_factory: pytest.TempPathFactory) -> Path:
    if not REPLAY.exists():
        run(["cmake", "-S", ".", "-B", "build", "-DCMAKE_BUILD_TYPE=Release"], REPO)
        run(["cmake", "--build", "build", "-j"], REPO)
    root = tmp_path_factory.mktemp("market")
    make(root)
    log = run([sys.executable, "-m", "pipeline.prepare"], root)
    (root / "prepare.log").write_text(log)
    run([sys.executable, "-m", "pipeline.features"], root)
    return root


def test_contracts_and_outcome_check(world: Path) -> None:
    log = (world / "prepare.log").read_text()
    contracts = pd.read_csv(world / "data/work/contracts.csv")
    assert len(contracts) == 6 * 4 * 12
    assert "agreement: 288/288 (100.0%)" in log
    days = sorted((world / "data/work/days").iterdir())
    assert len(days) == 6
    events = pd.concat(pd.read_csv(d / "poly_events.csv.gz") for d in days)
    assert set(events["token"]) <= set(contracts["up_token"])  # Down token dropped


def test_book_matches_quotes(world: Path) -> None:
    f = pd.read_csv(world / "data/work/features.csv")
    truth = pd.read_csv(world / "truth_mid.csv").sort_values("ts_ms")
    ids = pd.read_csv(world / "data/work/contracts.csv")  # short ids replace raw tokens
    assert ids["window_start_s"].is_unique
    f["sample_ms"] = (f["window_start_s"] + f["t"]) * 1000
    checked = 0
    for ws, g in f.groupby("window_start_s"):
        q = truth[truth["window_start_s"] == ws]
        idx = np.searchsorted(q["ts_ms"].to_numpy(), g["sample_ms"].to_numpy(), side="left") - 1
        expected = q["mid"].to_numpy()[idx]
        assert np.allclose(g["poly_mid"].to_numpy(), expected, atol=1e-9), ws
        checked += len(g)
    assert checked == 288 * 240


def test_no_look_ahead(world: Path, tmp_path: Path) -> None:
    w = sorted((world / "data/work/days").iterdir())[2]  # a middle day
    contracts = pd.read_csv(w / "contracts.csv")
    cut_ms = (int(contracts["window_start_s"].iloc[20]) + 137) * 1000 + 250
    for src, name in (("poly_events.csv.gz", "poly_events.csv"), ("cb_trades.csv", "cb_trades.csv")):
        df = pd.read_csv(w / src, dtype=str)
        df[df["ts_ms"].astype(np.int64) < cut_ms].to_csv(tmp_path / name, index=False)
    run(
        [str(REPLAY), str(w / "contracts.csv"), str(tmp_path / "poly_events.csv")]
        + [str(tmp_path / "cb_trades.csv"), str(tmp_path / "features.csv")],
        tmp_path,
    )
    full = pd.read_csv(w / "features.csv")
    cut = pd.read_csv(tmp_path / "features.csv")
    keep = (full["window_start_s"] + full["t"]) * 1000 <= cut_ms
    assert keep.sum() > 20 * 240
    # Rows after the cut are empty in the cut run, so integer columns load as float there.
    pd.testing.assert_frame_equal(
        full[keep].reset_index(drop=True), cut[keep].reset_index(drop=True), check_dtype=False
    )


def test_evaluation_runs(world: Path) -> None:
    out = run([sys.executable, "-m", "pipeline.evaluate", "--test-days", "2"], world)
    assert "book + CB" in out
    summary = json.loads((world / "results/summary.json").read_text())
    gap = summary["log_loss_gaps"]["book + CB vs market"]
    assert gap["hi95"] < 0  # built-in lag: fresh Coinbase prices must help here


def test_transformer_runs(world: Path) -> None:
    pytest.importorskip("torch")
    out = run(
        [sys.executable, "-m", "pipeline.transformer", "--test-days", "2", "--seeds", "2",
         "--epochs", "40", "--patience", "10"],
        world,
    )
    assert "transformer: book + CB" in out
    table = pd.read_csv(world / "results/transformer.csv").set_index("model")
    # Same test contracts as pipeline.evaluate: the market row must match exactly.
    base = pd.read_csv(world / "results/results.csv").set_index("model")
    assert np.isclose(table.loc["market", "log_loss"], base.loc["market", "log_loss"])
    manifest = json.loads((world / "models/manifest.json").read_text())
    assert len(manifest["features_csv_sha256"]) == 64


def test_backtest_fee_and_pnl(world: Path) -> None:
    from pipeline.backtest import trades

    # One contract that settles Up; model 0.9, ask 0.7 with 50 shown, bid 0.68.
    t = trades(np.array([0.9]), np.array([0.7]), np.array([50.0]), np.array([0.68]),
               np.array([50.0]), np.array([1]), threshold=0.0, max_shares=100, rate=0.05)
    assert list(t["side"]) == ["Up"] and t["shares"].iloc[0] == 50  # capped by size shown
    fee = 50 * 0.05 * 0.7 * 0.3
    assert np.isclose(t["pnl"].iloc[0], 50 * (1 - 0.7) - fee)
    run([sys.executable, "-m", "pipeline.backtest", "--test-days", "2"], world)
    assert (world / "results/backtest_summary.json").exists()


def test_batch_matches_full_run(world: Path, tmp_path: Path) -> None:
    """Building one day at a time, deleting raw days as it goes, gives the same rows."""
    import shutil as sh

    copy = tmp_path / "w"
    sh.copytree(world / "data" / "raw", copy / "data" / "raw")
    days = sorted(p.name for p in (copy / "data/raw/hf/data").iterdir())
    run([sys.executable, "-m", "pipeline.batch", "--start", days[0], "--end", days[-1],
         "--no-download"], copy)
    full = pd.read_csv(world / "data/work/features.csv")
    batch = pd.read_csv(copy / "data/work/features.csv")
    pd.testing.assert_frame_equal(
        full.sort_values(["window_start_s", "t"]).reset_index(drop=True),
        batch.sort_values(["window_start_s", "t"]).reset_index(drop=True),
    )
    assert not (copy / "data/raw/hf/data" / days[0]).exists()  # finished raw days removed


def test_walkforward_runs(world: Path) -> None:
    run([sys.executable, "-m", "pipeline.walkforward", "--first-train-days", "3",
         "--step-days", "1"], world)
    s = json.loads((world / "results/walkforward_summary.json").read_text())
    assert s["test_days"] == 3 and s["weeks"] == 3  # days 4-6 each tested once
    lo, hi = s["pnl_day_bootstrap_95"]
    assert lo <= s["pnl"] <= hi
    # Built-in 15 s lag in the synthetic market: the model must beat the market price.
    assert s["log_loss_gap_day_bootstrap_95"][1] < 0


def test_keepalive_frames_are_skipped() -> None:
    from pipeline.prepare import _payload

    assert _payload("PONG") is None
    assert _payload('{"event_type": "book"}') == {"event_type": "book"}
