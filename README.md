# Does Coinbase order flow beat Polymarket's own odds?

Polymarket lists a new "Bitcoin Up or Down" contract every 5 minutes. It pays $1 if BTC
ends the window at or above where it started. With **60 seconds left**, the Up token's
order book already states a probability. This project asks one question:

> Do Coinbase BTC-USD trades, seen up to that moment, make the probability more accurate
> than the Polymarket book alone?

**Answer: yes.** On 264 later contracts the models never saw, adding Coinbase trades cut log
loss by 0.049 against the market's own price (95% interval −0.080 to −0.019).

## Result

Data: November 21–27, 2026 (7 days). Train on November 21–25 (the transformer holds out
November 25 for early stopping), test on November 26–27.
Scored at t = 240 s, 60 s before expiry.

| Model | Log loss | Brier | AUC |
|---|---|---|---|
| Market (Up-token midpoint) | 0.3104 | 0.0940 | 0.9408 |
| Logistic: book | 0.3194 | 0.0980 | 0.9372 |
| Logistic: book + Coinbase | **0.2611** | **0.0755** | 0.9602 |
| Transformer: book | 0.3154 | 0.0968 | 0.9414 |
| Transformer: book + Coinbase | **0.2605** | **0.0754** | 0.9592 |

Log-loss gap (negative = first model better), 95% paired-bootstrap interval over the 264 test
contracts:

| Comparison | Gap | 95% interval |
|---|---|---|
| Logistic book + Coinbase vs market | −0.049 | −0.080 to −0.019 |
| Logistic book + Coinbase vs logistic book | −0.058 | −0.091 to −0.026 |
| Transformer book + Coinbase vs market | −0.050 | −0.077 to −0.022 |
| Transformer book + Coinbase vs transformer book | −0.055 | −0.087 to −0.023 |
| Transformer book + Coinbase vs logistic book + Coinbase | −0.001 | −0.018 to +0.017 |

What it shows:

| Finding | Evidence |
|---|---|
| Coinbase trades carry information the Polymarket book has not priced in yet | Both model families improve on the market only when Coinbase fields are added |
| The gain is in the current state, not the path | The transformer reads all 48 five-second steps and ties the logistic model that sees only the cutoff second |

| Scope | Count |
|---|---|
| Contracts in the 7 days | 2,017 |
| Dropped: Gamma outcome disagrees with the Chainlink rule | 141 |
| Dropped: Up book one-sided at t = 240 s (no midpoint to compare against) | 957 |
| Scored (train 654, test 264) | 918 |

The result covers contracts whose book is still two-sided one minute before expiry.

## Does it make money? (backtest)

Decide at t = 235 s with the logistic book + Coinbase model; fill 5 s later at t = 240 s
against the quotes then standing (buy Up at the ask, or Down at 1 − bid), up to 100 shares or
the size shown, whichever is smaller; hold to expiry. Trade only when expected value per share
beats the taker fee. Fee = shares × 0.05 × p × (1 − p), the rate in each market's own fee
schedule. Test days November 26–27: 302 contracts with a two-sided book at t = 235 s.

| Minimum expected edge per share | Trades | Win rate | Avg price | Cost | P&L | Return on cost | P&L 95% interval |
|---|---|---|---|---|---|---|---|
| > fee | 253 | 45.1% | $0.42 | $8,630 | +$617 | +7.1% | −$218 to +$1,426 |
| > fee + 2¢ | 164 | 50.0% | $0.43 | $5,602 | +$868 | +15.5% | +$77 to +$1,662 |
| > fee + 5¢ | 102 | 52.9% | $0.45 | $3,418 | +$598 | +17.5% | −$75 to +$1,345 |

| Reading | Basis |
|---|---|
| Profitable after the spread and fees in every row | P&L positive at all three thresholds |
| Not yet conclusive | Two of three intervals include zero; only two test days |
| Not shown: queue position, slippage beyond the shown size, impact of our own orders | Fills assume the shown quote is still there 5 s later, up to its displayed size |

Interval: 2,000 bootstrap resamples of the trades.

## Pipeline

```text
public Polymarket capture ─┐                     ┌─ contracts.csv  (Up token, settled outcome)
(order book + trades,      ├─ prepare (Python) ──┼─ poly_events.csv (book snapshots, level
 Chainlink feed)           │                     │                   updates, trade prints)
Gamma API (token, outcome) ┤                     └─ cb_trades.csv   (ts, price, size, taker side)
Coinbase REST (every trade)┘                                 │
                                                             ▼
                                            replay (C++): rebuild the Up book and the
                                            Coinbase tape in event time; one feature row
                                            per contract per second (t = 1 … 240 s)
                                                             │
                                                             ▼
                                            evaluate (Python): train on early days,
                                            score later days at t = 240 s
```

| Step | Design choice | Reason |
|---|---|---|
| Data | Public capture `polydata5/polymarket-updown-5m-ws` + Coinbase's trade history | Weeks of data available now instead of recording for weeks |
| Outcome | Gamma's settled price, cross-checked against the market's own rule on the Chainlink feed (60 s TWAP at end ≥ spot at start); disagreements dropped | A wrong label silently corrupts every score |
| Book | Full L2 book per token; snapshots replace, `size = 0` deletes a level | Polymarket sends total size per level, not deltas |
| No look-ahead | A row at second *t* uses only events stamped strictly before window start + *t* | Tested: deleting every event after a cutoff leaves all earlier rows identical |
| Coinbase side | Coinbase reports the maker's side; the taker's side is the opposite | Signed flow must be the aggressor's direction |
| Memory | One folder per UTC day, events routed by token (no contract split at midnight); event files stay gzip-compressed and stream into the replay through a 30 s reorder buffer, with late arrivals counted | One raw day is ~3.75 GB compressed; the replay runs in megabytes on a 2 GB server |
| Split | Train on earlier days, test on the last days only | Shuffled splits leak the regime of the test days |

## Models (scored at t = 240 s, 60 s before expiry)

| Model | Inputs |
|---|---|
| Market | Up-token midpoint, taken as the probability |
| Logistic: book | Midpoint (logit), spread, top-of-book imbalance, recent prints |
| Logistic: book + Coinbase | The above + BTC return since the window opened, last-10 s return, signed taker flow (10 s, 60 s), trade count, 60 s realised volatility, return / volatility |
| Transformer: book / book + Coinbase | The same fields at every 5 s step from t = 5 to 240 s (48 steps) |

Scores: log loss and Brier (lower is better), AUC. Gaps carry a 95% paired-bootstrap interval
over test contracts.

| Transformer design choice | Reason |
|---|---|
| Output = market logit + learned correction; correction starts at zero | 654 training contracts are too few to relearn the price; the untrained model equals the market |
| 2 layers, width 32, 4 heads, dropout 0.1, weight decay 0.01 | Small enough not to memorise a few hundred sequences |
| One step every 5 s (48 steps) | Shorter sequences, less one-second noise |
| A one-sided book carries the last midpoint forward with a two-sided flag | Gaps are information, not rows to drop |
| Early stopping on the last training day (November 25); test days never touched | Model selection cannot see the test contracts |
| Average of 5 seeds | One seed's luck does not decide the table |

`pipeline.transformer` writes the checkpoint to `models/transformer.pt` and a manifest
(SHA-256 of the feature file, days, settings, git commit) to `models/manifest.json`.

## Run

```bash
pip install -r requirements.txt
pip install torch --index-url https://download.pytorch.org/whl/cpu   # for the transformer
export HF_TOKEN=...            # after accepting the dataset's terms on Hugging Face
scripts/run_all.sh 2026-11-21 2026-11-27 2    # start, end, number of test days
python -m pipeline.transformer --test-days 2
python -m pipeline.backtest --test-days 2
```

Results land in `results/results.csv`, `results/summary.json`, `results/run.log`,
`results/transformer.csv`, `results/transformer_summary.json`, `results/backtest.csv`
and `results/backtest_summary.json`.

## Tests

```bash
cmake -S . -B build && cmake --build build && ctest --test-dir build
python -m pytest
```

| Test | Checks |
|---|---|
| `replay/test_orderbook.cpp` | Level replace / delete, best-level ordering, crossed and one-sided books |
| `test_book_matches_quotes` | Replay midpoint equals the quoted midpoint at all 69,120 synthetic contract-seconds |
| `test_no_look_ahead` | Truncating all events at a cutoff changes no feature row up to the cutoff |
| `test_contracts_and_outcome_check` | Gamma and Chainlink outcomes agree; the Down token is filtered out |
| `test_coinbase_range` | The downloader returns every trade in range exactly once, with the taker's side |
| `test_evaluation_runs` | End-to-end run; on a market built with a 15 s lag, Coinbase data must help |
| `test_backtest_fee_and_pnl` | Fee formula, size cap and P&L on a hand-checked trade |
| `test_transformer_runs` | Transformer scores the same test contracts as the baselines and writes its manifest |

The synthetic market exists only to test the code; it says nothing about real markets.
