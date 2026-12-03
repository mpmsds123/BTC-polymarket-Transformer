# Does Coinbase order flow beat Polymarket's own odds?

Polymarket lists a new "Bitcoin Up or Down" contract every 5 minutes. It pays $1 if BTC
ends the window at or above where it started. With **60 seconds left**, the Up token's
order book already states a probability. This project asks one question:

> Do Coinbase BTC-USD trades, seen up to that moment, make the probability more accurate
> than the Polymarket book alone?

**Answer: yes, and it trades profitably after fees.** In a walk-forward test over 66 days
(September 21 – November 29, 2026), each week scored only by a model trained on the days
before it, adding Coinbase trades cut log loss by 0.022 against the market's own price
(95% day-bootstrap interval −0.027 to −0.018). One fixed trading rule made +$7,690 on $273,869
traded (+2.8%) after Polymarket's taker fee, with a 95% interval of +$3,539 to +$11,620 and
9 of 10 weeks profitable.

## Result (single split, 30 days)

Data: October 31 – November 29, 2026 (30 days). Train on October 31 – November 22 (the
transformer holds out November 22 for early stopping), test on November 23–29.
Scored at t = 240 s, 60 s before expiry.

| Model | Log loss | Brier | AUC |
|---|---|---|---|
| Market (Up-token midpoint) | 0.2885 | 0.0888 | 0.9501 |
| Logistic: book | 0.2871 | 0.0890 | 0.9497 |
| Logistic: book + Coinbase | **0.2577** | **0.0773** | **0.9599** |
| Transformer: book | 0.2817 | 0.0868 | 0.9524 |
| Transformer: book + Coinbase | 0.2622 | 0.0792 | 0.9598 |

Log-loss gap (negative = first model better), 95% paired-bootstrap interval over the 935 test
contracts:

| Comparison | Gap | 95% interval |
|---|---|---|
| Logistic book + Coinbase vs market | −0.031 | −0.047 to −0.013 |
| Logistic book + Coinbase vs logistic book | −0.029 | −0.045 to −0.012 |
| Transformer book + Coinbase vs market | −0.026 | −0.043 to −0.010 |
| Transformer book + Coinbase vs transformer book | −0.020 | −0.034 to −0.005 |
| Transformer book + Coinbase vs logistic book + Coinbase | +0.004 | −0.007 to +0.015 |

| Finding | Evidence |
|---|---|
| Coinbase trades carry information the Polymarket book has not priced in yet | Both model families beat the market only once Coinbase fields are added; every interval excludes zero |
| The gain is in the current state, not the path | The transformer reads all 48 five-second steps and ties the logistic model that sees only the cutoff second |
| The result held when the data grew from 7 to 30 days | The first 7-day run (264 test contracts) gave −0.049 against the market; see CHANGELOG |

| Scope | Count |
|---|---|
| Contracts with a settled outcome (Gamma and the Chainlink rule agree) | 7,927 |
| Scored: Up book two-sided at t = 240 s (train 2,842, test 935) | 3,777 |

The result covers contracts whose book is still two-sided one minute before expiry.

## Does it make money? (backtest)

Decide at t = 235 s with the logistic book + Coinbase model; fill 5 s later at t = 240 s
against the quotes then standing (buy Up at the ask, or Down at 1 − bid), up to 100 shares or
the size shown, whichever is smaller; hold to expiry. Trade only when expected value per share
beats the taker fee. Fee = shares × 0.05 × p × (1 − p), the rate in each market's own fee
schedule. Test days November 23–29: 1,048 contracts with a two-sided book at t = 235 s.

| Minimum expected edge per share | Trades | Win rate | Avg price | Cost | P&L | Return on cost | P&L 95% interval |
|---|---|---|---|---|---|---|---|
| > fee | 868 | 46.2% | $0.44 | $30,475 | +$1,230 | +4.0% | −$187 to +$2,532 |
| > fee + 2¢ | 553 | 48.1% | $0.45 | $18,531 | +$1,311 | +7.1% | +$67 to +$2,629 |
| > fee + 5¢ | 356 | 47.8% | $0.44 | $11,080 | +$996 | +9.0% | −$32 to +$2,089 |

| Reading | Basis |
|---|---|
| Profitable after the spread and fees in every row | P&L positive at all three thresholds |
| Not conclusive on 7 test days | Two of three intervals include zero; the one that excludes it is the best of three thresholds tried. The walk-forward test below settles it |
| Without the fee every interval excludes zero | Same trades rule, fee set to 0: +$1,617 / +$1,500 / +$1,281 |
| Not shown: queue position, slippage beyond the shown size, impact of our own orders | Fills assume the shown quote is still there 5 s later, up to its displayed size |

Interval: 2,000 bootstrap resamples of the trades.

## Walk-forward test (66 test days)

One rule, fixed before the run: trade when expected value per share beats the fee; decide at
t = 235 s, fill at t = 240 s, up to 100 shares or the size shown; hold to expiry. Data:
August 21 – November 29, 2026 (August 23 – September 8 missing in the source). Train on the
first 14 days, test the next 7, add those 7 to training, repeat. Every test day is scored by
a model that never saw it.

| Measure | Value |
|---|---|
| Test days / trades | 66 / 7,342 |
| P&L after fee | +$7,690 on $273,869 traded (+2.8%) |
| P&L 95% interval (resample whole days) | +$3,539 to +$11,620 |
| t-statistic per trade | 3.58 |
| Profitable weeks | 9 of 10 |
| Log-loss gap vs market, 8,397 scored contracts | −0.022 (95% interval −0.027 to −0.018) |

| Week starting | Training days | Trades | P&L |
|---|---|---|---|
| Sep 21 | 14 | 837 | +$1,000 |
| Sep 28 | 21 | 777 | +$515 |
| Oct 5 | 28 | 785 | +$1,600 |
| Oct 12 | 35 | 688 | +$831 |
| Oct 20 | 42 | 791 | +$441 |
| Oct 27 | 49 | 746 | −$308 |
| Nov 6 | 56 | 806 | +$804 |
| Nov 13 | 63 | 738 | +$1,208 |
| Nov 20 | 70 | 797 | +$890 |
| Nov 27 (3 days) | 77 | 377 | +$708 |

Resampling whole days, not trades, keeps the interval honest when trades on the same day move
together. Fills carry the same assumption as the backtest above. Files:
`results/walkforward_summary.json`, `results/walkforward_weeks.csv`.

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
hf auth login                  # after accepting the dataset's terms on Hugging Face
python -m pipeline.fetch gamma --start 2026-10-30 --end 2026-11-29
python -m pipeline.fetch coinbase --start 2026-10-30 --end 2026-11-29
python -m pipeline.batch --start 2026-10-31 --end 2026-11-29   # one day at a time; ~25 GB disk
python -m pipeline.evaluate --test-days 7
python -m pipeline.transformer --test-days 7
python -m pipeline.backtest --test-days 7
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
| `test_batch_matches_full_run` | Building one day at a time, deleting raw days as it goes, gives the same feature rows as one full run |
| `test_backtest_fee_and_pnl` | Fee formula, size cap and P&L on a hand-checked trade |
| `test_transformer_runs` | Transformer scores the same test contracts as the baselines and writes its manifest |

The synthetic market exists only to test the code; it says nothing about real markets.
