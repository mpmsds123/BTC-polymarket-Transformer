# Does Coinbase order flow beat Polymarket's own odds?

Polymarket lists a new "Bitcoin Up or Down" contract every 5 minutes. It pays $1 if BTC
ends the window at or above where it started. With **60 seconds left**, the Up token's
order book already states a probability. This project asks one question:

> Do Coinbase BTC-USD trades, seen up to that moment, make the probability more accurate
> than the Polymarket book alone?

**Status:** pipeline built and tested on a synthetic market; first real result table pending
the data download. No result on real data is claimed yet.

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

Scores: log loss and Brier (lower is better), AUC. The improvement over the market and over
the book-only model is reported with a 95% paired-bootstrap interval over test contracts.
A sequence model over the per-second rows (t = 1 … 240) comes next.

## Run

```bash
pip install -r requirements.txt
export HF_TOKEN=...            # after accepting the dataset's terms on Hugging Face
scripts/run_all.sh 2026-11-14 2026-11-27 4    # start, end, number of test days
```

Results land in `results/results.csv`, `results/summary.json` and `results/run.log`.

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

The synthetic market exists only to test the code; it says nothing about real markets.
