# Changelog

## 2026-12-03 — walk-forward, 66 test days
- Data extended to August 21 – November 29, 2026. Expanding-window walk-forward: train on
  the first 14 days, test 7, repeat; 66 test days.
- One pre-set rule (edge > fee): +$7,690 on $273,869 (+2.8%), day-bootstrap 95% interval
  +$3,539 to +$11,620, t = 3.58, 9 of 10 weeks profitable.
- Coinbase vs market log-loss gap: −0.022 (95% interval −0.027 to −0.018) on 8,397 contracts.
- Feature table stacked and read in chunks so the run fits a 2 GB server.

## 2026-12-01 — 30 days
- Data extended from 7 days (Nov 21–27) to 30 days (Oct 31 – Nov 29); test set is the last
  7 days, 935 scored contracts (was 264).
- Coinbase vs market log-loss gap: −0.031 (95% interval −0.047 to −0.013); 7-day run: −0.049.
- Backtest after fee: +$1,230 on $30,475 (+4.0%), 95% interval −$187 to +$2,532; 7-day run:
  +$617 on $8,630 (+7.1%).
- Added `pipeline.batch` (one day at a time on a small disk), market lookup by date, and
  multiple Coinbase files.

## 2026-11-30 — first results
- 7 days (Nov 21–27), test Nov 26–27: logistic and transformer models, backtest with
  Polymarket's taker fee.
