# Changelog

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
