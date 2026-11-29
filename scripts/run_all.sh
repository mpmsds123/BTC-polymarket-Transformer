#!/usr/bin/env bash
# Download -> prepare -> C++ replay -> evaluate, for one date range.
# Usage: scripts/run_all.sh 2026-11-14 2026-11-27 [test_days]
# Needs HF_TOKEN (after accepting the dataset's terms on Hugging Face).
set -euo pipefail
START=${1:?start date YYYY-MM-DD}
END=${2:?end date YYYY-MM-DD}
TEST_DAYS=${3:-4}

df -h . | tail -1
python3 -m pip install -q -r requirements.txt
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release >/dev/null
cmake --build build -j >/dev/null

python3 -m pipeline.fetch polymarket --start "$START" --end "$END"
if ! ls data/raw/hf/data/*/BTC_clob.jsonl.gz >/dev/null 2>&1; then
  echo "No Polymarket files downloaded. Check that HF_TOKEN is set and that the dataset"
  echo "page shows you have access: https://huggingface.co/datasets/polydata5/polymarket-updown-5m-ws"
  exit 1
fi
python3 -m pipeline.fetch gamma
if [ -f data/raw/coinbase_btc_usd.done ]; then
  echo "have data/raw/coinbase_btc_usd.csv (delete it and its .done file to download again)"
else
  python3 -m pipeline.fetch coinbase --start "$START" --end "$END"
fi
mkdir -p results
python3 -m pipeline.prepare
python3 -m pipeline.features
python3 -m pipeline.evaluate --test-days "$TEST_DAYS" | tee results/run.log
