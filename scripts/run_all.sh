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
python3 -m pipeline.fetch gamma
python3 -m pipeline.fetch coinbase --start "$START" --end "$END"
python3 -m pipeline.prepare
python3 -m pipeline.features
python3 -m pipeline.evaluate --test-days "$TEST_DAYS" | tee results/run.log
