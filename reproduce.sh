#!/usr/bin/env bash
# Runs the tests and every experiment. The last two commands need the equity download.
set -euo pipefail
cd "$(dirname "$0")"

python -m pytest
python -m exp.exp4
python -m exp.exp5
python -m exp.exp2
python -m exp.exp1 --currencies-only
python -m exp.exp3 --currencies-only
python -m exp.exp1
python -m exp.exp3
