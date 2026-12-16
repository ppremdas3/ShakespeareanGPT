#!/bin/bash
# Run H7.1, then resume teacher synthesis to 2000 rows.
set -uo pipefail
cd "$(dirname "$0")/../../.."
bash experiments/H7-deploy/code/run_h71.sh
.venv/bin/python -u src/data_synth.py --n 2000 --batch-size 8 >> logs/synth.log 2>&1
echo "=== SYNTH DONE"
