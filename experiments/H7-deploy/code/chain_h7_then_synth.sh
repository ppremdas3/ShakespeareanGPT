#!/bin/bash
# Run H7 export/eval, then resume teacher synthesis to 2000 rows.
set -uo pipefail
cd "$(dirname "$0")/../../.."
bash experiments/H7-deploy/code/export.sh
.venv/bin/python -u src/data_synth.py --n 2000 --batch-size 8 >> logs/synth.log 2>&1
echo "=== SYNTH DONE"
