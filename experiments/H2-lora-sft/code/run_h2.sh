#!/bin/bash
# Sequentially train + evaluate H2 runs (GPU jobs must not overlap on 16GB).
# usage: bash experiments/H2-lora-sft/code/run_h2.sh RUN_ID NAME MODEL ITERS "MIX..." "CHANGE SUMMARY"
set -euo pipefail
cd "$(dirname "$0")/../../.."
PY=.venv/bin/python
RUN_ID=$1; NAME=$2; MODEL=$3; ITERS=$4; MIX=$5; CHANGE=$6; shift 6; EXTRA="$*"  # extra train_lora.py args
R=experiments/H2-lora-sft/results
mkdir -p "$R" logs
echo "=== $RUN_ID $NAME: train"
if [ -f "checkpoints/$NAME/adapters/adapters.safetensors" ] && [ -n "${SKIP_TRAIN:-}" ]; then echo "skip train"; else
$PY -u src/train_lora.py --name "$NAME" --model "$MODEL" --iters "$ITERS" --mix $MIX $EXTRA > "logs/$NAME.train.log" 2>&1
fi
echo "=== $RUN_ID $NAME: generate"
$PY -u src/generate.py --model "$MODEL" --adapter "checkpoints/$NAME/adapters" --out "$R/$NAME.jsonl" > "logs/$NAME.gen.log" 2>&1
echo "=== $RUN_ID $NAME: score"
$PY -u src/score.py "$R/$NAME.jsonl" --run-id "$RUN_ID" --hypothesis H2 --change "$CHANGE" > "logs/$NAME.score.log" 2>&1
cat "$R/$NAME.summary.json"
cp "checkpoints/$NAME/config.yaml" "$R/$NAME.config.yaml"
sed 's/\x1b\[[0-9;]*m//g' "logs/$NAME.train.log" | grep -E "^ +[0-9]+ " > "$R/$NAME.trainlog.txt" || true
echo "=== $RUN_ID DONE"
