#!/bin/bash
# H7: fuse the best adapter, quantise to MLX 4-bit, evaluate both, and benchmark single-stream speed.
# usage: bash experiments/H7-deploy/code/export.sh [ADAPTER_DIR]
set -euo pipefail
cd "$(dirname "$0")/../../.."
PY=.venv/bin/python
BASE=mlx-community/Qwen2.5-1.5B-Instruct-bf16
ADAPTER=${1:-checkpoints/h2_1b_q15_synth/adapters}
F16=fused/shakespeare-chat-1.5b-bf16
Q4=fused/shakespeare-chat-1.5b-4bit
R=experiments/H7-deploy/results
mkdir -p fused "$R" logs

echo "=== fuse"
$PY -m mlx_lm fuse --model $BASE --adapter-path "$ADAPTER" --save-path $F16 > logs/h7_fuse.log 2>&1
echo "=== quantise 4-bit"
rm -rf fused/shakespeare-chat-1.5b-4bit
$PY -m mlx_lm convert --hf-path $F16 --mlx-path $Q4 -q --q-bits 4 --q-group-size 64 > logs/h7_convert.log 2>&1
du -sh $F16 $Q4

for M in $F16 $Q4; do
  N=$(basename $M)
  echo "=== eval $N"
  $PY -u src/generate.py --model $M --out $R/$N.jsonl > logs/h7_$N.gen.log 2>&1
  $PY -u src/score.py $R/$N.jsonl --run-id "h7_$N" --hypothesis H7 --change "deploy: $N (fused H2.1b)" > logs/h7_$N.score.log 2>&1
  cat $R/$N.summary.json
  echo "=== speed $N"
  $PY -m mlx_lm generate --model $M --max-tokens 256 --temp 0.7 \
    --prompt "Tell me about the moon." 2>&1 | grep -E "tokens-per-sec|Peak memory" | tee $R/$N.speed.txt
done
$PY -u src/score_correctness.py $R/$(basename $F16).jsonl $R/$(basename $Q4).jsonl
echo "=== H7 DONE"
