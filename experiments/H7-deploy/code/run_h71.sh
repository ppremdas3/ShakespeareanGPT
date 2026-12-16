#!/bin/bash
# H7.1: 8-bit fused, 4-bit base + bf16-trained adapter, QLoRA on 4-bit base. Sequential GPU use.
set -euo pipefail
cd "$(dirname "$0")/../../.."
PY=.venv/bin/python
R=experiments/H7-deploy/results
Q4BASE=mlx-community/Qwen2.5-1.5B-Instruct-4bit
ev() {  # name model [adapter]
  local N=$1 M=$2 A=${3:-}
  echo "=== eval $N"
  $PY -u src/generate.py --model $M ${A:+--adapter $A} --out $R/$N.jsonl > logs/h71_$N.gen.log 2>&1
  $PY -u src/score.py $R/$N.jsonl --run-id "h71_$N" --hypothesis H7.1 --change "deploy variant: $N" > logs/h71_$N.score.log 2>&1
  cat $R/$N.summary.json
  echo "=== speed $N"
  $PY -m mlx_lm generate --model $M ${A:+--adapter-path $A} --max-tokens 256 --temp 0.7 \
    --prompt "Tell me about the moon." 2>&1 | grep -E "tokens-per-sec|Peak memory" | tee $R/$N.speed.txt
}
echo "=== H7.1a convert 8-bit"
rm -rf fused/shakespeare-chat-1.5b-8bit
$PY -m mlx_lm convert --hf-path fused/shakespeare-chat-1.5b-bf16 --mlx-path fused/shakespeare-chat-1.5b-8bit -q --q-bits 8 --q-group-size 64 > logs/h71_convert8.log 2>&1
du -sh fused/shakespeare-chat-1.5b-8bit
ev h71a_fused_8bit fused/shakespeare-chat-1.5b-8bit
ev h71b_q4base_bf16adapter $Q4BASE checkpoints/h2_1b_q15_synth/adapters
echo "=== H7.1c QLoRA train"
$PY -u src/train_lora.py --name h71c_qlora_q4 --model $Q4BASE --iters 60 --mix data/sft/synth.jsonl:1.0 \
  --lr 3e-5 --rank 8 --dropout 0.1 > logs/h71c_qlora_q4.train.log 2>&1
ev h71c_qlora_q4 $Q4BASE checkpoints/h71c_qlora_q4/adapters
$PY -u src/score_correctness.py $R/h71a_fused_8bit.jsonl $R/h71b_q4base_bf16adapter.jsonl $R/h71c_qlora_q4.jsonl
echo "=== H7.1 DONE"
