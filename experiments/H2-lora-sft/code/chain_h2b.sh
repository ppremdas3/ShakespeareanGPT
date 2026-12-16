#!/bin/bash
# Score the locked (overfit) H2.1, then run exploratory corrected-hyperparameter variants H2.1b-H2.3b.
set -euo pipefail
cd "$(dirname "$0")/../../.."
S=experiments/H2-lora-sft/code/run_h2.sh
Q=mlx-community/Qwen2.5-1.5B-Instruct-bf16
FIX="--lr 3e-5 --rank 8 --dropout 0.1"
SKIP_TRAIN=1 bash $S run_002 h2_1_q15_synth $Q 200 "data/sft/synth.jsonl:1.0" \
  "CONFIRMATORY H2.1: LoRA r16 lr1e-4 200it on 511 synth (overfit: val 2.16->3.0)"
bash $S run_005 h2_1b_q15_synth $Q 60 "data/sft/synth.jsonl:1.0" \
  "EXPLORATORY H2.1b: synth, r8 lr3e-5 drop0.1 60it (~1 epoch)" $FIX
bash $S run_006 h2_2b_q15_plays $Q 60 "data/sft/plays.jsonl:0.17" \
  "EXPLORATORY H2.2b: plays-only 510, r8 lr3e-5 60it" $FIX
bash $S run_007 h2_3b_q15_mix $Q 80 "data/sft/synth.jsonl:1.0 data/sft/plays.jsonl:0.05" \
  "EXPLORATORY H2.3b: synth+150 plays, r8 lr3e-5 80it" $FIX
