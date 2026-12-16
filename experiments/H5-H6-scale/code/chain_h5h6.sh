#!/bin/bash
# H5 (1.5B, 1537 rows), H6a (0.5B), H6b (3B): train + eval sequentially, then correctness.
set -euo pipefail
cd "$(dirname "$0")/../../.."
S=experiments/H2-lora-sft/code/run_h2.sh
FIX="--lr 3e-5 --rank 8 --dropout 0.1"
R2=experiments/H2-lora-sft/results
R=experiments/H5-H6-scale/results
run() {  # run_id name model change
  bash $S "$1" "$2" "$3" 180 "data/sft/synth.jsonl:1.0" "$4" $FIX
  for ext in jsonl scores.jsonl summary.json meta.json config.yaml trainlog.txt; do mv "$R2/$2.$ext" "$R/" 2>/dev/null || true; done
}
run run_008 h5_q15_synth1537 mlx-community/Qwen2.5-1.5B-Instruct-bf16 "H5: 1.5B, 1537 synth, r8 lr3e-5 180it"
run run_009 h6a_q05_synth1537 mlx-community/Qwen2.5-0.5B-Instruct-bf16 "H6a: 0.5B, 1537 synth, r8 lr3e-5 180it"
run run_010 h6b_q3_synth1537 mlx-community/Qwen2.5-3B-Instruct-bf16 "H6b: 3B, 1537 synth, r8 lr3e-5 180it"
.venv/bin/python -u src/score_correctness.py $R/h5_q15_synth1537.jsonl $R/h6a_q05_synth1537.jsonl $R/h6b_q3_synth1537.jsonl
echo "=== H5H6 DONE"
