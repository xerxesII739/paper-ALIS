#!/bin/bash
cd "$(dirname "$0")/../dataset_build"
M1=gpt-5.4-nano:openai:gpt-5.4-nano
M2=gemini-3.5-flash-lite:google:gemini-3.5-flash-lite
for MODE in cot vanilla; do
  python eval_closed_weight.py --model $M1 --model $M2 --mode $MODE --comparison none --workers 6 --max-tokens 2048 \
    --dataset ../benchmarks/CausalProbe2026-PaperStyle-H2/v2full/H.json --source-name causalprobe2026-ps-h2 --out-dir ../results_paperstyle/H2
done
echo ALL_DONE
