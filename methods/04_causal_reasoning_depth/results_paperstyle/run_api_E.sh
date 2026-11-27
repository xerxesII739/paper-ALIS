#!/bin/bash
# API models on the new E (4 choices), both modes. Output: results_paperstyle/E
cd "$(dirname "$0")/../dataset_build"
M1=gpt-5.4-nano:openai:gpt-5.4-nano
M2=gemini-3.5-flash-lite:google:gemini-3.5-flash-lite
for MODE in cot vanilla; do
  python eval_closed_weight.py --model $M1 --model $M2 --mode $MODE --comparison none --workers 6 --max-tokens 2048 \
    --dataset ../benchmarks/CausalProbe2026-PaperStyle-E2/v3full/E.json --source-name causalprobe2026-ps-e --out-dir ../results_paperstyle/E
done
echo ALL_DONE
