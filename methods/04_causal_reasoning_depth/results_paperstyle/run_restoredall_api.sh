#!/bin/bash
cd "$(dirname "$0")/../dataset_build"
R=../benchmarks/CausalProbe2026-PaperStyle-RestoredAll
M1=gpt-5.4-nano:openai:gpt-5.4-nano
M2=gemini-3.5-flash-lite:google:gemini-3.5-flash-lite
for S in E H; do
  for MODE in vanilla cot; do
    echo "== 4-choice $S $MODE"
    python eval_closed_weight.py --model $M1 --model $M2 --mode $MODE --comparison none --workers 4 --max-tokens 2048 \
      --dataset $R/$S.json --source-name restoredall-${S,,} --out-dir ../results_paperstyle/restoredall/${S}_4choice 2>&1 | grep -E "accuracy="
    echo "== 5-choice $S $MODE"
    python eval_nei.py --dataset $R/$S.nei.json --source-name restoredall-${S,,}-nei --mode $MODE --model $M1 --model $M2 --workers 4 \
      --out-dir ../results_paperstyle/restoredall/${S}_5choice 2>&1 | grep -E "accuracy="
  done
done
echo RESTOREDALL_DONE
