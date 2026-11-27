#!/bin/bash
# Open-weight models on the 8 remaining sets. Skips any run whose result file already exists.
cd "$(dirname "$0")/../dataset_build"
: "${OLLAMA_BASE_URL:?set OLLAMA_BASE_URL to the pod URL, e.g. https://<pod-id>-11434.proxy.runpod.net}"
export OLLAMA_BASE_URL
B=../benchmarks; R=../results_paperstyle
MODELS=( "llama3.2-3b:ollama:llama3.2:3b" "qwen3.5-4b-nothink:ollama:qwen3.5:4b" "deepseek-r1-7b:ollama:deepseek-r1:7b" "gemma4-e4b:ollama:gemma4:e4b" "glm4-9b:ollama:glm4:9b" )
# kind | dataset | source name | out dir
SETS=(
 "5|$B/CausalProbe2024_sample_NEI/CausalProbe2024-E.sample88.nei.json|paper2024-e-nei|$R/nei/paper_E"
 "5|$B/CausalProbe2024_sample_NEI/CausalProbe2024-H.sample88.nei.json|paper2024-h-nei|$R/nei/paper_H"
 "5|$B/CausalProbe2026-PaperStyle-NEI/E.nei.json|ours-e-nei|$R/nei/ours_E"
 "5|$B/CausalProbe2026-PaperStyle-NEI/H.nei.json|ours-h-nei|$R/nei/ours_H"
 "5|$B/CausalProbe2026-PaperStyle-RestoredAll/E.nei.json|restoredall-e-nei|$R/restoredall/E_5choice"
 "5|$B/CausalProbe2026-PaperStyle-RestoredAll/H.nei.json|restoredall-h-nei|$R/restoredall/H_5choice"
 "4|$B/CausalProbe2026-PaperStyle-RestoredAll/E.json|restoredall-e|$R/restoredall/E_4choice"
 "4|$B/CausalProbe2026-PaperStyle-RestoredAll/H.json|restoredall-h|$R/restoredall/H_4choice"
)
for SET in "${SETS[@]}"; do
  IFS='|' read KIND DATA SRC OUT <<< "$SET"
  for M in "${MODELS[@]}"; do
    LABEL="${M%%:*}"
    for MODE in vanilla cot; do
      if [ -f "$OUT/${LABEL}_${MODE}_results.json" ]; then echo "skip $SRC $LABEL $MODE"; continue; fi
      if [[ "$LABEL" == qwen3.5-4b-nothink ]]; then export OLLAMA_THINK=false; else unset OLLAMA_THINK; fi
      echo "=== $SRC $LABEL $MODE $(date +%H:%M:%S)"
      if [ "$KIND" = "5" ]; then
        python eval_nei.py --dataset "$DATA" --source-name "$SRC" --mode $MODE --model "$M" --max-tokens 4096 --workers 4 --retries 2 --out-dir "$OUT" 2>&1 | grep -E "accuracy=|rror"
      else
        python eval_closed_weight.py --dataset "$DATA" --source-name "$SRC" --mode $MODE --model "$M" --comparison none --max-tokens 4096 --workers 4 --retries 2 --out-dir "$OUT" 2>&1 | grep -E "accuracy=|rror"
      fi
    done
  done
done
echo OPEN_NEI_DONE
