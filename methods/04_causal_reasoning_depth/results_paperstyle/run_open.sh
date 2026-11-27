#!/bin/bash
# Open-weight models on the new paper-style E and H sets (own out-dirs; nothing older is overwritten).
cd "$(dirname "$0")/../dataset_build"
: "${OLLAMA_BASE_URL:?set OLLAMA_BASE_URL to the pod URL, e.g. https://<pod-id>-11434.proxy.runpod.net}"
export OLLAMA_BASE_URL
declare -A SETS=( [E]="../benchmarks/CausalProbe2026-PaperStyle-E2/v3full/E.json|causalprobe2026-ps-e|../results_paperstyle/E"
                  [H2]="../benchmarks/CausalProbe2026-PaperStyle-H2/v2full/H.json|causalprobe2026-ps-h2|../results_paperstyle/H2" )
MODELS=( "llama3.2-3b:ollama:llama3.2:3b" "qwen3.5-4b-nothink:ollama:qwen3.5:4b" "deepseek-r1-7b:ollama:deepseek-r1:7b" "gemma4-e4b:ollama:gemma4:e4b" "glm4-9b:ollama:glm4:9b" )
for S in E H2; do
  IFS='|' read DATA SRC OUT <<< "${SETS[$S]}"
  for M in "${MODELS[@]}"; do
    LABEL="${M%%:*}"
    for MODE in vanilla cot; do
      if [ -f "$OUT/${LABEL}_${MODE}_results.json" ]; then echo "skip $S $LABEL $MODE"; continue; fi
      if [[ "$LABEL" == qwen3.5-4b-nothink ]]; then export OLLAMA_THINK=false; else unset OLLAMA_THINK; fi
      echo "=== $S $LABEL $MODE $(date +%H:%M:%S)"
      python eval_closed_weight.py --model "$M" --mode $MODE --comparison none --max-tokens 4096 --workers 4 --retries 2 \
        --dataset "$DATA" --source-name "$SRC" --out-dir "$OUT" 2>&1 | grep -E "accuracy=|Finished|Error|error" | cut -c1-200
    done
  done
done
echo OPEN_DONE
