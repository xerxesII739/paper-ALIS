#!/bin/bash
cd "$(dirname "$0")/../../../dataset_build"
D=../benchmarks/CausalProbe2026-PaperStyle-H2/v2full
python generate_paperstyle_h.py --in data/raw_articles/paperstyle_H_pool.jsonl --out $D/H.raw.json --per-topic-target 20 --seed 42 --context-instruction 2 > $D/generate.log 2>&1
python verify_paperstyle.py --in $D/H.raw.json --out $D/H.verified.json > $D/verify.log 2>&1
echo PIPE_DONE >> $D/verify.log
