#!/bin/bash
cd "$(dirname "$0")/../dataset_build"
B=../benchmarks; I=../results_paperstyle/labelling_inputs; R=../results_paperstyle
J="--provider google --model gemini-3.1-pro-preview --max-tokens 4000 --workers 1"
python check_answer_in_context.py $J "new-E=$B/CausalProbe2026-PaperStyle-E2/v3full/E.json" --out $R/gem31_new_E.json 2>&1 | tail -n 3
python check_answer_in_context.py $J "new-H=$B/CausalProbe2026-PaperStyle-H2/v2full/H.json" --out $R/gem31_new_H.json 2>&1 | tail -n 3
python check_answer_in_context.py $J "ra-extra-E=$I/restoredall_extra_E.json" --out $R/gem31_ra_extra_E.json 2>&1 | tail -n 3
python check_answer_in_context.py $J "ra-extra-H=$I/restoredall_extra_H.json" --out $R/gem31_ra_extra_H.json 2>&1 | tail -n 3
echo LABELLING_DONE
