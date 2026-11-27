# CausalProbe2026-H rewritten: results summary (all 7 models)

New dataset: `benchmarks/CausalProbe2026/CausalProbe2026-H.rewritten.json` (88 items, 11 per topic). The old `CausalProbe2026-H.json` is unchanged.
Only the three wrong choices of each item were rewritten (86 items; #18 and #41 kept their original wrong choices). Context, question and correct answer are identical to H. All 88 items pass GPT-4.1 verification.

## Accuracy (rescored, 88 items per set)

| Model | Mode | E | H | H rewritten | change E -> H rewritten (points) | unanswered on H rewritten |
|---|---|---|---|---|---|---|
| Gemini 3.5 Flash-Lite | Vanilla | 100.0% | 100.0% | 100.0% | +0.0 | 0 |
| Gemini 3.5 Flash-Lite | CoT | 100.0% | 100.0% | 98.9% | -1.1 | 0 |
| GPT-5.4 Nano | Vanilla | 98.9% | 96.6% | 88.6% | -10.2 | 0 |
| GPT-5.4 Nano | CoT | 97.7% | 96.6% | 90.9% | -6.8 | 0 |
| Llama 3.2 3B | Vanilla | 97.7% | not run | 92.0% | -5.7 | 1 |
| Llama 3.2 3B | CoT | 94.3% | not run | 86.4% | -8.0 | 2 |
| Qwen3.5 4B | Vanilla | 92.0% | not run | 68.2% | -23.9 | 28 |
| Qwen3.5 4B | CoT | 100.0% | not run | 90.9% | -9.1 | 8 |
| DeepSeek-R1 7B | Vanilla | 97.7% | not run | 83.0% | -14.8 | 4 |
| DeepSeek-R1 7B | CoT | 96.6% | not run | 87.5% | -9.1 | 2 |
| Gemma 4 E4B | Vanilla | 100.0% | not run | 97.7% | -2.3 | 0 |
| Gemma 4 E4B | CoT | 73.9% | not run | 70.5% | -3.4 | 25 |
| GLM-4 9B | Vanilla | 98.9% | not run | 95.5% | -3.4 | 1 |
| GLM-4 9B | CoT | 93.2% | not run | 86.4% | -6.8 | 5 |

"H" was only run for GPT-5.4 Nano and Gemini (before the rewrite); the five open-weight models were run on E and on H rewritten.

## Shortcut check (random guessing = 25% for the two shortcut rows)

```
                                                             E               H     H-rewritten

items                                                       88              88              88

correct is the LONGEST choice                              69%             45%             14%

correct has the HIGHEST paragraph overlap                  67%             66%             30%

correct answer's words found in paragraph                  67%             76%             76%

wrong choices' words found in paragraph                    39%             37%             70%

overlap gap (correct - wrong)                            +0.28           +0.38           +0.05



(random guessing = 25% for the two shortcut rows)
```

## Notes

- One item is worth 1.1 points on 88 items, so differences of 1 to 2 points are noise.
- Gemini and Gemma (Vanilla) stay at the ceiling; GPT-5.4 Nano, Llama, GLM-4 and DeepSeek-R1 drop 3 to 15 points; the largest drops are the weaker or reasoning models.
- Qwen3.5 4B Vanilla (-23.9 points) is mostly an artifact: with thinking on, 28 of 88 answers came back empty (the token budget was used up while thinking, and 8 requests timed out). On E the same model was fixed by turning thinking off; that was not repeated here, so Qwen's Vanilla number is not a clean measure.
- Gemma CoT has 25 unanswered items (it often does not state a final choice), the same format problem as on E.
- The rewrite is an edit after the paper's four-step H method and must be listed as a deviation in the report. It leaves a small reverse length bias (correct choice is the longest in 14% of items).
- Raw results: `results_h_rewritten/*_results.json`; rescored: `results_h_rewritten/summary_rescored.json`; unanswered items: `results_h_rewritten/unanswered_report.md` and `unanswered_cases.csv`.
- Cost of this evaluation: pod about 1.2 hours at $0.89/h (about $1.1) plus about $0.07 for the two API models.

## Supplementary runs (Qwen and Gemma fixes, rewritten H)

Same idea as on E: the main table keeps the original prompt for every model; these rows show the two models once their format problem is removed. They are saved under their own labels (`qwen3.5-4b-nothink`, `gemma4-e4b-forced`) in this folder.

| Model | Run | E | H rewritten | change (points) | unanswered on H rewritten |
|---|---|---|---|---|---|
| Qwen3.5 4B | Vanilla, thinking ON (main run) | 92.0% | 68.2% | -23.9 | 28 |
| Qwen3.5 4B | Vanilla, thinking OFF (supplementary) | 100.0% | 96.6% | -3.4 | 0 |
| Gemma 4 E4B | CoT, standard prompt (main run) | 73.9% | 70.5% | -3.4 | 25 |
| Gemma 4 E4B | CoT, forced 'Final answer: N' (supplementary) | 100.0% | 97.7% | -2.3 | 0 |

- With the format problem removed, Qwen (Vanilla) and Gemma (CoT) both fall only 2 to 3 points from E to the rewritten H. Their large drops in the main table were mostly empty answers (Qwen thinking used the token budget) and missing final answers (Gemma), not harder reasoning.
- So the models that really drop on the rewritten H are GPT-5.4 Nano, DeepSeek-R1 7B, Llama 3.2 3B and GLM-4 9B; Gemini 3.5 Flash-Lite, Gemma and Qwen (thinking off) stay near the ceiling.
- Supplementary pod: about 16 minutes at $0.89/h (about $0.25).
