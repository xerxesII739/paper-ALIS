# CausalProbe 2024 (the paper's data) versus our 2026 datasets: all 7 models

**What was run.** 88-item samples of the paper's original CausalProbe-H and CausalProbe-E (from `Haoang97/CausalProbe-2024`), run with the same prompts, settings and scorer as our own sets. Each sample is balanced to 11 items per topic, like ours. The paper's items have no topic field, so the topic labels were assigned by a classifier (gpt-4.1-mini) from the context and question: this is our addition, and the samples are therefore NOT random samples of the paper's own topic mix (Science and Technology are rare in the paper). Answer positions were re-balanced by the same rebalance step. Sample files: `benchmarks/CausalProbe2024_sample/`.

## Accuracy (%, rescored, 88 items per set)

| Model | Mode | Paper H 2024 sample | Paper E 2024 sample | Our E 2026 | Our H 2026 (before rewrite) | Our H 2026 rewritten | unanswered on paper H / E |
|---|---|---|---|---|---|---|---|
| Gemini 3.5 Flash-Lite | Vanilla | 71.6 | 76.1 | 100.0 | 100.0 | 100.0 | 2 / 4 |
| Gemini 3.5 Flash-Lite | CoT | 75.0 | 79.5 | 100.0 | 100.0 | 98.9 | 1 / 3 |
| GPT-5.4 Nano | Vanilla | 79.5 | 81.8 | 98.9 | 96.6 | 88.6 | 0 / 0 |
| GPT-5.4 Nano | CoT | 76.1 | 75.0 | 97.7 | 96.6 | 90.9 | 1 / 2 |
| Llama 3.2 3B | Vanilla | 71.6 | 76.1 | 97.7 | - | 92.0 | 0 / 0 |
| Llama 3.2 3B | CoT | 67.0 | 68.2 | 94.3 | - | 86.4 | 8 / 10 |
| Qwen3.5 4B* | Vanilla | 73.9 | 80.7 | 92.0 | - | 68.2 | 0 / 0 |
| Qwen3.5 4B* | CoT | 78.4 | 81.8 | 100.0 | - | 90.9 | 0 / 0 |
| DeepSeek-R1 7B | Vanilla | 68.2 | 70.5 | 97.7 | - | 83.0 | 0 / 2 |
| DeepSeek-R1 7B | CoT | 63.6 | 69.3 | 96.6 | - | 87.5 | 8 / 7 |
| Gemma 4 E4B | Vanilla | 75.0 | 79.5 | 100.0 | - | 97.7 | 0 / 1 |
| Gemma 4 E4B | CoT | 51.1 | 59.1 | 73.9 | - | 70.5 | 28 / 24 |
| GLM-4 9B | Vanilla | 70.5 | 77.3 | 98.9 | - | 95.5 | 0 / 0 |
| GLM-4 9B | CoT | 56.8 | 68.2 | 93.2 | - | 86.4 | 10 / 10 |

Average over the 7 models and 2 modes (14 runs): paper H sample 69.9, paper E sample 74.5, our E 95.8, our H rewritten 88.3.

\* Qwen3.5 4B on the 2024 samples was run with thinking OFF (its thinking run was too slow and was stopped). The "our" columns for Qwen use the main run (thinking ON; Vanilla has many empty answers, see `results_h_rewritten/comparison_E_H_Hrewritten.md` for the thinking-off Vanilla numbers). "Our H 2026 (before rewrite)" exists only for GPT-5.4 Nano and Gemini.

## What it shows

- Every model scores clearly LOWER on the paper's 2024 questions than on our 2026 sets. This is the opposite of what memorisation (old data seen in training) would predict.
- The most likely reason is the design difference, not the date: the paper's items often need background knowledge or inference because the answer is not stated in the paragraph, while our items state the answer in the paragraph (and, before the rewrite, the wrong choices were far from its wording). See the shortcut comparison in `results_h_rewritten/comparison_E_H_Hrewritten.md`.
- So the old-versus-fresh gap here is confounded by how the datasets are built. A fair test of RQ4 needs a fresh set built in the paper's style (answer not required to be in the paragraph).
- One item is worth 1.1 points on 88 items, so differences of 1 to 2 points are noise; the samples are small.

## Cost and setup notes

- Open-weight models: one pod (secure RTX 4090, $0.89/h) for about 3.7 hours, about $3.3. The two API models cost about $0.14.
- The first plan ran Qwen with thinking ON on the H sample; it was stopped after 43 minutes because it was far too slow on these inference-heavy items.
- Raw results: `results_paper2024/H/` and `results_paper2024/E/` (each with `summary_rescored.json` and an unanswered report).
