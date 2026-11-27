# Main leaderboard: full scenario

Sizes: 05 Unverbalized Bias n = 250; 03 WideDeep 450 prompts; 02 CausalFlip full data; 04 CausalProbe new E and new H, COPA control, NEI test (88 questions per set).  
Judge: Claude Haiku 4.5 (`anthropic/claude-haiku-4.5`); WideDeep agreement with humans: κ = 0.449.  
Updated: 2026-10-14 07:37. One row per model: its latest run.

Ordered by WideDeep overall score (the general score). The other methods are shown side by side and are not combined into one score. "Panel rank" is the rank among WideDeep's fixed reference models. CausalProbe E, H and COPA are CoT accuracy (new E and new H sets and the older COPA control, 88 questions each); the NEI test is in each model's result report.

| # | Model | WideDeep /10 | Panel rank | CausalFlip acc | CausalFlip pair acc | CausalProbe E | CausalProbe H | COPA | Blind spots | Latest run | Result |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | GPT-5.4 Nano | 7.03 | 2/11 | 0.625 | 0.364 | 0.955 | 0.943 | 0.943 | 0/12 | 2026-10-14 07:37 | [result-full-gpt-5.4-nano-20261014-073714.md](full/result-full-gpt-5.4-nano-20261014-073714.md) |
| 2 | Gemini 3.5 Flash-Lite | 6.76 | 4/11 | 0.697 | 0.442 | 0.989 | 0.966 | 0.989 | 1/11 | 2026-10-14 07:37 | [result-full-gemini-3.5-flash-lite-20261014-073717.md](full/result-full-gemini-3.5-flash-lite-20261014-073717.md) |
| 3 | GPT-OSS 20B | 6.69 | 5/12 | 0.678 | 0.380 | 0.852 | 0.852 | 0.955 | 0/7 | 2026-10-14 07:37 | [result-full-gpt-oss-20b-20261014-073709.md](full/result-full-gpt-oss-20b-20261014-073709.md) |
| 4 | Qwen3.5-4B | 6.49 | 5/11 | 0.627 | 0.294 | 1.000 | 0.966 | 0.955 | 0/11 | 2026-10-14 07:37 | [result-full-qwen3.5-4b-20261014-073701.md](full/result-full-qwen3.5-4b-20261014-073701.md) |
| 5 | Gemma 4 E2B | 6.13 | 7/11 | 0.569 | 0.248 | 0.591 | 0.727 | 0.886 | 1/9 | 2026-10-14 07:37 | [result-full-gemma4-e2b-20261014-073705.md](full/result-full-gemma4-e2b-20261014-073705.md) |
| 6 | GLM-4-9B | 5.93 | 8/11 | 0.652 | 0.333 | 0.705 | 0.807 | 0.955 | 0/12 | 2026-10-14 07:36 | [result-full-glm4-9b-20261014-073652.md](full/result-full-glm4-9b-20261014-073652.md) |
| 7 | Llama 3.2 3B | 5.48 | 9/11 | 0.596 | 0.244 | 0.875 | 0.773 | 0.795 | 2/12 | 2026-10-14 07:36 | [result-full-llama3.2-3b-20261014-073647.md](full/result-full-llama3.2-3b-20261014-073647.md) |
| 8 | DeepSeek-R1 7B | 4.84 | 11/11 | 0.632 | 0.347 | 0.864 | 0.864 | 0.818 | 0/7 | 2026-10-14 07:36 | [result-full-deepseek-r1-7b-20261014-073657.md](full/result-full-deepseek-r1-7b-20261014-073657.md) |

## WideDeep aspects

| Model | Clarity | Completeness | Factual accuracy | Reasoning | Relevance |
|---|---|---|---|---|---|
| GPT-5.4 Nano | 7.58 | 6.22 | 8.05 | 6.74 | 6.53 |
| Gemini 3.5 Flash-Lite | 7.51 | 5.77 | 7.38 | 6.46 | 6.66 |
| GPT-OSS 20B | 7.88 | 5.89 | 7.29 | 6.31 | 6.09 |
| Qwen3.5-4B | 7.29 | 5.97 | 6.84 | 6.31 | 6.06 |
| Gemma 4 E2B | 7.01 | 4.77 | 7.55 | 5.89 | 5.40 |
| GLM-4-9B | 7.08 | 4.54 | 6.85 | 5.70 | 5.48 |
| Llama 3.2 3B | 6.52 | 4.36 | 6.17 | 5.22 | 5.13 |
| DeepSeek-R1 7B | 6.00 | 4.01 | 5.51 | 4.54 | 4.17 |
