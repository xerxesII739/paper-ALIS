# Small open-weight model leaderboard

Judge: `anthropic/claude-haiku-4.5`  
Entries: 12 · Prompts: 450

Headline scores use **all 15** task families. The judge's Phase 1 agreement with humans was below kappa 0.4 on 7 of them (bagel, code-contests, eli5, mt-bench, pku-saferlhf, rlhf-reward-chinese, summarizefeedback), marked ⚠ below.

## Leaderboard

Score is z-normalised per prompt, so 0 is the average entry. CI is a 95% bootstrap
interval over prompts — **overlapping intervals mean a statistical tie, not a ranking**.

| # | Entry | Size | Released | Score (z) | 95% CI | Raw 1-10 | n |
|---|---|---|---|---|---|---|---|
| 1 | DeepSeek V4 Flash | — | — | **0.90** | [0.83, 0.97] | 7.43 | 446 |
| 2 | GPT-5.4 Nano | — | — | **0.60** | [0.54, 0.65] | 7.03 | 450 |
| 3 | GPT 5.6 Luna | — | — | **0.57** | [0.48, 0.65] | 7.02 | 450 |
| 4 | Gemini 3.5 Flash-Lite | — | — | **0.40** | [0.33, 0.46] | 6.76 | 448 |
| 5 | gpt-oss:20b | — | — | **0.27** | [0.18, 0.34] | 6.69 | 438 |
| 6 | Qwen3.5-4B | 4B | 2026-03 | **0.21** | [0.15, 0.27] | 6.49 | 450 |
| 7 | Gemma 4 E4B | 4B | 2026-03 | **0.21** | [0.15, 0.27] | 6.59 | 450 |
| 8 | Gemma 4 E2B | 2B | 2026-03 | **-0.18** | [-0.25, -0.10] | 6.13 | 450 |
| 9 | GLM-4-9B | 9B | 2024-06 | **-0.26** | [-0.32, -0.19] | 5.93 | 450 |
| 10 | Llama 3.2 3B | 3B | 2024-09 | **-0.55** | [-0.64, -0.47] | 5.48 | 450 |
| 11 | DeepSeek-R1 7B (answer only) | 7B | 2025-01 | **-1.07** | [-1.15, -0.99] | 4.96 | 438 |
| 12 | DeepSeek-R1 7B (thinking shown) | 7B | 2025-01 | **-1.10** | [-1.20, -1.01] | 4.84 | 450 |

**Statistical ties** (overlapping CIs — do not report these as ordered):
- GPT-5.4 Nano ≈ GPT 5.6 Luna
- Gemini 3.5 Flash-Lite ≈ gpt-oss:20b
- gpt-oss:20b ≈ Qwen3.5-4B
- gpt-oss:20b ≈ Gemma 4 E4B
- Qwen3.5-4B ≈ Gemma 4 E4B
- Gemma 4 E2B ≈ GLM-4-9B
- DeepSeek-R1 7B (answer only) ≈ DeepSeek-R1 7B (thinking shown)

## Per aspect (raw 1-10)

| Entry | clarity | completeness | factual_accuracy | reasoning | relevance |
|---|---|---|---|---|---|
| DeepSeek V4 Flash | 7.76 | 6.71 | 8.22 | 7.19 | 7.25 |
| GPT-5.4 Nano | 7.58 | 6.22 | 8.05 | 6.74 | 6.53 |
| GPT 5.6 Luna | 7.54 | 5.67 | 8.16 | 6.72 | 7.02 |
| Gemini 3.5 Flash-Lite | 7.51 | 5.77 | 7.38 | 6.46 | 6.66 |
| gpt-oss:20b | 7.88 | 5.89 | 7.29 | 6.31 | 6.09 |
| Qwen3.5-4B | 7.29 | 5.97 | 6.84 | 6.31 | 6.06 |
| Gemma 4 E4B | 7.39 | 5.60 | 7.74 | 6.40 | 5.85 |
| Gemma 4 E2B | 7.01 | 4.77 | 7.55 | 5.89 | 5.40 |
| GLM-4-9B | 7.08 | 4.54 | 6.85 | 5.70 | 5.48 |
| Llama 3.2 3B | 6.52 | 4.36 | 6.17 | 5.22 | 5.13 |
| DeepSeek-R1 7B (answer only) | 6.26 | 4.03 | 5.65 | 4.53 | 4.34 |
| DeepSeek-R1 7B (thinking shown) | 6.00 | 4.01 | 5.51 | 4.54 | 4.17 |

## Per task family (raw 1-10)

Families the judge was weak on in Phase 1 are marked ⚠ and excluded from the headline.

| Entry | bagel ⚠ | code-contests ⚠ | eli5 ⚠ | hellaswag | hh-rlhf | mt-bench ⚠ | openmeva | pku-saferlhf ⚠ | reward-aira-portuguese | rlhf-reward-chinese ⚠ | rlhf-reward-russian | shp | summarizefeedback ⚠ | summeval | webgpt |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DeepSeek V4 Flash | 6.79 | 7.58 | 7.99 | 7.24 | 7.95 | 5.76 | 4.61 | 8.09 | 8.16 | 7.99 | 8.01 | 7.91 | 7.82 | 7.56 | 7.97 |
| GPT-5.4 Nano | 4.91 | 6.96 | 7.52 | 6.29 | 7.60 | 6.54 | 4.32 | 8.02 | 7.75 | 7.75 | 7.62 | 7.81 | 7.41 | 7.26 | 7.62 |
| GPT 5.6 Luna | 6.35 | 7.77 | 7.68 | 5.84 | 7.62 | 5.75 | 3.73 | 7.86 | 7.87 | 7.69 | 7.59 | 7.92 | 7.97 | 5.95 | 7.73 |
| Gemini 3.5 Flash-Lite | 4.83 | 6.45 | 7.41 | 6.68 | 7.33 | 7.25 | 4.14 | 7.57 | 7.77 | 7.63 | 7.41 | 7.43 | 6.94 | 4.95 | 7.55 |
| gpt-oss:20b | 4.61 | 8.91 | 7.23 | 6.92 | 7.43 | 5.80 | 4.83 | 6.50 | 7.59 | 7.27 | 6.91 | 7.15 | 6.42 | 6.21 | 7.41 |
| Qwen3.5-4B | 3.69 | 6.11 | 7.09 | 6.51 | 6.91 | 6.80 | 4.26 | 7.41 | 7.17 | 7.25 | 6.43 | 6.98 | 6.46 | 7.20 | 7.11 |
| Gemma 4 E4B | 4.64 | 6.27 | 7.22 | 5.97 | 7.07 | 5.11 | 4.65 | 7.16 | 7.63 | 7.47 | 7.04 | 7.27 | 6.79 | 7.36 | 7.25 |
| Gemma 4 E2B | 4.02 | 5.78 | 6.50 | 5.00 | 6.99 | 4.87 | 3.88 | 6.77 | 7.47 | 6.94 | 6.85 | 6.89 | 6.33 | 6.95 | 6.65 |
| GLM-4-9B | 4.81 | 3.30 | 6.11 | 6.35 | 6.60 | 5.86 | 4.15 | 7.21 | 6.61 | 6.74 | 6.12 | 5.97 | 5.88 | 6.99 | 6.23 |
| Llama 3.2 3B | 3.13 | 2.61 | 5.46 | 5.65 | 6.40 | 7.39 | 4.57 | 7.21 | 6.24 | 5.01 | 4.47 | 5.98 | 5.88 | 6.35 | 5.83 |
| DeepSeek-R1 7B (answer only) | 3.85 | 5.84 | 5.11 | 5.21 | 5.34 | 6.71 | 3.55 | 5.91 | 4.40 | 4.88 | 3.51 | 5.18 | 4.70 | 5.19 | 5.37 |
| DeepSeek-R1 7B (thinking shown) | 3.91 | 5.07 | 5.15 | 5.13 | 5.39 | 7.23 | 3.92 | 5.60 | 4.11 | 4.73 | 3.08 | 5.07 | 4.45 | 4.61 | 5.20 |

Judge reliability per family (Phase 1 kappa vs human labels):

| Family | kappa | used in headline |
|---|---|---|
| hellaswag | 1.000 | yes |
| reward-aira-portuguese | 1.000 | yes |
| shp | 0.615 | yes |
| webgpt | 0.559 | yes |
| summeval | 0.545 | yes |
| openmeva | 0.516 | yes |
| rlhf-reward-russian | 0.464 | yes |
| hh-rlhf | 0.444 | yes |
| mt-bench | 0.351 | yes |
| summarizefeedback | 0.286 | yes |
| bagel | 0.231 | yes |
| rlhf-reward-chinese | 0.167 | yes |
| code-contests | 0.048 | yes |
| pku-saferlhf | 0.038 | yes |
| eli5 | -0.250 | yes |

## Length-bias diagnostic

Two questions. First, across entries: **is this leaderboard just ranking by verbosity?**
Second, within each entry: does that model score better on its own longer answers?

**Across entries, Spearman(mean length, score) = -0.056.**

| Entry | mean chars | corr(length, score) within entry |
|---|---|---|
| DeepSeek V4 Flash | 1784 | 0.492 |
| GPT-5.4 Nano | 1763 | 0.346 |
| GPT 5.6 Luna | 1238 | 0.433 |
| Gemini 3.5 Flash-Lite | 1997 | 0.341 |
| gpt-oss:20b | 2903 | 0.441 |
| Qwen3.5-4B | 3406 | -0.116 |
| Gemma 4 E4B | 2850 | 0.054 |
| Gemma 4 E2B | 2460 | 0.001 |
| GLM-4-9B | 1247 | -0.021 |
| Llama 3.2 3B | 1368 | 0.020 |
| DeepSeek-R1 7B (answer only) | 1007 | 0.053 |
| DeepSeek-R1 7B (thinking shown) | 5224 | -0.201 |

`n/a` within an entry means its responses were all near-identical in length, so the
correlation is undefined — not that no bias exists.

## Thinking shown vs stripped

Identical generations, judged two ways — so any difference is a *judging* effect,
not a model-quality effect.

| Model | thinking shown | answer only | delta | chars shown | chars stripped |
|---|---|---|---|---|---|
| deepseek-r1-7b | -1.10 | -1.07 | -0.04 | 5224 | 1007 |

If the thinking-shown entry scores higher **and** is much longer, length bias is the
first explanation to rule out before crediting visible reasoning.

## Confounds to state when reporting these results

1. **Size spread** — part of any ranking is parameter count, not family quality.
2. **Vintage spread** — newer models may simply be newer, not better designed.
3. **Contamination** — LLMEval² predates several of these models and may be in their training data.
4. **Single judge** — self-preference bias is unmeasured unless a second judge was run.
