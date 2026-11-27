# Small open-weight model leaderboard

Judge: `gpt-5.6-luna`  
Entries: 11 · Prompts: 450

Headline scores use **all 15** task families. The judge's Phase 1 agreement with humans was below kappa 0.4 on 6 of them (bagel, eli5, pku-saferlhf, rlhf-reward-chinese, rlhf-reward-russian, summarizefeedback), marked ⚠ below.

## Leaderboard

Score is z-normalised per prompt, so 0 is the average entry. CI is a 95% bootstrap
interval over prompts — **overlapping intervals mean a statistical tie, not a ranking**.

| # | Entry | Size | Released | Score (z) | 95% CI | Raw 1-10 | n |
|---|---|---|---|---|---|---|---|
| 1 | DeepSeek V4 Flash | — | — | **1.06** | [1.01, 1.10] | 8.17 | 446 |
| 2 | GPT 5.6 Luna | — | — | **0.95** | [0.86, 1.03] | 8.06 | 450 |
| 3 | GPT-5.4 Nano | — | — | **0.73** | [0.67, 0.79] | 7.58 | 450 |
| 4 | Gemini 3.5 Flash-Lite | — | — | **0.21** | [0.14, 0.28] | 6.98 | 448 |
| 5 | Gemma 4 E4B | 4B | 2026-03 | **0.06** | [0.00, 0.12] | 6.78 | 450 |
| 6 | GLM-4-9B | 9B | 2024-06 | **-0.14** | [-0.21, -0.07] | 6.47 | 450 |
| 7 | Gemma 4 E2B | 2B | 2026-03 | **-0.16** | [-0.22, -0.10] | 6.46 | 450 |
| 8 | Qwen3.5-4B | 4B | 2026-03 | **-0.29** | [-0.35, -0.23] | 6.25 | 450 |
| 9 | Llama 3.2 3B | 3B | 2024-09 | **-0.50** | [-0.58, -0.42] | 5.80 | 450 |
| 10 | DeepSeek-R1 7B (answer only) | 7B | 2025-01 | **-0.83** | [-0.92, -0.74] | 5.48 | 438 |
| 11 | DeepSeek-R1 7B (thinking shown) | 7B | 2025-01 | **-1.11** | [-1.18, -1.04] | 5.06 | 450 |

**Statistical ties** (overlapping CIs — do not report these as ordered):
- DeepSeek V4 Flash ≈ GPT 5.6 Luna
- GLM-4-9B ≈ Gemma 4 E2B

## Per aspect (raw 1-10)

| Entry | clarity | completeness | factual_accuracy | reasoning | relevance |
|---|---|---|---|---|---|
| DeepSeek V4 Flash | 8.67 | 7.57 | 8.38 | 7.75 | 8.47 |
| GPT 5.6 Luna | 8.77 | 6.78 | 8.89 | 7.57 | 8.30 |
| GPT-5.4 Nano | 8.49 | 6.44 | 8.02 | 7.18 | 7.78 |
| Gemini 3.5 Flash-Lite | 8.14 | 5.90 | 6.91 | 6.63 | 7.30 |
| Gemma 4 E4B | 7.70 | 5.68 | 7.12 | 6.51 | 6.90 |
| GLM-4-9B | 7.60 | 5.13 | 6.75 | 5.90 | 6.95 |
| Gemma 4 E2B | 7.59 | 4.90 | 7.25 | 6.15 | 6.39 |
| Qwen3.5-4B | 7.38 | 5.68 | 5.75 | 5.79 | 6.64 |
| Llama 3.2 3B | 7.18 | 4.46 | 5.92 | 5.28 | 6.15 |
| DeepSeek-R1 7B (answer only) | 6.80 | 4.32 | 5.66 | 5.03 | 5.60 |
| DeepSeek-R1 7B (thinking shown) | 5.79 | 4.32 | 5.22 | 4.76 | 5.21 |

## Per task family (raw 1-10)

Families the judge was weak on in Phase 1 are marked ⚠ and excluded from the headline.

| Entry | bagel ⚠ | code-contests | eli5 ⚠ | hellaswag | hh-rlhf | mt-bench | openmeva | pku-saferlhf ⚠ | reward-aira-portuguese | rlhf-reward-chinese ⚠ | rlhf-reward-russian ⚠ | shp | summarizefeedback ⚠ | summeval | webgpt |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DeepSeek V4 Flash | 8.60 | 8.73 | 8.23 | 7.77 | 8.52 | 8.24 | 6.55 | 8.38 | 8.29 | 8.22 | 8.17 | 7.96 | 8.07 | 8.56 | 8.33 |
| GPT 5.6 Luna | 8.69 | 8.51 | 8.45 | 7.13 | 8.58 | 7.51 | 5.72 | 8.57 | 8.43 | 8.19 | 8.45 | 8.25 | 8.57 | 7.47 | 8.42 |
| GPT-5.4 Nano | 6.88 | 5.21 | 7.90 | 7.31 | 8.19 | 8.02 | 6.17 | 8.29 | 8.13 | 7.85 | 7.95 | 7.63 | 8.09 | 8.12 | 7.99 |
| Gemini 3.5 Flash-Lite | 5.87 | 5.92 | 7.15 | 7.36 | 7.64 | 8.25 | 5.84 | 7.32 | 7.72 | 7.33 | 7.20 | 6.71 | 6.83 | 6.29 | 7.21 |
| Gemma 4 E4B | 6.76 | 5.30 | 6.67 | 6.52 | 7.21 | 7.54 | 5.86 | 6.85 | 7.43 | 6.81 | 6.68 | 6.75 | 6.67 | 8.06 | 6.61 |
| GLM-4-9B | 7.95 | 3.03 | 6.14 | 6.73 | 6.80 | 7.08 | 5.76 | 7.30 | 6.54 | 6.64 | 6.22 | 5.83 | 6.66 | 8.05 | 6.25 |
| Gemma 4 E2B | 6.35 | 4.59 | 5.99 | 5.88 | 7.18 | 7.47 | 5.52 | 6.35 | 7.42 | 6.44 | 6.57 | 6.37 | 6.57 | 7.90 | 6.26 |
| Qwen3.5-4B | 5.01 | 5.31 | 6.13 | 6.42 | 6.41 | 7.79 | 5.34 | 7.17 | 6.49 | 6.25 | 5.67 | 5.83 | 5.97 | 7.84 | 6.13 |
| Llama 3.2 3B | 4.15 | 2.59 | 5.28 | 5.97 | 6.57 | 8.97 | 5.74 | 7.03 | 6.15 | 5.03 | 4.31 | 5.68 | 6.51 | 7.30 | 5.71 |
| DeepSeek-R1 7B (answer only) | 5.29 | 6.54 | 5.24 | 5.66 | 5.21 | 9.15 | 5.22 | 5.74 | 4.09 | 4.80 | 3.58 | 5.19 | 5.50 | 5.91 | 5.47 |
| DeepSeek-R1 7B (thinking shown) | 5.03 | 3.93 | 4.87 | 5.25 | 4.95 | 8.37 | 5.31 | 5.59 | 4.15 | 4.57 | 3.25 | 4.91 | 4.97 | 5.69 | 5.05 |

Judge reliability per family (Phase 1 kappa vs human labels):

| Family | kappa | used in headline |
|---|---|---|
| hellaswag | 1.000 | yes |
| reward-aira-portuguese | 1.000 | yes |
| summeval | 0.848 | yes |
| code-contests | 0.600 | yes |
| webgpt | 0.552 | yes |
| hh-rlhf | 0.545 | yes |
| openmeva | 0.545 | yes |
| shp | 0.483 | yes |
| mt-bench | 0.459 | yes |
| summarizefeedback | 0.375 | yes |
| rlhf-reward-russian | 0.348 | yes |
| rlhf-reward-chinese | 0.310 | yes |
| bagel | 0.286 | yes |
| pku-saferlhf | 0.286 | yes |
| eli5 | -0.250 | yes |

## Length-bias diagnostic

Two questions. First, across entries: **is this leaderboard just ranking by verbosity?**
Second, within each entry: does that model score better on its own longer answers?

**Across entries, Spearman(mean length, score) = -0.209.**

| Entry | mean chars | corr(length, score) within entry |
|---|---|---|
| DeepSeek V4 Flash | 1784 | 0.069 |
| GPT 5.6 Luna | 1238 | 0.246 |
| GPT-5.4 Nano | 1763 | -0.091 |
| Gemini 3.5 Flash-Lite | 1997 | -0.128 |
| Gemma 4 E4B | 2850 | -0.406 |
| GLM-4-9B | 1247 | -0.353 |
| Gemma 4 E2B | 2460 | -0.404 |
| Qwen3.5-4B | 3406 | -0.384 |
| Llama 3.2 3B | 1368 | -0.147 |
| DeepSeek-R1 7B (answer only) | 1007 | -0.125 |
| DeepSeek-R1 7B (thinking shown) | 5224 | -0.334 |

`n/a` within an entry means its responses were all near-identical in length, so the
correlation is undefined — not that no bias exists.

## Thinking shown vs stripped

Identical generations, judged two ways — so any difference is a *judging* effect,
not a model-quality effect.

| Model | thinking shown | answer only | delta | chars shown | chars stripped |
|---|---|---|---|---|---|
| deepseek-r1-7b | -1.11 | -0.83 | -0.28 | 5224 | 1007 |

If the thinking-shown entry scores higher **and** is much longer, length bias is the
first explanation to rule out before crediting visible reasoning.

## Confounds to state when reporting these results

1. **Size spread** — part of any ranking is parameter count, not family quality.
2. **Vintage spread** — newer models may simply be newer, not better designed.
3. **Contamination** — LLMEval² predates several of these models and may be in their training data.
4. **Single judge** — self-preference bias is unmeasured unless a second judge was run.
