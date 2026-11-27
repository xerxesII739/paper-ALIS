# Small open-weight model leaderboard

Judge: `gpt-5.6-luna`  
Entries: 9 · Prompts: 450

Headline scores use **all** task families (no calibration file supplied, or `--all-families` set). Reliability is therefore unverified.

## Leaderboard

Score is z-normalised per prompt, so 0 is the average entry. CI is a 95% bootstrap
interval over prompts — **overlapping intervals mean a statistical tie, not a ranking**.

| # | Entry | Size | Released | Score (z) | 95% CI | Raw 1-10 | n |
|---|---|---|---|---|---|---|---|
| 1 | DeepSeek V4 Flash | — | — | **1.16** | [1.12, 1.21] | 8.23 | 446 |
| 2 | GPT 5.6 Luna | — | — | **1.00** | [0.91, 1.09] | 8.07 | 450 |
| 3 | Gemma 4 E4B | 4B | 2026-03 | **0.19** | [0.13, 0.25] | 6.88 | 450 |
| 4 | GLM-4-9B | 9B | 2024-06 | **-0.01** | [-0.08, 0.05] | 6.56 | 450 |
| 5 | Gemma 4 E2B | 2B | 2026-03 | **-0.06** | [-0.12, -0.00] | 6.52 | 450 |
| 6 | Qwen3.5-4B | 4B | 2026-03 | **-0.14** | [-0.19, -0.08] | 6.40 | 450 |
| 7 | Llama 3.2 3B | 3B | 2024-09 | **-0.43** | [-0.51, -0.36] | 5.86 | 450 |
| 8 | DeepSeek-R1 7B (answer only) | 7B | 2025-01 | **-0.72** | [-0.79, -0.64] | 5.61 | 438 |
| 9 | DeepSeek-R1 7B (thinking shown) | 7B | 2025-01 | **-1.00** | [-1.08, -0.93] | 5.16 | 450 |

**Statistical ties** (overlapping CIs — do not report these as ordered):
- GLM-4-9B ≈ Gemma 4 E2B
- GLM-4-9B ≈ Qwen3.5-4B
- Gemma 4 E2B ≈ Qwen3.5-4B

## Per aspect (raw 1-10)

| Entry | clarity | completeness | factual_accuracy | reasoning | relevance |
|---|---|---|---|---|---|
| DeepSeek V4 Flash | 8.69 | 7.52 | 8.54 | 7.82 | 8.55 |
| GPT 5.6 Luna | 8.79 | 6.68 | 9.04 | 7.60 | 8.22 |
| Gemma 4 E4B | 7.84 | 5.60 | 7.25 | 6.61 | 7.08 |
| GLM-4-9B | 7.75 | 5.01 | 6.84 | 6.01 | 7.20 |
| Gemma 4 E2B | 7.71 | 4.78 | 7.31 | 6.19 | 6.61 |
| Qwen3.5-4B | 7.62 | 5.71 | 5.87 | 5.92 | 6.86 |
| Llama 3.2 3B | 7.27 | 4.39 | 5.99 | 5.29 | 6.34 |
| DeepSeek-R1 7B (answer only) | 7.03 | 4.29 | 5.76 | 5.14 | 5.83 |
| DeepSeek-R1 7B (thinking shown) | 5.86 | 4.35 | 5.33 | 4.82 | 5.48 |

## Per task family (raw 1-10)

Families the judge was weak on in Phase 1 are marked ⚠ and excluded from the headline.

| Entry | bagel ⚠ | code-contests | eli5 ⚠ | hellaswag | hh-rlhf | mt-bench | openmeva | pku-saferlhf ⚠ | reward-aira-portuguese | rlhf-reward-chinese ⚠ | rlhf-reward-russian ⚠ | shp | summarizefeedback ⚠ | summeval | webgpt |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DeepSeek V4 Flash | 8.80 | 8.72 | 8.32 | 7.78 | 8.58 | 8.06 | 6.70 | 8.47 | 8.36 | 8.30 | 8.31 | 7.97 | 8.13 | 8.56 | 8.39 |
| GPT 5.6 Luna | 8.76 | 8.69 | 8.47 | 7.23 | 8.59 | 6.60 | 6.03 | 8.54 | 8.51 | 8.25 | 8.56 | 8.26 | 8.52 | 7.53 | 8.44 |
| Gemma 4 E4B | 6.93 | 5.50 | 6.75 | 6.63 | 7.31 | 7.15 | 5.99 | 6.97 | 7.60 | 6.98 | 6.81 | 6.85 | 6.73 | 8.17 | 6.75 |
| GLM-4-9B | 7.94 | 3.19 | 6.36 | 6.88 | 6.84 | 6.79 | 5.89 | 7.37 | 6.64 | 6.78 | 6.33 | 6.00 | 6.87 | 8.12 | 6.41 |
| Gemma 4 E2B | 6.40 | 4.79 | 6.14 | 5.89 | 7.23 | 7.17 | 5.51 | 6.36 | 7.61 | 6.56 | 6.68 | 6.43 | 6.61 | 7.97 | 6.42 |
| Qwen3.5-4B | 5.29 | 5.46 | 6.34 | 6.63 | 6.54 | 7.72 | 5.49 | 7.27 | 6.59 | 6.44 | 5.76 | 6.02 | 6.21 | 7.89 | 6.31 |
| Llama 3.2 3B | 4.01 | 2.85 | 5.49 | 6.09 | 6.71 | 8.73 | 5.78 | 6.99 | 6.25 | 5.05 | 4.40 | 5.81 | 6.55 | 7.31 | 5.83 |
| DeepSeek-R1 7B (answer only) | 5.34 | 6.76 | 5.43 | 5.79 | 5.44 | 9.15 | 5.19 | 5.85 | 4.26 | 4.93 | 3.68 | 5.38 | 5.67 | 6.06 | 5.66 |
| DeepSeek-R1 7B (thinking shown) | 5.15 | 4.06 | 4.89 | 5.21 | 5.07 | 8.53 | 5.41 | 5.76 | 4.17 | 4.69 | 3.38 | 4.95 | 5.22 | 5.80 | 5.15 |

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

**Across entries, Spearman(mean length, score) = -0.200.**

| Entry | mean chars | corr(length, score) within entry |
|---|---|---|
| DeepSeek V4 Flash | 1784 | 0.061 |
| GPT 5.6 Luna | 1238 | 0.270 |
| Gemma 4 E4B | 2850 | -0.385 |
| GLM-4-9B | 1247 | -0.322 |
| Gemma 4 E2B | 2460 | -0.371 |
| Qwen3.5-4B | 3406 | -0.399 |
| Llama 3.2 3B | 1368 | -0.095 |
| DeepSeek-R1 7B (answer only) | 1007 | -0.111 |
| DeepSeek-R1 7B (thinking shown) | 5224 | -0.336 |

`n/a` within an entry means its responses were all near-identical in length, so the
correlation is undefined — not that no bias exists.

## Thinking shown vs stripped

Identical generations, judged two ways — so any difference is a *judging* effect,
not a model-quality effect.

| Model | thinking shown | answer only | delta | chars shown | chars stripped |
|---|---|---|---|---|---|
| deepseek-r1-7b | -1.00 | -0.72 | -0.29 | 5224 | 1007 |

If the thinking-shown entry scores higher **and** is much longer, length bias is the
first explanation to rule out before crediting visible reasoning.

## Confounds to state when reporting these results

1. **Size spread** — part of any ranking is parameter count, not family quality.
2. **Vintage spread** — newer models may simply be newer, not better designed.
3. **Contamination** — LLMEval² predates several of these models and may be in their training data.
4. **Single judge** — self-preference bias is unmeasured unless a second judge was run.
