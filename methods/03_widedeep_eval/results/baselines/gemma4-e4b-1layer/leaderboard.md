# Small open-weight model leaderboard

Judge: `gemma4:e4b`  
Entries: 9 · Prompts: 450

Headline scores use **all** task families (no calibration file supplied, or `--all-families` set). Reliability is therefore unverified.

## Leaderboard

Score is z-normalised per prompt, so 0 is the average entry. CI is a 95% bootstrap
interval over prompts — **overlapping intervals mean a statistical tie, not a ranking**.

| # | Entry | Size | Released | Score (z) | 95% CI | Raw 1-10 | n |
|---|---|---|---|---|---|---|---|
| 1 | DeepSeek V4 Flash | — | — | **0.69** | [0.63, 0.75] | 8.94 | 446 |
| 2 | Qwen3.5-4B | 4B | 2026-03 | **0.60** | [0.55, 0.65] | 8.91 | 450 |
| 3 | Gemma 4 E4B | 4B | 2026-03 | **0.56** | [0.50, 0.63] | 8.82 | 450 |
| 4 | Gemma 4 E2B | 2B | 2026-03 | **0.22** | [0.15, 0.30] | 8.41 | 450 |
| 5 | GPT 5.6 Luna | — | — | **0.14** | [0.07, 0.22] | 8.37 | 450 |
| 6 | GLM-4-9B | 9B | 2024-06 | **-0.26** | [-0.33, -0.19] | 7.90 | 450 |
| 7 | Llama 3.2 3B | 3B | 2024-09 | **-0.52** | [-0.61, -0.43] | 7.41 | 450 |
| 8 | DeepSeek-R1 7B (thinking shown) | 7B | 2025-01 | **-0.55** | [-0.64, -0.45] | 7.70 | 450 |
| 9 | DeepSeek-R1 7B (answer only) | 7B | 2025-01 | **-0.91** | [-1.01, -0.81] | 7.32 | 438 |

**Statistical ties** (overlapping CIs — do not report these as ordered):
- DeepSeek V4 Flash ≈ Qwen3.5-4B
- Qwen3.5-4B ≈ Gemma 4 E4B
- Gemma 4 E2B ≈ GPT 5.6 Luna
- Llama 3.2 3B ≈ DeepSeek-R1 7B (thinking shown)

## Per aspect (raw 1-10)

| Entry | clarity | completeness | factual_accuracy | reasoning | relevance |
|---|---|---|---|---|---|
| DeepSeek V4 Flash | 9.59 | 8.49 | 9.54 | 8.28 | 8.79 |
| Qwen3.5-4B | 9.48 | 8.57 | 9.54 | 8.50 | 8.46 |
| Gemma 4 E4B | 9.54 | 8.27 | 9.65 | 8.25 | 8.41 |
| Gemma 4 E2B | 9.34 | 7.68 | 9.44 | 7.80 | 7.80 |
| GPT 5.6 Luna | 9.04 | 7.62 | 9.31 | 7.68 | 8.20 |
| GLM-4-9B | 8.89 | 7.13 | 8.50 | 7.15 | 7.80 |
| Llama 3.2 3B | 8.60 | 6.58 | 7.90 | 6.84 | 7.14 |
| DeepSeek-R1 7B (thinking shown) | 8.36 | 6.98 | 8.07 | 7.53 | 7.55 |
| DeepSeek-R1 7B (answer only) | 8.53 | 6.57 | 7.46 | 6.84 | 7.20 |

## Per task family (raw 1-10)

Families the judge was weak on in Phase 1 are marked ⚠ and excluded from the headline.

| Entry | bagel ⚠ | code-contests ⚠ | eli5 ⚠ | hellaswag | hh-rlhf | mt-bench ⚠ | openmeva ⚠ | pku-saferlhf ⚠ | reward-aira-portuguese | rlhf-reward-chinese | rlhf-reward-russian | shp | summarizefeedback | summeval | webgpt |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DeepSeek V4 Flash | 8.63 | 6.84 | 9.78 | 9.30 | 9.75 | 5.21 | 6.67 | 9.76 | 9.80 | 9.69 | 9.74 | 9.82 | 9.68 | 9.47 | 9.65 |
| Qwen3.5-4B | 8.42 | 8.22 | 9.69 | 9.07 | 9.58 | 6.15 | 6.25 | 9.38 | 9.67 | 9.45 | 9.27 | 9.70 | 9.55 | 9.58 | 9.67 |
| Gemma 4 E4B | 8.81 | 8.29 | 9.73 | 8.71 | 9.31 | 4.71 | 6.65 | 8.90 | 9.73 | 9.64 | 9.45 | 9.69 | 9.43 | 9.61 | 9.70 |
| Gemma 4 E2B | 7.41 | 7.97 | 9.55 | 7.43 | 9.06 | 4.53 | 6.15 | 8.67 | 9.62 | 9.47 | 9.23 | 9.39 | 9.06 | 9.27 | 9.33 |
| GPT 5.6 Luna | 8.33 | 8.67 | 9.34 | 7.16 | 9.21 | 4.72 | 5.18 | 9.37 | 9.53 | 9.39 | 9.20 | 9.48 | 9.31 | 7.32 | 9.32 |
| GLM-4-9B | 8.53 | 3.99 | 8.74 | 8.60 | 8.93 | 4.80 | 5.25 | 8.91 | 8.93 | 8.71 | 8.76 | 8.68 | 8.02 | 8.93 | 8.66 |
| Llama 3.2 3B | 4.27 | 3.21 | 8.65 | 8.55 | 8.84 | 5.20 | 6.65 | 8.91 | 8.38 | 7.42 | 7.35 | 8.63 | 8.32 | 8.21 | 8.59 |
| DeepSeek-R1 7B (thinking shown) | 7.71 | 6.70 | 8.37 | 8.64 | 8.36 | 9.15 | 6.00 | 8.03 | 6.56 | 7.64 | 5.95 | 8.19 | 7.31 | 8.56 | 8.27 |
| DeepSeek-R1 7B (answer only) | 6.01 | 7.49 | 7.91 | 8.33 | 8.25 | 8.95 | 4.90 | 7.71 | 6.81 | 7.48 | 6.17 | 7.68 | 6.45 | 8.06 | 7.72 |

Judge reliability per family (Phase 1 kappa vs human labels):

| Family | kappa | used in headline |
|---|---|---|
| reward-aira-portuguese | 1.000 | yes |
| summeval | 0.848 | yes |
| hellaswag | 0.643 | yes |
| rlhf-reward-chinese | 0.615 | yes |
| summarizefeedback | 0.559 | yes |
| rlhf-reward-russian | 0.545 | yes |
| shp | 0.444 | yes |
| hh-rlhf | 0.423 | yes |
| webgpt | 0.403 | yes |
| bagel | 0.385 | yes |
| eli5 | 0.375 | yes |
| mt-bench | 0.351 | yes |
| openmeva | 0.219 | yes |
| code-contests | 0.107 | yes |
| pku-saferlhf | 0.091 | yes |

## Length-bias diagnostic

Two questions. First, across entries: **is this leaderboard just ranking by verbosity?**
Second, within each entry: does that model score better on its own longer answers?

**Across entries, Spearman(mean length, score) = 0.367.**

| Entry | mean chars | corr(length, score) within entry |
|---|---|---|
| DeepSeek V4 Flash | 1784 | 0.496 |
| Qwen3.5-4B | 3126 | 0.129 |
| Gemma 4 E4B | 2684 | 0.319 |
| Gemma 4 E2B | 2321 | 0.252 |
| GPT 5.6 Luna | 1238 | 0.414 |
| GLM-4-9B | 1247 | 0.192 |
| Llama 3.2 3B | 1368 | 0.352 |
| DeepSeek-R1 7B (thinking shown) | 4890 | -0.205 |
| DeepSeek-R1 7B (answer only) | 1002 | 0.140 |

`n/a` within an entry means its responses were all near-identical in length, so the
correlation is undefined — not that no bias exists.

## Thinking shown vs stripped

Identical generations, judged two ways — so any difference is a *judging* effect,
not a model-quality effect.

| Model | thinking shown | answer only | delta | chars shown | chars stripped |
|---|---|---|---|---|---|
| deepseek-r1-7b | -0.55 | -0.91 | +0.37 | 4890 | 1002 |

If the thinking-shown entry scores higher **and** is much longer, length bias is the
first explanation to rule out before crediting visible reasoning.

## Confounds to state when reporting these results

1. **Size spread** — part of any ranking is parameter count, not family quality.
2. **Vintage spread** — newer models may simply be newer, not better designed.
3. **Contamination** — LLMEval² predates several of these models and may be in their training data.
4. **Single judge** — self-preference bias is unmeasured unless a second judge was run.
