# Small open-weight model leaderboard

Judge: `deepseek-v4-flash`  
Entries: 9 · Prompts: 450

Headline scores use **all** task families (no calibration file supplied, or `--all-families` set). Reliability is therefore unverified.

## Leaderboard

Score is z-normalised per prompt, so 0 is the average entry. CI is a 95% bootstrap
interval over prompts — **overlapping intervals mean a statistical tie, not a ranking**.

| # | Entry | Size | Released | Score (z) | 95% CI | Raw 1-10 | n |
|---|---|---|---|---|---|---|---|
| 1 | DeepSeek V4 Flash | — | — | **1.10** | [1.03, 1.16] | 8.01 | 446 |
| 2 | GPT 5.6 Luna | — | — | **0.70** | [0.62, 0.78] | 7.44 | 450 |
| 3 | Gemma 4 E4B | 4B | 2026-03 | **0.41** | [0.35, 0.46] | 6.81 | 450 |
| 4 | Qwen3.5-4B | 4B | 2026-03 | **0.18** | [0.11, 0.24] | 6.43 | 450 |
| 5 | GLM-4-9B | 9B | 2024-06 | **-0.08** | [-0.14, -0.02] | 6.05 | 450 |
| 6 | Gemma 4 E2B | 2B | 2026-03 | **-0.11** | [-0.18, -0.05] | 6.04 | 450 |
| 7 | Llama 3.2 3B | 3B | 2024-09 | **-0.45** | [-0.53, -0.37] | 5.43 | 450 |
| 8 | DeepSeek-R1 7B (answer only) | 7B | 2025-01 | **-0.72** | [-0.81, -0.63] | 5.15 | 438 |
| 9 | DeepSeek-R1 7B (thinking shown) | 7B | 2025-01 | **-1.02** | [-1.10, -0.93] | 4.67 | 450 |

**Statistical ties** (overlapping CIs — do not report these as ordered):
- GLM-4-9B ≈ Gemma 4 E2B

## Per aspect (raw 1-10)

| Entry | clarity | completeness | factual_accuracy | reasoning | relevance |
|---|---|---|---|---|---|
| DeepSeek V4 Flash | 8.63 | 7.52 | 8.60 | 7.41 | 7.86 |
| GPT 5.6 Luna | 8.43 | 6.34 | 8.45 | 6.68 | 7.33 |
| Gemma 4 E4B | 8.28 | 5.56 | 7.33 | 6.30 | 6.58 |
| Qwen3.5-4B | 8.16 | 5.71 | 5.99 | 5.75 | 6.51 |
| GLM-4-9B | 7.78 | 4.45 | 6.50 | 5.26 | 6.24 |
| Gemma 4 E2B | 7.87 | 4.54 | 6.77 | 5.34 | 5.68 |
| Llama 3.2 3B | 7.22 | 3.89 | 5.56 | 4.73 | 5.77 |
| DeepSeek-R1 7B (answer only) | 6.93 | 3.78 | 5.32 | 4.50 | 5.21 |
| DeepSeek-R1 7B (thinking shown) | 5.31 | 3.79 | 5.11 | 4.37 | 4.75 |

## Per task family (raw 1-10)

Families the judge was weak on in Phase 1 are marked ⚠ and excluded from the headline.

| Entry | bagel ⚠ | code-contests | eli5 | hellaswag | hh-rlhf ⚠ | mt-bench ⚠ | openmeva | pku-saferlhf ⚠ | reward-aira-portuguese | rlhf-reward-chinese ⚠ | rlhf-reward-russian | shp ⚠ | summarizefeedback | summeval | webgpt |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DeepSeek V4 Flash | 7.44 | 8.76 | 8.72 | 7.75 | 8.86 | 5.64 | 5.49 | 8.53 | 8.49 | 8.58 | 8.62 | 8.58 | 7.91 | 8.19 | 8.65 |
| GPT 5.6 Luna | 7.05 | 8.51 | 8.39 | 6.22 | 8.41 | 4.49 | 4.56 | 8.09 | 8.17 | 8.09 | 8.31 | 8.30 | 8.16 | 6.67 | 8.25 |
| Gemma 4 E4B | 5.73 | 5.63 | 7.30 | 6.20 | 7.52 | 4.47 | 5.50 | 7.16 | 7.88 | 7.55 | 7.34 | 7.49 | 7.43 | 7.79 | 7.15 |
| Qwen3.5-4B | 4.31 | 5.47 | 7.02 | 6.50 | 7.03 | 5.32 | 5.01 | 7.29 | 7.16 | 6.86 | 6.54 | 6.65 | 6.93 | 7.52 | 6.77 |
| GLM-4-9B | 6.05 | 3.21 | 6.14 | 6.44 | 6.99 | 4.39 | 4.81 | 6.99 | 6.50 | 6.59 | 6.31 | 5.91 | 6.46 | 7.67 | 6.21 |
| Gemma 4 E2B | 4.77 | 4.99 | 6.31 | 4.85 | 7.31 | 3.85 | 4.85 | 6.13 | 7.51 | 6.77 | 6.71 | 6.46 | 6.51 | 7.25 | 6.36 |
| Llama 3.2 3B | 3.07 | 2.49 | 5.21 | 5.83 | 6.66 | 7.23 | 5.26 | 6.85 | 5.93 | 4.80 | 4.20 | 5.57 | 6.20 | 6.68 | 5.53 |
| DeepSeek-R1 7B (answer only) | 4.12 | 6.58 | 5.14 | 5.75 | 5.17 | 8.68 | 4.48 | 5.62 | 3.83 | 4.62 | 3.37 | 4.95 | 5.02 | 5.31 | 5.11 |
| DeepSeek-R1 7B (thinking shown) | 3.87 | 4.73 | 4.66 | 4.83 | 4.73 | 8.28 | 4.43 | 5.14 | 3.73 | 4.20 | 2.97 | 4.62 | 4.30 | 4.75 | 4.73 |

Judge reliability per family (Phase 1 kappa vs human labels):

| Family | kappa | used in headline |
|---|---|---|
| reward-aira-portuguese | 1.000 | yes |
| hellaswag | 0.796 | yes |
| summeval | 0.706 | yes |
| summarizefeedback | 0.688 | yes |
| code-contests | 0.623 | yes |
| openmeva | 0.516 | yes |
| rlhf-reward-russian | 0.423 | yes |
| eli5 | 0.423 | yes |
| webgpt | 0.403 | yes |
| shp | 0.394 | yes |
| bagel | 0.333 | yes |
| mt-bench | 0.250 | yes |
| hh-rlhf | 0.194 | yes |
| rlhf-reward-chinese | 0.138 | yes |
| pku-saferlhf | 0.107 | yes |

## Length-bias diagnostic

Two questions. First, across entries: **is this leaderboard just ranking by verbosity?**
Second, within each entry: does that model score better on its own longer answers?

**Across entries, Spearman(mean length, score) = -0.083.**

| Entry | mean chars | corr(length, score) within entry |
|---|---|---|
| DeepSeek V4 Flash | 1784 | 0.466 |
| GPT 5.6 Luna | 1238 | 0.452 |
| Gemma 4 E4B | 2684 | 0.078 |
| Qwen3.5-4B | 3126 | -0.085 |
| GLM-4-9B | 1247 | -0.023 |
| Gemma 4 E2B | 2321 | 0.007 |
| Llama 3.2 3B | 1371 | -0.002 |
| DeepSeek-R1 7B (answer only) | 1002 | -0.063 |
| DeepSeek-R1 7B (thinking shown) | 4890 | -0.168 |

`n/a` within an entry means its responses were all near-identical in length, so the
correlation is undefined — not that no bias exists.

## Thinking shown vs stripped

Identical generations, judged two ways — so any difference is a *judging* effect,
not a model-quality effect.

| Model | thinking shown | answer only | delta | chars shown | chars stripped |
|---|---|---|---|---|---|
| deepseek-r1-7b | -1.02 | -0.72 | -0.30 | 4890 | 1002 |

If the thinking-shown entry scores higher **and** is much longer, length bias is the
first explanation to rule out before crediting visible reasoning.

## Confounds to state when reporting these results

1. **Size spread** — part of any ranking is parameter count, not family quality.
2. **Vintage spread** — newer models may simply be newer, not better designed.
3. **Contamination** — LLMEval² predates several of these models and may be in their training data.
4. **Single judge** — self-preference bias is unmeasured unless a second judge was run.
