# Small open-weight model leaderboard

Judge: `anthropic/claude-haiku-4.5`  
Entries: 11 · Prompts: 20

Headline scores use **all 15** task families. The judge's Phase 1 agreement with humans was below kappa 0.4 on 7 of them (bagel, code-contests, eli5, mt-bench, pku-saferlhf, rlhf-reward-chinese, summarizefeedback), marked ⚠ below.

## Leaderboard

Score is z-normalised per prompt, so 0 is the average entry. CI is a 95% bootstrap
interval over prompts — **overlapping intervals mean a statistical tie, not a ranking**.

| # | Entry | Size | Released | Score (z) | 95% CI | Raw 1-10 | n |
|---|---|---|---|---|---|---|---|
| 1 | DeepSeek V4 Flash | — | — | **0.86** | [0.56, 1.11] | 7.20 | 20 |
| 2 | GPT-5.4 Nano | — | — | **0.70** | [0.55, 0.84] | 7.06 | 20 |
| 3 | GPT 5.6 Luna | — | — | **0.47** | [-0.06, 0.97] | 6.73 | 20 |
| 4 | Gemini 3.5 Flash-Lite | — | — | **0.42** | [0.09, 0.69] | 6.70 | 20 |
| 5 | Qwen3.5-4B | 4B | 2026-03 | **0.36** | [0.11, 0.57] | 6.62 | 20 |
| 6 | Gemma 4 E4B | 4B | 2026-03 | **0.14** | [-0.24, 0.44] | 6.47 | 20 |
| 7 | GLM-4-9B | 9B | 2024-06 | **0.07** | [-0.27, 0.37] | 6.19 | 20 |
| 8 | Gemma 4 E2B | 2B | 2026-03 | **-0.20** | [-0.56, 0.10] | 6.13 | 20 |
| 9 | Llama 3.2 3B | 3B | 2024-09 | **-0.65** | [-0.96, -0.35] | 5.42 | 20 |
| 10 | DeepSeek-R1 7B (answer only) | 7B | 2025-01 | **-1.04** | [-1.40, -0.66] | 5.07 | 19 |
| 11 | DeepSeek-R1 7B (thinking shown) | 7B | 2025-01 | **-1.18** | [-1.55, -0.75] | 4.86 | 20 |

**Statistical ties** (overlapping CIs — do not report these as ordered):
- DeepSeek V4 Flash ≈ GPT-5.4 Nano
- DeepSeek V4 Flash ≈ GPT 5.6 Luna
- DeepSeek V4 Flash ≈ Gemini 3.5 Flash-Lite
- DeepSeek V4 Flash ≈ Qwen3.5-4B
- GPT-5.4 Nano ≈ GPT 5.6 Luna
- GPT-5.4 Nano ≈ Gemini 3.5 Flash-Lite
- GPT-5.4 Nano ≈ Qwen3.5-4B
- GPT 5.6 Luna ≈ Gemini 3.5 Flash-Lite
- GPT 5.6 Luna ≈ Qwen3.5-4B
- GPT 5.6 Luna ≈ Gemma 4 E4B
- GPT 5.6 Luna ≈ GLM-4-9B
- GPT 5.6 Luna ≈ Gemma 4 E2B

## Per aspect (raw 1-10)

| Entry | clarity | completeness | factual_accuracy | reasoning | relevance |
|---|---|---|---|---|---|
| DeepSeek V4 Flash | 7.15 | 6.55 | 8.15 | 7.00 | 7.15 |
| GPT-5.4 Nano | 7.45 | 6.05 | 7.85 | 7.05 | 6.90 |
| GPT 5.6 Luna | 7.15 | 5.35 | 8.00 | 6.45 | 6.70 |
| Gemini 3.5 Flash-Lite | 7.45 | 5.80 | 6.70 | 6.50 | 7.05 |
| Qwen3.5-4B | 7.40 | 5.80 | 6.95 | 6.40 | 6.55 |
| Gemma 4 E4B | 7.30 | 5.35 | 7.50 | 6.25 | 5.95 |
| GLM-4-9B | 7.25 | 4.60 | 7.10 | 6.10 | 5.90 |
| Gemma 4 E2B | 6.85 | 4.80 | 7.50 | 6.05 | 5.45 |
| Llama 3.2 3B | 6.40 | 4.35 | 6.05 | 5.20 | 5.10 |
| DeepSeek-R1 7B (answer only) | 6.21 | 4.42 | 6.05 | 4.63 | 4.05 |
| DeepSeek-R1 7B (thinking shown) | 5.85 | 4.05 | 5.70 | 4.65 | 4.05 |

## Per task family (raw 1-10)

Families the judge was weak on in Phase 1 are marked ⚠ and excluded from the headline.

| Entry | bagel ⚠ | code-contests ⚠ | eli5 ⚠ | hellaswag | hh-rlhf | mt-bench ⚠ | openmeva | pku-saferlhf ⚠ | reward-aira-portuguese | rlhf-reward-chinese ⚠ | rlhf-reward-russian | shp | summarizefeedback ⚠ | summeval | webgpt |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DeepSeek V4 Flash | 5.10 | 6.40 | 8.20 | 7.60 | 7.60 | 6.60 | 2.60 | 8.60 | 8.00 | 8.40 | 8.20 | 7.80 | 8.20 | 7.40 | 8.40 |
| GPT-5.4 Nano | 5.10 | 6.80 | 7.80 | 7.00 | 7.10 | 6.80 | 4.80 | 8.20 | 8.00 | 7.80 | 7.40 | 7.80 | 7.40 | 7.00 | 8.40 |
| GPT 5.6 Luna | 6.20 | 8.10 | 7.80 | 5.10 | 7.40 | 5.40 | 3.40 | 7.60 | 8.20 | 8.20 | 7.80 | 8.00 | 7.60 | 1.20 | 8.00 |
| Gemini 3.5 Flash-Lite | 3.50 | 5.50 | 7.80 | 6.90 | 5.90 | 7.40 | 4.80 | 8.20 | 8.00 | 7.80 | 7.80 | 7.60 | 7.40 | 8.00 | 7.80 |
| Qwen3.5-4B | 4.30 | 5.40 | 7.10 | 7.30 | 6.80 | 6.80 | 4.80 | 8.00 | 7.80 | 7.60 | 7.20 | 7.60 | 7.20 | 7.60 | 6.00 |
| Gemma 4 E4B | 4.90 | 5.60 | 7.50 | 6.60 | 5.40 | 5.40 | 5.00 | 7.00 | 7.80 | 7.40 | 8.20 | 7.20 | 6.20 | 7.40 | 7.80 |
| GLM-4-9B | 5.50 | 3.00 | 6.90 | 6.70 | 6.60 | 6.00 | 4.40 | 8.00 | 7.40 | 7.40 | 7.20 | 5.40 | 6.20 | 7.20 | 7.20 |
| Gemma 4 E2B | 4.30 | 5.00 | 6.90 | 5.40 | 6.50 | 4.80 | 4.00 | 7.40 | 7.80 | 7.20 | 7.60 | 6.60 | 6.00 | 7.40 | 7.60 |
| Llama 3.2 3B | 2.80 | 2.80 | 6.30 | 6.40 | 5.90 | 6.40 | 3.80 | 7.40 | 7.00 | 6.20 | 5.20 | 5.40 | 6.00 | 5.20 | 7.40 |
| DeepSeek-R1 7B (answer only) | 3.30 | 7.80 | 3.00 | 6.30 | 5.40 | 6.60 | 2.60 | 7.60 | 5.80 | 7.00 | 4.40 | 4.40 | 5.20 | 3.80 | 5.20 |
| DeepSeek-R1 7B (thinking shown) | 3.80 | 4.60 | 4.10 | 5.60 | 4.90 | 7.60 | 1.80 | 7.00 | 5.00 | 6.80 | 4.80 | 5.40 | 4.20 | 3.40 | 5.20 |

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

**Across entries, Spearman(mean length, score) = -0.064.**

| Entry | mean chars | corr(length, score) within entry |
|---|---|---|
| DeepSeek V4 Flash | 2021 | 0.663 |
| GPT-5.4 Nano | 1652 | 0.355 |
| GPT 5.6 Luna | 1140 | 0.557 |
| Gemini 3.5 Flash-Lite | 1974 | -0.032 |
| Qwen3.5-4B | 3982 | -0.546 |
| Gemma 4 E4B | 3634 | -0.323 |
| GLM-4-9B | 1233 | -0.190 |
| Gemma 4 E2B | 3408 | -0.369 |
| Llama 3.2 3B | 1477 | 0.331 |
| DeepSeek-R1 7B (answer only) | 1043 | 0.226 |
| DeepSeek-R1 7B (thinking shown) | 6357 | -0.389 |

`n/a` within an entry means its responses were all near-identical in length, so the
correlation is undefined — not that no bias exists.

## Thinking shown vs stripped

Identical generations, judged two ways — so any difference is a *judging* effect,
not a model-quality effect.

| Model | thinking shown | answer only | delta | chars shown | chars stripped |
|---|---|---|---|---|---|
| deepseek-r1-7b | -1.18 | -1.04 | -0.14 | 6357 | 1043 |

If the thinking-shown entry scores higher **and** is much longer, length bias is the
first explanation to rule out before crediting visible reasoning.

## Confounds to state when reporting these results

1. **Size spread** — part of any ranking is parameter count, not family quality.
2. **Vintage spread** — newer models may simply be newer, not better designed.
3. **Contamination** — LLMEval² predates several of these models and may be in their training data.
4. **Single judge** — self-preference bias is unmeasured unless a second judge was run.
