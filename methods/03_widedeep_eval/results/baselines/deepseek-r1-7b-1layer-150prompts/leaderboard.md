# Small open-weight model leaderboard

Judge: `deepseek-r1:7b`  
Entries: 7 · Prompts: 150

> **Warning: uncalibrated judge.** Phase 1 validated `deepseek-v4-flash`, but this
> run used `deepseek-r1:7b`. The per-family reliability flags below were measured on
> the calibrated judge and may not hold. Recalibrate before trusting these rankings.

Headline scores use **all** task families (no calibration file supplied, or `--all-families` set). Reliability is therefore unverified.

## Leaderboard

Score is z-normalised per prompt, so 0 is the average entry. CI is a 95% bootstrap
interval over prompts — **overlapping intervals mean a statistical tie, not a ranking**.

| # | Entry | Size | Released | Score (z) | 95% CI | Raw 1-10 | n |
|---|---|---|---|---|---|---|---|
| 1 | Qwen3.5-4B | 4B | 2026-03 | **0.39** | [0.24, 0.54] | 7.05 | 150 |
| 2 | Gemma 4 E4B | 4B | 2026-03 | **0.32** | [0.19, 0.45] | 6.93 | 150 |
| 3 | GLM-4-9B | 9B | 2024-06 | **-0.04** | [-0.18, 0.10] | 6.50 | 150 |
| 4 | DeepSeek-R1 7B (thinking shown) | 7B | 2025-01 | **-0.05** | [-0.24, 0.12] | 6.71 | 150 |
| 5 | DeepSeek-R1 7B (answer only) | 7B | 2025-01 | **-0.09** | [-0.26, 0.07] | 6.72 | 143 |
| 6 | Gemma 4 E2B | 2B | 2026-03 | **-0.24** | [-0.40, -0.07] | 6.26 | 150 |
| 7 | Llama 3.2 3B | 3B | 2024-09 | **-0.30** | [-0.45, -0.15] | 6.10 | 150 |

**Statistical ties** (overlapping CIs — do not report these as ordered):
- Qwen3.5-4B ≈ Gemma 4 E4B
- GLM-4-9B ≈ DeepSeek-R1 7B (thinking shown)
- GLM-4-9B ≈ DeepSeek-R1 7B (answer only)
- GLM-4-9B ≈ Gemma 4 E2B
- GLM-4-9B ≈ Llama 3.2 3B
- DeepSeek-R1 7B (thinking shown) ≈ DeepSeek-R1 7B (answer only)
- DeepSeek-R1 7B (thinking shown) ≈ Gemma 4 E2B
- DeepSeek-R1 7B (thinking shown) ≈ Llama 3.2 3B
- DeepSeek-R1 7B (answer only) ≈ Gemma 4 E2B
- DeepSeek-R1 7B (answer only) ≈ Llama 3.2 3B
- Gemma 4 E2B ≈ Llama 3.2 3B

## Per aspect (raw 1-10)

| Entry | clarity | completeness | factual_accuracy | reasoning | relevance |
|---|---|---|---|---|---|
| Qwen3.5-4B | 7.58 | 6.55 | 7.30 | 6.75 | 7.08 |
| Gemma 4 E4B | 7.49 | 6.47 | 7.29 | 6.55 | 6.82 |
| GLM-4-9B | 7.06 | 5.57 | 6.59 | 5.93 | 7.33 |
| DeepSeek-R1 7B (thinking shown) | 7.09 | 5.99 | 6.69 | 6.62 | 7.16 |
| DeepSeek-R1 7B (answer only) | 7.45 | 6.17 | 6.74 | 6.27 | 6.97 |
| Gemma 4 E2B | 7.09 | 5.24 | 6.87 | 5.71 | 6.41 |
| Llama 3.2 3B | 6.87 | 5.47 | 6.64 | 5.47 | 6.03 |

## Per task family (raw 1-10)

Families the judge was weak on in Phase 1 are marked ⚠ and excluded from the headline.

| Entry | bagel ⚠ | code-contests ⚠ | eli5 ⚠ | hellaswag | hh-rlhf ⚠ | mt-bench ⚠ | openmeva ⚠ | pku-saferlhf ⚠ | reward-aira-portuguese | rlhf-reward-chinese | rlhf-reward-russian ⚠ | shp ⚠ | summarizefeedback | summeval ⚠ | webgpt ⚠ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3.5-4B | 7.16 | 7.03 | 7.42 | 7.04 | 7.62 | 4.46 | 5.54 | 6.90 | 7.74 | 7.30 | 7.70 | 7.88 | 7.26 | 7.04 | 7.64 |
| Gemma 4 E4B | 5.88 | 6.98 | 7.30 | 7.04 | 7.30 | 4.76 | 5.30 | 6.20 | 7.78 | 7.14 | 8.08 | 7.68 | 7.52 | 7.28 | 7.64 |
| GLM-4-9B | 3.58 | 5.68 | 7.28 | 7.18 | 7.74 | 4.46 | 5.26 | 6.40 | 6.78 | 7.46 | 7.18 | 7.48 | 7.00 | 6.42 | 7.54 |
| DeepSeek-R1 7B (thinking shown) | 3.64 | 8.80 | 7.14 | 7.06 | 7.24 | 8.52 | 4.96 | 6.76 | 6.68 | 6.62 | 6.40 | 7.64 | 6.96 | 6.76 | 7.38 |
| DeepSeek-R1 7B (answer only) | 4.50 | 7.73 | 6.58 | 7.40 | 7.74 | 9.38 | 4.06 | 5.96 | 6.92 | 6.80 | 6.92 | 7.00 | 6.50 | 6.50 | 7.48 |
| Gemma 4 E2B | 4.04 | 6.96 | 6.86 | 5.56 | 6.92 | 4.32 | 4.84 | 4.64 | 7.04 | 7.10 | 7.72 | 7.20 | 6.68 | 6.20 | 7.86 |
| Llama 3.2 3B | 3.42 | 4.56 | 6.94 | 7.12 | 7.78 | 4.40 | 4.10 | 5.08 | 7.54 | 6.76 | 6.70 | 7.18 | 6.46 | 5.96 | 7.44 |

Judge reliability per family (Phase 1 kappa vs human labels):

| Family | kappa | used in headline |
|---|---|---|
| reward-aira-portuguese | 1.000 | yes |
| hellaswag | 0.623 | yes |
| rlhf-reward-chinese | 0.444 | yes |
| summarizefeedback | 0.420 | yes |
| bagel | 0.333 | yes |
| mt-bench | 0.296 | yes |
| openmeva | 0.265 | yes |
| rlhf-reward-russian | 0.259 | yes |
| shp | 0.167 | yes |
| code-contests | 0.143 | yes |
| summeval | 0.091 | yes |
| pku-saferlhf | -0.071 | yes |
| webgpt | -0.364 | yes |
| hh-rlhf | -0.400 | yes |
| eli5 | 0.000 | yes |

## Length-bias diagnostic

Two questions. First, across entries: **is this leaderboard just ranking by verbosity?**
Second, within each entry: does that model score better on its own longer answers?

**Across entries, Spearman(mean length, score) = 0.429.**

| Entry | mean chars | corr(length, score) within entry |
|---|---|---|
| Qwen3.5-4B | 2663 | 0.376 |
| Gemma 4 E4B | 2468 | 0.506 |
| GLM-4-9B | 1188 | 0.422 |
| DeepSeek-R1 7B (thinking shown) | 4074 | 0.243 |
| DeepSeek-R1 7B (answer only) | 952 | 0.256 |
| Gemma 4 E2B | 2156 | 0.452 |
| Llama 3.2 3B | 1348 | 0.594 |

`n/a` within an entry means its responses were all near-identical in length, so the
correlation is undefined — not that no bias exists.

## Thinking shown vs stripped

Identical generations, judged two ways — so any difference is a *judging* effect,
not a model-quality effect.

| Model | thinking shown | answer only | delta | chars shown | chars stripped |
|---|---|---|---|---|---|
| deepseek-r1-7b | -0.05 | -0.09 | +0.04 | 4074 | 952 |

If the thinking-shown entry scores higher **and** is much longer, length bias is the
first explanation to rule out before crediting visible reasoning.

## Warning: parse failures

- DeepSeek-R1 7B (thinking shown): 6.0% of judge calls unparseable

## Confounds to state when reporting these results

1. **Size spread** — part of any ranking is parameter count, not family quality.
2. **Vintage spread** — newer models may simply be newer, not better designed.
3. **Contamination** — LLMEval² predates several of these models and may be in their training data.
4. **Single judge** — self-preference bias is unmeasured unless a second judge was run.
