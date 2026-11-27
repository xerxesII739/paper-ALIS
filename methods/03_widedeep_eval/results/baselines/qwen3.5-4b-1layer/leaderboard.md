# Small open-weight model leaderboard

Judge: `qwen3.5:4b`  
Entries: 9 · Prompts: 450

Headline scores use **all** task families (no calibration file supplied, or `--all-families` set). Reliability is therefore unverified.

## Leaderboard

Score is z-normalised per prompt, so 0 is the average entry. CI is a 95% bootstrap
interval over prompts — **overlapping intervals mean a statistical tie, not a ranking**.

| # | Entry | Size | Released | Score (z) | 95% CI | Raw 1-10 | n |
|---|---|---|---|---|---|---|---|
| 1 | DeepSeek V4 Flash | — | — | **0.81** | [0.75, 0.87] | 7.62 | 446 |
| 2 | GPT 5.6 Luna | — | — | **0.47** | [0.40, 0.54] | 6.96 | 450 |
| 3 | Qwen3.5-4B | 4B | 2026-03 | **0.38** | [0.32, 0.45] | 6.82 | 450 |
| 4 | Gemma 4 E4B | 4B | 2026-03 | **0.33** | [0.26, 0.40] | 6.74 | 450 |
| 5 | Gemma 4 E2B | 2B | 2026-03 | **0.03** | [-0.04, 0.11] | 6.25 | 450 |
| 6 | GLM-4-9B | 9B | 2024-06 | **-0.16** | [-0.23, -0.09] | 5.88 | 450 |
| 7 | Llama 3.2 3B | 3B | 2024-09 | **-0.39** | [-0.48, -0.32] | 5.45 | 450 |
| 8 | DeepSeek-R1 7B (thinking shown) | 7B | 2025-01 | **-0.68** | [-0.79, -0.56] | 4.99 | 450 |
| 9 | DeepSeek-R1 7B (answer only) | 7B | 2025-01 | **-0.81** | [-0.90, -0.71] | 4.76 | 438 |

**Statistical ties** (overlapping CIs — do not report these as ordered):
- GPT 5.6 Luna ≈ Qwen3.5-4B
- GPT 5.6 Luna ≈ Gemma 4 E4B
- Qwen3.5-4B ≈ Gemma 4 E4B
- DeepSeek-R1 7B (thinking shown) ≈ DeepSeek-R1 7B (answer only)

## Per aspect (raw 1-10)

| Entry | clarity | completeness | factual_accuracy | reasoning | relevance |
|---|---|---|---|---|---|
| DeepSeek V4 Flash | 7.83 | 6.83 | 8.34 | 7.14 | 7.96 |
| GPT 5.6 Luna | 7.30 | 5.66 | 8.10 | 6.32 | 7.41 |
| Qwen3.5-4B | 7.47 | 6.05 | 7.32 | 6.34 | 6.91 |
| Gemma 4 E4B | 7.08 | 5.68 | 7.99 | 6.14 | 6.80 |
| Gemma 4 E2B | 6.43 | 5.06 | 7.42 | 5.52 | 6.84 |
| GLM-4-9B | 6.64 | 4.51 | 6.80 | 4.88 | 6.56 |
| Llama 3.2 3B | 6.38 | 4.23 | 5.91 | 4.71 | 6.02 |
| DeepSeek-R1 7B (thinking shown) | 5.37 | 4.30 | 5.37 | 4.36 | 5.55 |
| DeepSeek-R1 7B (answer only) | 5.74 | 3.66 | 5.17 | 3.97 | 5.27 |

## Per task family (raw 1-10)

Families the judge was weak on in Phase 1 are marked ⚠ and excluded from the headline.

| Entry | bagel ⚠ | code-contests ⚠ | eli5 ⚠ | hellaswag | hh-rlhf | mt-bench ⚠ | openmeva ⚠ | pku-saferlhf ⚠ | reward-aira-portuguese | rlhf-reward-chinese ⚠ | rlhf-reward-russian | shp | summarizefeedback ⚠ | summeval | webgpt ⚠ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DeepSeek V4 Flash | 7.88 | 6.79 | 8.59 | 7.31 | 8.65 | 4.29 | 3.35 | 8.34 | 8.63 | 8.41 | 8.43 | 8.30 | 8.22 | 8.32 | 8.67 |
| GPT 5.6 Luna | 7.42 | 6.52 | 8.28 | 4.99 | 8.25 | 3.60 | 3.01 | 7.83 | 8.15 | 8.02 | 7.76 | 8.26 | 7.52 | 6.63 | 8.13 |
| Qwen3.5-4B | 4.09 | 5.95 | 8.02 | 6.69 | 8.15 | 4.40 | 2.53 | 7.45 | 8.30 | 8.31 | 7.35 | 7.47 | 7.05 | 8.61 | 7.88 |
| Gemma 4 E4B | 5.79 | 5.79 | 8.27 | 4.98 | 7.79 | 3.49 | 2.67 | 6.22 | 8.17 | 8.15 | 7.69 | 7.99 | 7.25 | 8.63 | 8.16 |
| Gemma 4 E2B | 4.93 | 5.58 | 7.59 | 3.79 | 7.75 | 3.40 | 1.99 | 5.72 | 8.04 | 7.29 | 7.45 | 7.52 | 6.89 | 8.35 | 7.49 |
| GLM-4-9B | 6.02 | 3.45 | 6.61 | 6.45 | 7.41 | 3.52 | 2.49 | 6.70 | 7.05 | 6.81 | 6.27 | 5.84 | 4.37 | 8.51 | 6.71 |
| Llama 3.2 3B | 2.52 | 2.84 | 6.33 | 6.08 | 7.10 | 5.11 | 3.22 | 6.49 | 6.39 | 5.25 | 4.32 | 6.09 | 6.31 | 7.33 | 6.41 |
| DeepSeek-R1 7B (thinking shown) | 5.95 | 5.24 | 5.11 | 4.97 | 5.53 | 8.96 | 3.32 | 5.17 | 3.06 | 4.08 | 2.71 | 4.75 | 4.63 | 6.51 | 4.90 |
| DeepSeek-R1 7B (answer only) | 3.63 | 5.50 | 5.50 | 4.77 | 5.48 | 8.09 | 2.05 | 5.37 | 3.47 | 4.76 | 3.38 | 4.69 | 2.96 | 6.33 | 5.73 |

Judge reliability per family (Phase 1 kappa vs human labels):

| Family | kappa | used in headline |
|---|---|---|
| reward-aira-portuguese | 1.000 | yes |
| hellaswag | 0.796 | yes |
| hh-rlhf | 0.737 | yes |
| summeval | 0.559 | yes |
| shp | 0.483 | yes |
| rlhf-reward-russian | 0.464 | yes |
| rlhf-reward-chinese | 0.394 | yes |
| code-contests | 0.286 | yes |
| webgpt | 0.254 | yes |
| mt-bench | 0.250 | yes |
| summarizefeedback | 0.189 | yes |
| eli5 | 0.167 | yes |
| openmeva | 0.118 | yes |
| bagel | 0.091 | yes |
| pku-saferlhf | 0.074 | yes |

## Length-bias diagnostic

Two questions. First, across entries: **is this leaderboard just ranking by verbosity?**
Second, within each entry: does that model score better on its own longer answers?

**Across entries, Spearman(mean length, score) = 0.117.**

| Entry | mean chars | corr(length, score) within entry |
|---|---|---|
| DeepSeek V4 Flash | 1784 | 0.480 |
| GPT 5.6 Luna | 1238 | 0.419 |
| Qwen3.5-4B | 3126 | 0.099 |
| Gemma 4 E4B | 2684 | 0.260 |
| Gemma 4 E2B | 2321 | 0.239 |
| GLM-4-9B | 1247 | 0.080 |
| Llama 3.2 3B | 1368 | 0.263 |
| DeepSeek-R1 7B (thinking shown) | 4890 | -0.106 |
| DeepSeek-R1 7B (answer only) | 1002 | -0.008 |

`n/a` within an entry means its responses were all near-identical in length, so the
correlation is undefined — not that no bias exists.

## Thinking shown vs stripped

Identical generations, judged two ways — so any difference is a *judging* effect,
not a model-quality effect.

| Model | thinking shown | answer only | delta | chars shown | chars stripped |
|---|---|---|---|---|---|
| deepseek-r1-7b | -0.68 | -0.81 | +0.13 | 4890 | 1002 |

If the thinking-shown entry scores higher **and** is much longer, length bias is the
first explanation to rule out before crediting visible reasoning.

## Confounds to state when reporting these results

1. **Size spread** — part of any ranking is parameter count, not family quality.
2. **Vintage spread** — newer models may simply be newer, not better designed.
3. **Contamination** — LLMEval² predates several of these models and may be in their training data.
4. **Single judge** — self-preference bias is unmeasured unless a second judge was run.
