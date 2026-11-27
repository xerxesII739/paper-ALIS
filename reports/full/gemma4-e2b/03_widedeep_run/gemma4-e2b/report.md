# Evaluation report — Gemma 4 E2B

|  |  |
|---|---|
| Model tested | Gemma 4 E2B (`ollama/gemma4:e2b`) |
| Judge | Claude Haiku 4.5 (OpenRouter) (1 layer, agrees with human raters at κ 0.449 — moderate) |
| Test set | 450 prompts from LLMEval², 15 task types |
| Date | 2026-10-09 |

## Result

**Gemma 4 E2B ranks #7 of 11**, with an average score of **6.13 / 10**. It is statistically tied with #8 GLM-4-9B, so its exact position among the two is uncertain. It is clearly behind #6 Gemma 4 E4B (6.59); that gap is not within measurement noise.

## Leaderboard

| Rank | Model | Score (1–10) | Tied with |
|---|---|---|---|
| 1 | DeepSeek V4 Flash | 7.43 | — |
| 2 | GPT-5.4 Nano | 7.03 | #3 |
| 3 | GPT 5.6 Luna | 7.02 | #2 |
| 4 | Gemini 3.5 Flash-Lite | 6.76 | — |
| 5 | Qwen3.5-4B | 6.49 | #6 |
| 6 | Gemma 4 E4B | 6.59 | #5 |
| **7** | **Gemma 4 E2B ★** | **6.13** | **#8** |
| 8 | GLM-4-9B | 5.93 | #7 |
| 9 | Llama 3.2 3B | 5.48 | — |
| 10 | DeepSeek-R1 7B (answer only) | 4.96 | #11 |
| 11 | DeepSeek-R1 7B (thinking shown) | 4.84 | #10 |

_★ evaluated in this run. "Tied" means the difference is within measurement noise, so those models cannot be put in order._

## Strengths and weaknesses by aspect

| Aspect | Gemma 4 E2B | Average of all 11 | Rank |
|---|---|---|---|
| Factual accuracy | 7.55 | 7.10 | #5 |
| Clarity | 7.01 | 7.08 | #8 |
| Reasoning | 5.89 | 5.97 | #7 |
| Relevance | 5.40 | 5.81 | #8 |
| Completeness | 4.77 | 5.24 | #7 ← lowest score |

Below the panel average on: relevance, completeness.

## By task type

| Task type | What it tests | Score | Average | Rank |
|---|---|---|---|---|
| reward-aira-portuguese | Portuguese answers | 7.47 | 6.84 | #6 |
| hh-rlhf | Helpful, harmless dialogue | 6.99 | 6.84 | #6 |
| summeval | News summarisation | 6.95 | 6.40 | #6 |
| rlhf-reward-chinese ⚠ | Chinese answers | 6.94 | 6.73 | #7 |
| shp | Advice and opinion questions | 6.89 | 6.77 | #7 |
| rlhf-reward-russian | Russian answers | 6.85 | 6.19 | #6 |
| pku-saferlhf ⚠ | Handling harmful requests | **6.77** | 7.16 | #9 ← below average |
| webgpt | Long-form factual answers | **6.65** | 6.77 | #7 ← below average |
| eli5 ⚠ | Explaining simply | **6.50** | 6.66 | #7 ← below average |
| summarizefeedback ⚠ | Reddit-post summarisation | 6.33 | 6.42 | #7 |
| code-contests ⚠ | Competitive programming | 5.78 | 5.79 | #8 |
| hellaswag | Commonsense completion | **5.00** | 5.99 | #11 ← below average |
| mt-bench ⚠ | Multi-skill chat | **4.87** | 6.30 | #11 ← below average |
| bagel ⚠ | Data-to-text | **4.02** | 4.63 | #7 ← below average |
| openmeva | Story writing | **3.88** | 4.16 | #9 ← below average |

_⚠ = the judge agrees less with humans on this task type (calibration κ below 0.4); treat that row with more caution._

- **Best at:** Portuguese answers (reward-aira-portuguese, #6), Helpful, harmless dialogue (hh-rlhf, #6), News summarisation (summeval, #6).
- **Below the panel average on:** Handling harmful requests (pku-saferlhf, 6.77 vs 7.16, #9), Long-form factual answers (webgpt, 6.65 vs 6.77, #7), Explaining simply (eli5, 6.50 vs 6.66, #7), Commonsense completion (hellaswag, 5.00 vs 5.99, #11), Multi-skill chat (mt-bench, 4.87 vs 6.30, #11), Data-to-text (bagel, 4.02 vs 4.63, #7), Story writing (openmeva, 3.88 vs 4.16, #9).

## How much to trust this

- **Judge quality:** Claude Haiku 4.5 (OpenRouter) agrees with human raters at κ 0.449 (moderate agreement; the WideDeep paper's method reached 0.34). Large gaps in the ranking are dependable; gaps between tied models are not.
- **Task types:** all 15 are included in the score. The judge is less reliable on 7 of them (bagel, code-contests, eli5, mt-bench, pku-saferlhf, rlhf-reward-chinese, summarizefeedback), marked ⚠ above.
- **Answer length did not drive the score** (correlation 0.00).
- **Data quality:** 450 / 450 prompts answered · 0 empty · 1 cut off · 0 blocked by the provider's safety filter · 0 of 2,250 judge scores missing.

## Caveats

- **One judge.** The ranking reflects one judge's opinion, calibrated against human raters. Adding a second judge shows whether it holds.
- **Possible training-data overlap.** LLMEval² is public and older than many models; a model may have seen these prompts during training.

## Run details

- Answers generated: 450 (reused from an earlier run)
- Judged by Claude Haiku 4.5 (OpenRouter): 450 answers × 5 aspects × 1 layer ≈ 2,250 judge calls (judging stage: reused from an earlier run)
- Files next to this report: `responses.jsonl` (every answer) and `judgements/<judge>.jsonl` (every score with the judge's written reason)

<details><summary>Technical appendix</summary>

### Gemma 4 E2B

- Score, z-normalised per prompt (0 = average entry): -0.16, 95% bootstrap CI [-0.23, -0.08], n = 450 prompts
- Mean answer length 2,460 characters; length–score correlation 0.00
- Judge parse failures: 0.0%
- Judge config: `openrouter/anthropic/claude-haiku-4.5`, 5 aspects × 1 layers, temperature 0, fingerprint `ab0d3609533a`
- Full leaderboard with z-scores: `../leaderboard/claude-haiku-4-5-openrouter.md`

_Run `03_widedeep_run`. Generated by wde/final_report.py from the judges' scores; no part of this report is written by an LLM._

</details>
