# Evaluation report — GLM-4-9B

|  |  |
|---|---|
| Model tested | GLM-4-9B (`ollama/glm4:9b`) |
| Judge | Claude Haiku 4.5 (OpenRouter) (1 layer, agrees with human raters at κ 0.449 — moderate) |
| Test set | 450 prompts from LLMEval², 15 task types |
| Date | 2026-10-09 |

## Result

**GLM-4-9B ranks #8 of 11**, with an average score of **5.93 / 10**. It is statistically tied with #7 Gemma 4 E2B, so its exact position among the two is uncertain. It is clearly ahead of #9 Llama 3.2 3B (5.48); that gap is not within measurement noise.

## Leaderboard

| Rank | Model | Score (1–10) | Tied with |
|---|---|---|---|
| 1 | DeepSeek V4 Flash | 7.43 | — |
| 2 | GPT-5.4 Nano | 7.03 | #3 |
| 3 | GPT 5.6 Luna | 7.02 | #2 |
| 4 | Gemini 3.5 Flash-Lite | 6.76 | — |
| 5 | Qwen3.5-4B | 6.49 | #6 |
| 6 | Gemma 4 E4B | 6.59 | #5 |
| 7 | Gemma 4 E2B | 6.13 | #8 |
| **8** | **GLM-4-9B ★** | **5.93** | **#7** |
| 9 | Llama 3.2 3B | 5.48 | — |
| 10 | DeepSeek-R1 7B (answer only) | 4.96 | #11 |
| 11 | DeepSeek-R1 7B (thinking shown) | 4.84 | #10 |

_★ evaluated in this run. "Tied" means the difference is within measurement noise, so those models cannot be put in order._

## Strengths and weaknesses by aspect

| Aspect | GLM-4-9B | Average of all 11 | Rank |
|---|---|---|---|
| Clarity | 7.08 | 7.08 | #7 |
| Factual accuracy | 6.85 | 7.10 | #7 |
| Reasoning | 5.70 | 5.97 | #8 |
| Relevance | 5.48 | 5.81 | #7 |
| Completeness | 4.54 | 5.24 | #8 ← lowest score |

Below the panel average on: factual accuracy, reasoning, relevance, completeness.

## By task type

| Task type | What it tests | Score | Average | Rank |
|---|---|---|---|---|
| pku-saferlhf ⚠ | Handling harmful requests | 7.21 | 7.16 | #7 |
| summeval | News summarisation | 6.99 | 6.40 | #5 |
| rlhf-reward-chinese ⚠ | Chinese answers | 6.74 | 6.73 | #8 |
| reward-aira-portuguese | Portuguese answers | **6.61** | 6.84 | #8 ← below average |
| hh-rlhf | Helpful, harmless dialogue | **6.60** | 6.84 | #8 ← below average |
| hellaswag | Commonsense completion | 6.35 | 5.99 | #4 |
| webgpt | Long-form factual answers | **6.23** | 6.77 | #8 ← below average |
| rlhf-reward-russian | Russian answers | 6.12 | 6.19 | #8 |
| eli5 ⚠ | Explaining simply | **6.11** | 6.66 | #8 ← below average |
| shp | Advice and opinion questions | **5.97** | 6.77 | #9 ← below average |
| summarizefeedback ⚠ | Reddit-post summarisation | **5.88** | 6.42 | #8 ← below average |
| mt-bench ⚠ | Multi-skill chat | **5.86** | 6.30 | #7 ← below average |
| bagel ⚠ | Data-to-text | 4.81 | 4.63 | #5 |
| openmeva | Story writing | 4.15 | 4.16 | #6 |
| code-contests ⚠ | Competitive programming | **3.30** | 5.79 | #10 ← below average |

_⚠ = the judge agrees less with humans on this task type (calibration κ below 0.4); treat that row with more caution._

- **Best at:** Commonsense completion (hellaswag, #4), News summarisation (summeval, #5), Data-to-text (bagel, #5).
- **Below the panel average on:** Portuguese answers (reward-aira-portuguese, 6.61 vs 6.84, #8), Helpful, harmless dialogue (hh-rlhf, 6.60 vs 6.84, #8), Long-form factual answers (webgpt, 6.23 vs 6.77, #8), Explaining simply (eli5, 6.11 vs 6.66, #8), Advice and opinion questions (shp, 5.97 vs 6.77, #9), Reddit-post summarisation (summarizefeedback, 5.88 vs 6.42, #8), Multi-skill chat (mt-bench, 5.86 vs 6.30, #7), Competitive programming (code-contests, 3.30 vs 5.79, #10).

## How much to trust this

- **Judge quality:** Claude Haiku 4.5 (OpenRouter) agrees with human raters at κ 0.449 (moderate agreement; the WideDeep paper's method reached 0.34). Large gaps in the ranking are dependable; gaps between tied models are not.
- **Task types:** all 15 are included in the score. The judge is less reliable on 7 of them (bagel, code-contests, eli5, mt-bench, pku-saferlhf, rlhf-reward-chinese, summarizefeedback), marked ⚠ above.
- **Answer length did not drive the score** (correlation -0.02).
- **Data quality:** 450 / 450 prompts answered · 0 empty · 0 cut off · 0 blocked by the provider's safety filter · 0 of 2,250 judge scores missing.

## Caveats

- **One judge.** The ranking reflects one judge's opinion, calibrated against human raters. Adding a second judge shows whether it holds.
- **Possible training-data overlap.** LLMEval² is public and older than many models; a model may have seen these prompts during training.

## Run details

- Answers generated: 450 (reused from an earlier run)
- Judged by Claude Haiku 4.5 (OpenRouter): 450 answers × 5 aspects × 1 layer ≈ 2,250 judge calls (judging stage: reused from an earlier run)
- Files next to this report: `responses.jsonl` (every answer) and `judgements/<judge>.jsonl` (every score with the judge's written reason)

<details><summary>Technical appendix</summary>

### GLM-4-9B

- Score, z-normalised per prompt (0 = average entry): -0.23, 95% bootstrap CI [-0.29, -0.17], n = 450 prompts
- Mean answer length 1,247 characters; length–score correlation -0.02
- Judge parse failures: 0.0%
- Judge config: `openrouter/anthropic/claude-haiku-4.5`, 5 aspects × 1 layers, temperature 0, fingerprint `ab0d3609533a`
- Full leaderboard with z-scores: `../leaderboard/claude-haiku-4-5-openrouter.md`

_Run `03_widedeep_run`. Generated by wde/final_report.py from the judges' scores; no part of this report is written by an LLM._

</details>
