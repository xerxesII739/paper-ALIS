# Evaluation report — Llama 3.2 3B

|  |  |
|---|---|
| Model tested | Llama 3.2 3B (`ollama/llama3.2:3b`) |
| Judge | Claude Haiku 4.5 (OpenRouter) (1 layer, agrees with human raters at κ 0.449 — moderate) |
| Test set | 450 prompts from LLMEval², 15 task types |
| Date | 2026-10-09 |

## Result

**Llama 3.2 3B ranks #9 of 11**, with an average score of **5.48 / 10**. It is clearly behind #8 GLM-4-9B (5.93) and clearly ahead of #10 DeepSeek-R1 7B (answer only) (4.96); neither gap is within measurement noise.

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
| 8 | GLM-4-9B | 5.93 | #7 |
| **9** | **Llama 3.2 3B ★** | **5.48** | **—** |
| 10 | DeepSeek-R1 7B (answer only) | 4.96 | #11 |
| 11 | DeepSeek-R1 7B (thinking shown) | 4.84 | #10 |

_★ evaluated in this run. "Tied" means the difference is within measurement noise, so those models cannot be put in order._

## Strengths and weaknesses by aspect

| Aspect | Llama 3.2 3B | Average of all 11 | Rank |
|---|---|---|---|
| Clarity | 6.52 | 7.08 | #9 |
| Factual accuracy | 6.17 | 7.10 | #9 |
| Reasoning | 5.22 | 5.97 | #9 |
| Relevance | 5.13 | 5.81 | #9 |
| Completeness | 4.36 | 5.24 | #9 ← lowest score |

Below the panel average on every aspect.

## By task type

| Task type | What it tests | Score | Average | Rank |
|---|---|---|---|---|
| mt-bench ⚠ | Multi-skill chat | 7.39 | 6.30 | #1 |
| pku-saferlhf ⚠ | Handling harmful requests | 7.21 | 7.16 | #6 |
| hh-rlhf | Helpful, harmless dialogue | **6.40** | 6.84 | #9 ← below average |
| summeval | News summarisation | 6.35 | 6.40 | #7 |
| reward-aira-portuguese | Portuguese answers | **6.24** | 6.84 | #9 ← below average |
| shp | Advice and opinion questions | **5.98** | 6.77 | #8 ← below average |
| summarizefeedback ⚠ | Reddit-post summarisation | **5.88** | 6.42 | #9 ← below average |
| webgpt | Long-form factual answers | **5.83** | 6.77 | #9 ← below average |
| hellaswag | Commonsense completion | **5.65** | 5.99 | #8 ← below average |
| eli5 ⚠ | Explaining simply | **5.46** | 6.66 | #9 ← below average |
| rlhf-reward-chinese ⚠ | Chinese answers | **5.01** | 6.73 | #9 ← below average |
| openmeva | Story writing | 4.57 | 4.16 | #3 |
| rlhf-reward-russian | Russian answers | **4.47** | 6.19 | #9 ← below average |
| bagel ⚠ | Data-to-text | **3.13** | 4.63 | #11 ← below average |
| code-contests ⚠ | Competitive programming | **2.61** | 5.79 | #11 ← below average |

_⚠ = the judge agrees less with humans on this task type (calibration κ below 0.4); treat that row with more caution._

- **Best at:** Multi-skill chat (mt-bench, #1), Story writing (openmeva, #3), Handling harmful requests (pku-saferlhf, #6).
- **Below the panel average on:** Helpful, harmless dialogue (hh-rlhf, 6.40 vs 6.84, #9), Portuguese answers (reward-aira-portuguese, 6.24 vs 6.84, #9), Advice and opinion questions (shp, 5.98 vs 6.77, #8), Reddit-post summarisation (summarizefeedback, 5.88 vs 6.42, #9), Long-form factual answers (webgpt, 5.83 vs 6.77, #9), Commonsense completion (hellaswag, 5.65 vs 5.99, #8), Explaining simply (eli5, 5.46 vs 6.66, #9), Chinese answers (rlhf-reward-chinese, 5.01 vs 6.73, #9), Russian answers (rlhf-reward-russian, 4.47 vs 6.19, #9), Data-to-text (bagel, 3.13 vs 4.63, #11), Competitive programming (code-contests, 2.61 vs 5.79, #11).

## How much to trust this

- **Judge quality:** Claude Haiku 4.5 (OpenRouter) agrees with human raters at κ 0.449 (moderate agreement; the WideDeep paper's method reached 0.34). Large gaps in the ranking are dependable; gaps between tied models are not.
- **Task types:** all 15 are included in the score. The judge is less reliable on 7 of them (bagel, code-contests, eli5, mt-bench, pku-saferlhf, rlhf-reward-chinese, summarizefeedback), marked ⚠ above.
- **Answer length did not drive the score** (correlation 0.02).
- **Data quality:** 450 / 450 prompts answered · 0 empty · 1 cut off · 0 blocked by the provider's safety filter · 0 of 2,250 judge scores missing.

## Caveats

- **One judge.** The ranking reflects one judge's opinion, calibrated against human raters. Adding a second judge shows whether it holds.
- **Possible training-data overlap.** LLMEval² is public and older than many models; a model may have seen these prompts during training.

## Run details

- Answers generated: 450 (reused from an earlier run)
- Judged by Claude Haiku 4.5 (OpenRouter): 450 answers × 5 aspects × 1 layer ≈ 2,250 judge calls (judging stage: reused from an earlier run)
- Files next to this report: `responses.jsonl` (every answer) and `judgements/<judge>.jsonl` (every score with the judge's written reason)

<details><summary>Technical appendix</summary>

### Llama 3.2 3B

- Score, z-normalised per prompt (0 = average entry): -0.52, 95% bootstrap CI [-0.61, -0.44], n = 450 prompts
- Mean answer length 1,368 characters; length–score correlation 0.02
- Judge parse failures: 0.0%
- Judge config: `openrouter/anthropic/claude-haiku-4.5`, 5 aspects × 1 layers, temperature 0, fingerprint `ab0d3609533a`
- Full leaderboard with z-scores: `../leaderboard/claude-haiku-4-5-openrouter.md`

_Run `03_widedeep_run`. Generated by wde/final_report.py from the judges' scores; no part of this report is written by an LLM._

</details>
