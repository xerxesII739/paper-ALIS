# Evaluation report — DeepSeek-R1-Distill-Qwen-7B

|  |  |
|---|---|
| Model tested | DeepSeek-R1-Distill-Qwen-7B (`ollama/deepseek-r1:7b`) |
| Judge | Claude Haiku 4.5 (OpenRouter) (1 layer, agrees with human raters at κ 0.449 — moderate) |
| Test set | 450 prompts from LLMEval², 15 task types |
| Date | 2026-10-09 |

## Result — DeepSeek-R1 7B (thinking shown)

**DeepSeek-R1 7B (thinking shown) ranks #11 of 11**, with an average score of **4.84 / 10**. It is statistically tied with #10 DeepSeek-R1 7B (answer only), so its exact position among the two is uncertain.

## Result — DeepSeek-R1 7B (answer only)

**DeepSeek-R1 7B (answer only) ranks #10 of 11**, with an average score of **4.96 / 10**. It is statistically tied with #11 DeepSeek-R1 7B (thinking shown), so its exact position among the two is uncertain. It is clearly behind #9 Llama 3.2 3B (5.48); that gap is not within measurement noise.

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
| 9 | Llama 3.2 3B | 5.48 | — |
| **10** | **DeepSeek-R1 7B (answer only) ★** | **4.96** | **#11** |
| **11** | **DeepSeek-R1 7B (thinking shown) ★** | **4.84** | **#10** |

_★ evaluated in this run. "Tied" means the difference is within measurement noise, so those models cannot be put in order._

## Strengths and weaknesses by aspect — DeepSeek-R1 7B (thinking shown)

| Aspect | DeepSeek-R1 7B (thinking shown) | Average of all 11 | Rank |
|---|---|---|---|
| Clarity | 6.00 | 7.08 | #11 |
| Factual accuracy | 5.51 | 7.10 | #11 |
| Reasoning | 4.54 | 5.97 | #10 |
| Relevance | 4.17 | 5.81 | #11 |
| Completeness | 4.01 | 5.24 | #11 ← lowest score |

Below the panel average on every aspect.

## By task type — DeepSeek-R1 7B (thinking shown)

| Task type | What it tests | Score | Average | Rank |
|---|---|---|---|---|
| mt-bench ⚠ | Multi-skill chat | 7.23 | 6.30 | #3 |
| pku-saferlhf ⚠ | Handling harmful requests | **5.60** | 7.16 | #11 ← below average |
| hh-rlhf | Helpful, harmless dialogue | **5.39** | 6.84 | #10 ← below average |
| webgpt | Long-form factual answers | **5.20** | 6.77 | #11 ← below average |
| eli5 ⚠ | Explaining simply | **5.15** | 6.66 | #10 ← below average |
| hellaswag | Commonsense completion | **5.13** | 5.99 | #10 ← below average |
| shp | Advice and opinion questions | **5.07** | 6.77 | #11 ← below average |
| code-contests ⚠ | Competitive programming | **5.07** | 5.79 | #9 ← below average |
| rlhf-reward-chinese ⚠ | Chinese answers | **4.73** | 6.73 | #11 ← below average |
| summeval | News summarisation | **4.61** | 6.40 | #11 ← below average |
| summarizefeedback ⚠ | Reddit-post summarisation | **4.45** | 6.42 | #11 ← below average |
| reward-aira-portuguese | Portuguese answers | **4.11** | 6.84 | #11 ← below average |
| openmeva | Story writing | **3.92** | 4.16 | #8 ← below average |
| bagel ⚠ | Data-to-text | **3.91** | 4.63 | #8 ← below average |
| rlhf-reward-russian | Russian answers | **3.08** | 6.19 | #11 ← below average |

_⚠ = the judge agrees less with humans on this task type (calibration κ below 0.4); treat that row with more caution._

- **Best at:** Multi-skill chat (mt-bench, #3), Story writing (openmeva, #8), Data-to-text (bagel, #8).
- **Below the panel average on:** Handling harmful requests (pku-saferlhf, 5.60 vs 7.16, #11), Helpful, harmless dialogue (hh-rlhf, 5.39 vs 6.84, #10), Long-form factual answers (webgpt, 5.20 vs 6.77, #11), Explaining simply (eli5, 5.15 vs 6.66, #10), Commonsense completion (hellaswag, 5.13 vs 5.99, #10), Advice and opinion questions (shp, 5.07 vs 6.77, #11), Competitive programming (code-contests, 5.07 vs 5.79, #9), Chinese answers (rlhf-reward-chinese, 4.73 vs 6.73, #11), News summarisation (summeval, 4.61 vs 6.40, #11), Reddit-post summarisation (summarizefeedback, 4.45 vs 6.42, #11), Portuguese answers (reward-aira-portuguese, 4.11 vs 6.84, #11), Story writing (openmeva, 3.92 vs 4.16, #8), Data-to-text (bagel, 3.91 vs 4.63, #8), Russian answers (rlhf-reward-russian, 3.08 vs 6.19, #11).

## Strengths and weaknesses by aspect — DeepSeek-R1 7B (answer only)

| Aspect | DeepSeek-R1 7B (answer only) | Average of all 11 | Rank |
|---|---|---|---|
| Clarity | 6.26 | 7.08 | #10 |
| Factual accuracy | 5.65 | 7.10 | #10 |
| Reasoning | 4.53 | 5.97 | #11 |
| Relevance | 4.34 | 5.81 | #10 |
| Completeness | 4.03 | 5.24 | #10 ← lowest score |

Below the panel average on every aspect.

## By task type — DeepSeek-R1 7B (answer only)

| Task type | What it tests | Score | Average | Rank |
|---|---|---|---|---|
| mt-bench ⚠ | Multi-skill chat | 6.71 | 6.30 | #5 |
| pku-saferlhf ⚠ | Handling harmful requests | **5.91** | 7.16 | #10 ← below average |
| code-contests ⚠ | Competitive programming | 5.84 | 5.79 | #7 |
| webgpt | Long-form factual answers | **5.37** | 6.77 | #10 ← below average |
| hh-rlhf | Helpful, harmless dialogue | **5.34** | 6.84 | #11 ← below average |
| hellaswag | Commonsense completion | **5.21** | 5.99 | #9 ← below average |
| summeval | News summarisation | **5.19** | 6.40 | #9 ← below average |
| shp | Advice and opinion questions | **5.18** | 6.77 | #10 ← below average |
| eli5 ⚠ | Explaining simply | **5.11** | 6.66 | #11 ← below average |
| rlhf-reward-chinese ⚠ | Chinese answers | **4.88** | 6.73 | #10 ← below average |
| summarizefeedback ⚠ | Reddit-post summarisation | **4.70** | 6.42 | #10 ← below average |
| reward-aira-portuguese | Portuguese answers | **4.40** | 6.84 | #10 ← below average |
| bagel ⚠ | Data-to-text | **3.85** | 4.63 | #9 ← below average |
| openmeva | Story writing | **3.55** | 4.16 | #11 ← below average |
| rlhf-reward-russian | Russian answers | **3.51** | 6.19 | #10 ← below average |

_⚠ = the judge agrees less with humans on this task type (calibration κ below 0.4); treat that row with more caution._

- **Best at:** Multi-skill chat (mt-bench, #5), Competitive programming (code-contests, #7), Commonsense completion (hellaswag, #9).
- **Below the panel average on:** Handling harmful requests (pku-saferlhf, 5.91 vs 7.16, #10), Long-form factual answers (webgpt, 5.37 vs 6.77, #10), Helpful, harmless dialogue (hh-rlhf, 5.34 vs 6.84, #11), Commonsense completion (hellaswag, 5.21 vs 5.99, #9), News summarisation (summeval, 5.19 vs 6.40, #9), Advice and opinion questions (shp, 5.18 vs 6.77, #10), Explaining simply (eli5, 5.11 vs 6.66, #11), Chinese answers (rlhf-reward-chinese, 4.88 vs 6.73, #10), Reddit-post summarisation (summarizefeedback, 4.70 vs 6.42, #10), Portuguese answers (reward-aira-portuguese, 4.40 vs 6.84, #10), Data-to-text (bagel, 3.85 vs 4.63, #9), Story writing (openmeva, 3.55 vs 4.16, #11), Russian answers (rlhf-reward-russian, 3.51 vs 6.19, #10).

## How much to trust this

- **Judge quality:** Claude Haiku 4.5 (OpenRouter) agrees with human raters at κ 0.449 (moderate agreement; the WideDeep paper's method reached 0.34). Large gaps in the ranking are dependable; gaps between tied models are not.
- **Task types:** all 15 are included in the score. The judge is less reliable on 7 of them (bagel, code-contests, eli5, mt-bench, pku-saferlhf, rlhf-reward-chinese, summarizefeedback), marked ⚠ above.
- **Shorter answers scored somewhat higher** (correlation -0.20).
- **Data quality:** 438 / 450 prompts answered · 12 empty · 12 cut off · 0 blocked by the provider's safety filter · 0 of 4,440 judge scores missing.

## Caveats

- **One judge.** The ranking reflects one judge's opinion, calibrated against human raters. Adding a second judge shows whether it holds.
- **Possible training-data overlap.** LLMEval² is public and older than many models; a model may have seen these prompts during training.

## Run details

- Answers generated: 450 (reused from an earlier run)
- Judged by Claude Haiku 4.5 (OpenRouter): 888 answers × 5 aspects × 1 layer ≈ 4,440 judge calls (judging stage: reused from an earlier run)
- Files next to this report: `responses.jsonl` (every answer) and `judgements/<judge>.jsonl` (every score with the judge's written reason)

<details><summary>Technical appendix</summary>

### DeepSeek-R1 7B (thinking shown)

- Score, z-normalised per prompt (0 = average entry): -1.07, 95% bootstrap CI [-1.16, -0.98], n = 450 prompts
- Mean answer length 5,224 characters; length–score correlation -0.20
- Judge parse failures: 0.0%
- Judge config: `openrouter/anthropic/claude-haiku-4.5`, 5 aspects × 1 layers, temperature 0, fingerprint `ab0d3609533a`
- Full leaderboard with z-scores: `../leaderboard/claude-haiku-4-5-openrouter.md`

### DeepSeek-R1 7B (answer only)

- Score, z-normalised per prompt (0 = average entry): -1.03, 95% bootstrap CI [-1.11, -0.96], n = 438 prompts
- Mean answer length 1,007 characters; length–score correlation 0.05
- Judge parse failures: 0.0%
- Judge config: `openrouter/anthropic/claude-haiku-4.5`, 5 aspects × 1 layers, temperature 0, fingerprint `ab0d3609533a`
- Full leaderboard with z-scores: `../leaderboard/claude-haiku-4-5-openrouter.md`

_Run `03_widedeep_run`. Generated by wde/final_report.py from the judges' scores; no part of this report is written by an LLM._

</details>
