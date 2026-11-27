# Results summary — cross-judge leaderboard comparison

Phase 2 leaderboard on 450 LLMEval² prompts, scored by **4 independently-calibrated
judges**. The reference panel is **11 entries**: 9 tested models, with DeepSeek-R1 7B
judged two ways (thinking shown vs. stripped). The 9 original entries were judged by all
four judges. **GPT-5.4 Nano and Gemini 3.5 Flash-Lite** were added later and so far have
been judged by GPT 5.6 Luna only.

All-families scoring (no per-family reliability filter applied); see each judge's own
`leaderboard.md` for the reliable-families-only version.

## Judges used

| Judge | Calibration run | Judges with | Verdict | κ at that depth | κ at 1 / 2 layers | Parse-fail rate |
|---|---|---|---|---|---|---|
| `gpt-5.6-luna` | `calibration-luna` | **2 layers** | Good | **0.540** | 0.477 / **0.540** | 0.0% |
| `deepseek-v4-flash` | `calibration-deepseek-v4-flash` | 1 layer | Good | 0.492 | **0.492** / 0.468 | 0.4% |
| `gemma4:e4b` | `calibration-gemma` | 1 layer | Good | 0.436 | 0.436 / **0.493** | 0.1% |
| `qwen3.5:4b` | `calibration-qwen` | 1 layer | Good | 0.394 | **0.394** / 0.378 | 0.0% |
| `deepseek-r1:7b` | `calibration-r1` | — | **Weak** — below paper's 0.28 baseline | — | — / 0.240 | 0.2% |
| `claude-sonnet-5` | `calibration-claude` | — | **INVALID** — API balance ran out mid-run; 2,037/3,048 calls errored | — | — / 0.454* | 68.3% |

Every calibration was a 2-layer run, which also records what layer 1 alone scored. "κ at
that depth" is the one that applies to the judge's leaderboard below. Earlier versions of
this summary quoted the 2-layer value for every judge; for the three 1-layer judges the
applicable value is the layer-1 one. All four still clear the paper's 0.34.

*Not meaningful — computed on the 47/150 samples (a non-random subset) that happened
to complete before the balance ran out. A billing outcome, not a measurement of Claude.
`deepseek-r1:7b` and `claude-sonnet-5` were therefore never promoted to a full judging
run; only the four "Good" judges above produced a leaderboard.

**Why Luna uses 2 layers.** For DeepSeek and Qwen the second (discussion) layer did not
help (0.492 → 0.468, 0.394 → 0.378), so one layer is the right depth. For Luna it did
(0.477 → 0.540), so Luna judges with two, and its column below is the 2-layer run. The
earlier 1-layer Luna run is compared in its own section further down. **Gemma is in the
same position as Luna was** (0.436 → 0.493) but its leaderboard is still the 1-layer run;
re-judging it at 2 layers needs the GPU.

Reference: the WideDeep paper reports κ=0.28 (baseline) / 0.34 (WideDeep) on LLMEval².

## Cross-judge leaderboard (rank · raw score / 10 · z-score)

| Entry | `deepseek-v4-flash` | `gpt-5.6-luna` (2 layers) | `gpt-5.6-luna` (1 layer) | `gemma4:e4b` | `qwen3.5:4b` |
|---|---|---|---|---|---|
| **DeepSeek V4 Flash** | **#1** · 8.01 · z 1.10 *self* | **#1** · 8.17 · z 1.06 | **#1** · 8.23 · z 1.16 | **#1** · 8.94 · z 0.69 | **#1** · 7.62 · z 0.81 |
| GPT 5.6 Luna | #2 · 7.44 · z 0.70 | #2 · 8.06 · z 0.95 *self* | #2 · 8.07 · z 1.00 *self* | #5 · 8.37 · z 0.14 | #2 · 6.96 · z 0.47 |
| GPT-5.4 Nano | *not judged* | #3 · 7.58 · z 0.73 | *not judged* | *not judged* | *not judged* |
| Gemini 3.5 Flash-Lite | *not judged* | #4 · 6.98 · z 0.21 | *not judged* | *not judged* | *not judged* |
| Gemma 4 E4B | #3 · 6.81 · z 0.41 | #5 · 6.78 · z 0.06 | #3 · 6.88 · z 0.19 | #3 · 8.82 · z 0.56 *self* | #4 · 6.74 · z 0.33 |
| Qwen3.5-4B | #4 · 6.43 · z 0.18 | #8 · 6.25 · z -0.29 | #6 · 6.40 · z -0.14 | #2 · 8.91 · z 0.60 | #3 · 6.82 · z 0.38 *self* |
| GLM-4-9B | #5 · 6.05 · z -0.08 | #6 · 6.47 · z -0.14 | #4 · 6.56 · z -0.01 | #6 · 7.90 · z -0.26 | #6 · 5.88 · z -0.16 |
| Gemma 4 E2B | #6 · 6.04 · z -0.11 | #7 · 6.46 · z -0.16 | #5 · 6.52 · z -0.06 | #4 · 8.41 · z 0.22 | #5 · 6.25 · z 0.03 |
| Llama 3.2 3B | #7 · 5.43 · z -0.45 | #9 · 5.80 · z -0.50 | #7 · 5.86 · z -0.43 | #7 · 7.41 · z -0.52 | #7 · 5.45 · z -0.39 |
| DeepSeek-R1 7B (answer only) | #8 · 5.15 · z -0.72 | #10 · 5.48 · z -0.83 | #8 · 5.61 · z -0.72 | #9 · 7.32 · z -0.91 | #9 · 4.76 · z -0.81 |
| DeepSeek-R1 7B (thinking shown) | #9 · 4.67 · z -1.02 | #11 · 5.06 · z -1.11 | #9 · 5.16 · z -1.00 | #8 · 7.70 · z -0.55 | #8 · 4.99 · z -0.68 |

**Reading the columns:** Luna appears twice. The 2-layer column is the official one (its
κ 0.540 is the one quoted); the 1-layer column (κ 0.477) is the earlier run, kept for
comparison. The 2-layer column ranks 11 entries and the others rank 9, so its rank numbers
run two places higher from #3 down. Among the 9 entries all four
judges scored, Luna's 2-layer order is DeepSeek V4 Flash, Luna, Gemma 4 E4B, GLM-4-9B,
Gemma 4 E2B, Qwen3.5-4B, Llama 3.2 3B, R1 answer-only, R1 thinking-shown. z-scores are
normalised per prompt across the entries in that judge's run, so they compare *within* a
column, not across columns.

**Raw score vs rank:** the raw score is the plain average of the five aspect scores (1–10)
over all answered prompts. The rank follows the z-score, which compares entries prompt by
prompt, so it is not thrown off by an entry skipping hard prompts or by one judge being
more generous. That is why the two can disagree: under Gemma, R1 (thinking shown) has a
higher raw score than Llama 3.2 3B (7.70 vs 7.41) but ranks below it. Raw scores also do
not compare across judges — Gemma scores everyone about 1.5 points higher than the others.

## Key findings

1. **DeepSeek V4 Flash is unanimous #1** across all four judges — including three
   judges (Luna, Gemma, Qwen) with no self-interest in that result. DeepSeek V4 Flash is
   also a judge and ranks itself #1, but the other three agreeing makes that
   irrelevant here. This is the strongest cross-validated signal this pipeline can
   produce, and it holds up even after restricting to each judge's own
   reliable-families-only subset (see each run's own `leaderboard.md`).

2. **Llama 3.2 3B ranks last among the non-R1 entries under every judge** (#7 of 9
   under DeepSeek, Gemma, Qwen and 1-layer Luna; #9 of 11 under 2-layer Luna), always
   above both DeepSeek-R1 variants.

3. **The bottom two slots always belong to the DeepSeek-R1 pair**, but which variant
   is worse flips by judge: `deepseek-v4-flash` and `gpt-5.6-luna` both rate
   *thinking-shown* worse than *answer-only* (consistent with length bias — the
   thinking-shown reply averages ~4x longer); `gemma4:e4b` and `qwen3.5:4b` rate it
   the other way around. Either way, both DeepSeek-R1 entries are unanimously the two
   worst-scoring entries.

4. **Self-preference: mixed evidence, not a consistent pattern.** Comparing each
   judge's rank for its own model with the other judges' ranks (among the 9 shared
   entries):
   - GPT 5.6 Luna: #2 under itself; #2 under DeepSeek and Qwen, #5 under Gemma. Only
     Gemma ranks it lower.
   - Gemma 4 E4B: #3 under itself; #3 under DeepSeek and Luna, #4 under Qwen. At most
     one place of difference.
   - Qwen3.5-4B: #3 under itself; #4 under DeepSeek, #6 under Luna — but #2 under
     Gemma, higher than it ranks itself.
   - DeepSeek V4 Flash: #1 under itself and under every other judge, so no test.

   The one sizeable gap is Gemma ranking Luna #5. Self-preference cannot be ruled out,
   but these runs do not show every judge favouring its own model.

5. **The middle of the pack is judge-dependent, not settled.** Excluding the
   unanimous top and the unanimous bottom three, the remaining ranking (Luna, Gemma
   4 E4B, Qwen3.5-4B, GLM-4-9B, Gemma 4 E2B) reorders substantially depending on
   which judge is used — treat any ordering claim within that band as unreliable
   without a specific judge caveat.

6. **GPT-5.4 Nano and Gemini 3.5 Flash-Lite (Luna only so far).** Under Luna, Nano is
   #3 of 11 (7.58/10), clearly separated from both #2 Luna and #4 Gemini — not a
   statistical tie. Gemini is #4 (6.98/10), just ahead of Gemma 4 E4B. Two cautions
   before quoting these: Nano and the judge are **both OpenAI models**, so a same-family
   preference cannot be excluded; and **one judge is not a cross-judge result**. Judging
   both with `deepseek-v4-flash` (about $2.60) would test whether they hold.

## Luna at 1 layer vs 2 layers

The same 9 entries' answers, judged by Luna at both depths:

| Entry | 1 layer (κ 0.477) | 2 layers (κ 0.540), among the same 9 |
|---|---|---|
| DeepSeek V4 Flash | #1 (1.16) | #1 |
| GPT 5.6 Luna | #2 (1.00) | #2 |
| Gemma 4 E4B | #3 (0.19) | #3 |
| GLM-4-9B | #4 (-0.01) | #4 |
| Gemma 4 E2B | #5 (-0.06) | #5 |
| Qwen3.5-4B | #6 (-0.14) | #6 |
| Llama 3.2 3B | #7 (-0.43) | #7 |
| DeepSeek-R1 7B (answer only) | #8 (-0.72) | #8 |
| DeepSeek-R1 7B (thinking shown) | #9 (-1.00) | #9 |

**The order is identical.** The deeper layer raises Luna's agreement with humans on
calibration but does not change how it orders these 9 models. The 2-layer run is the
official one because its κ is the one quoted for Luna.

## Per-aspect breakdown (raw 1–10)

### Judge: `deepseek-v4-flash`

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

### Judge: `gpt-5.6-luna` (2 layers)

| Entry | clarity | completeness | factual_accuracy | reasoning | relevance |
|---|---|---|---|---|---|
| DeepSeek V4 Flash | 8.67 | 7.57 | 8.38 | 7.75 | 8.47 |
| GPT 5.6 Luna | 8.77 | 6.78 | 8.89 | 7.57 | 8.30 |
| GPT-5.4 Nano | 8.49 | 6.44 | 8.02 | 7.18 | 7.78 |
| Gemini 3.5 Flash-Lite | 8.14 | 5.90 | 6.91 | 6.63 | 7.30 |
| Gemma 4 E4B | 7.70 | 5.68 | 7.12 | 6.51 | 6.90 |
| GLM-4-9B | 7.60 | 5.13 | 6.75 | 5.90 | 6.95 |
| Gemma 4 E2B | 7.59 | 4.90 | 7.25 | 6.15 | 6.39 |
| Qwen3.5-4B | 7.38 | 5.68 | 5.75 | 5.79 | 6.64 |
| Llama 3.2 3B | 7.18 | 4.46 | 5.92 | 5.28 | 6.15 |
| DeepSeek-R1 7B (answer only) | 6.80 | 4.32 | 5.66 | 5.03 | 5.60 |
| DeepSeek-R1 7B (thinking shown) | 5.79 | 4.32 | 5.22 | 4.76 | 5.21 |

### Judge: `gpt-5.6-luna` (1 layer, superseded)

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

### Judge: `gemma4:e4b`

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

### Judge: `qwen3.5:4b`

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

**Cross-judge aspect note:** `completeness` and `reasoning` are consistently the
two lowest-scoring aspects for nearly every entry under every judge, while `clarity`
and `factual_accuracy` score highest. This pattern holds regardless of which model
generated the response or which model is judging it — likely reflects genuine
rubric difficulty for those two aspects rather than a per-model weakness. GPT-5.4 Nano
and Gemini 3.5 Flash-Lite follow the same pattern under Luna.

## Known caveats / confounds

1. **Size spread** — part of any ranking is parameter count, not family quality.
   GPT 5.6 Luna, GPT-5.4 Nano, Gemini 3.5 Flash-Lite and DeepSeek V4 Flash are closed
   models with undisclosed sizes.
2. **Vintage spread** — newer models (Gemma 4, Qwen3.5, gpt5.6-luna, deepseek-v4-flash,
   all 2026) may simply be newer, not better designed, vs. older entries
   (Llama 3.2, GLM-4, DeepSeek-R1, 2024–2025).
3. **Contamination** — LLMEval² predates several of these models and may be in
   their training data.
4. **Self-preference bias** — mixed evidence (finding 4); not corrected for. Two
   judge/model pairs share a company: DeepSeek V4 Flash judging itself, and GPT 5.6
   Luna judging both itself and GPT-5.4 Nano.
5. **Unequal judge coverage** — GPT-5.4 Nano and Gemini 3.5 Flash-Lite have one judge's
   ranking, not four. Their positions are not cross-validated.
6. **Per-judge family reliability varies** — `qwen3.5:4b` is only calibrated
   reliable on 6/15 task families (vs. 9/15 for the other three judges), so its
   effective sample per entry drops to 180/450 when family-filtering is applied.
7. **A handful of prompts had no usable answer and were excluded, not scored as
   failures** — empty generations from DeepSeek V4 Flash (4/450) and DeepSeek-R1
   answer-only (12/450), and 2/450 Gemini 3.5 Flash-Lite prompts blocked by Google's
   safety filter — consistent with how this project treats empty responses everywhere
   else.

## Full detail

For per-family breakdowns, length-bias diagnostics, statistical-tie flags, and the
thinking-shown-vs-stripped comparison, see each judge's own leaderboard:

- `baselines/deepseek-v4-flash-1layer/leaderboard.md` (judge: deepseek-v4-flash)
- `baselines/gpt5.6-luna-2layer/leaderboard.md` (judge: gpt-5.6-luna, 2 layers — 11 entries)
- `baselines/gemma4-e4b-1layer/leaderboard.md` (judge: gemma4:e4b)
- `baselines/qwen3.5-4b-1layer/leaderboard.md` (judge: qwen3.5:4b)
- `baselines/gpt5.6-luna-1layer/leaderboard.md` (judge: gpt-5.6-luna, 1 layer — superseded)

Plain-language reports for the two newest models:
`run-gemini3.5-flash-lite_gpt5.4-nano/gpt5.4-nano/report.md` and
`run-gemini3.5-flash-lite_gpt5.4-nano/gemini3.5-flash-lite/report.md`.

For calibration methodology and full per-family/per-aspect kappa breakdowns per
judge, see each `results/calibration-*/calibration_report.md`.
