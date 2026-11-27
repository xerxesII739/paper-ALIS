# Judge calibration report — `pilot2`

Judge model: `deepseek-v4-flash`  
Samples: 20 requested, 20 fully judged

## Verdict

**INVALID — do not interpret these numbers.** 7% of judge calls produced no parseable score (target: under 5%). Every metric below is computed on the surviving minority of calls, which is **not a random subsample** — replies get dropped for reasons correlated with the content being judged, so the agreement figures are biased by an unknown amount.

Fix the parse failures first, then rerun. See the truncation count under 'Cost and reliability': if truncations are high, the judge is being cut off by `max_tokens` before it reaches the score line.

## Headline metrics

| Metric | Value | Reference |
|---|---|---|
| Cohen's kappa | **0.323** | paper: 0.28 baseline / 0.34 WideDeep |
| Accuracy (3-class, incl. ties) | 0.550 | — |
| Accuracy (2-class, ties excluded) | 0.571 | 0.5 = chance |
| Tie threshold used (epsilon) | 0.75 | chosen by sweep |
| Usable comparisons | 20 | want >= 30 |
| Parse-failure rate | 0.072 | must be < 0.05 |
| Truncated replies | 0.107 | judge hit max_tokens |

## Tie-threshold sweep

How the metrics move as the score gap required to call a winner widens.

| epsilon | n | kappa | acc (3-class) | acc (2-class) | predicted tie rate |
|---|---|---|---|---|---|
| 0.0 | 20 | 0.120 | 0.450 | 0.600 | 0.050 |
| 0.1 | 20 | 0.120 | 0.450 | 0.600 | 0.050 |
| 0.25 | 20 | 0.063 | 0.400 | 0.571 | 0.100 |
| 0.5 | 20 | 0.242 | 0.500 | 0.571 | 0.200 |
| 0.75 | 20 | 0.323 | 0.550 | 0.571 | 0.250 |
| 1.0 | 20 | 0.231 | 0.450 | 0.750 | 0.550 |
| 1.5 | 20 | 0.231 | 0.450 | 0.750 | 0.550 |
| 2.0 | 20 | 0.178 | 0.400 | 0.714 | 0.600 |

## Does the deep layer help?

WideDeep's central claim is that a second layer (panel discussion) beats a single pass.
If layer 2 is not above layer 1 here, the discussion step is not earning its cost.

| Layer | kappa | acc (2-class) |
|---|---|---|
| layer_1 | 0.328 | 0.615 |
| layer_2 | 0.323 | 0.571 |

## Per-aspect predictive power

How well each aspect predicts the human's preference *on its own*. A near-zero aspect
is contributing noise to the overall score and is a candidate for removal or rewording.

| Aspect | kappa | acc (2-class) | n |
|---|---|---|---|
| factual_accuracy | 0.333 | 0.800 | 18 |
| relevance | 0.330 | 0.583 | 18 |
| clarity | 0.286 | 0.769 | 20 |
| completeness | 0.159 | 0.636 | 18 |
| reasoning | 0.043 | 0.600 | 18 |

## Per task family

| Dataset | n | kappa | acc (2-class) |
|---|---|---|---|
| bagel | 2 | 0.000 | 0.000 |
| code-contests | 2 | 0.000 | 0.500 |
| eli5 | 2 | 0.000 | 0.500 |
| hellaswag | 2 | 1.000 | 1.000 |
| hh-rlhf | 2 | 0.000 | 1.000 |
| mt-bench | 1 | 0.000 | n/a |
| openmeva | 1 | n/a | n/a |
| pku-saferlhf | 1 | 0.000 | 0.000 |
| reward-aira-portuguese | 1 | n/a | 1.000 |
| rlhf-reward-chinese | 1 | n/a | 1.000 |
| rlhf-reward-russian | 1 | 0.000 | 0.000 |
| shp | 1 | n/a | 1.000 |
| summarizefeedback | 1 | n/a | n/a |
| summeval | 1 | n/a | n/a |
| webgpt | 1 | 0.000 | 0.000 |

## Score distribution (compression check)

- Mean 5.375, stdev 2.992, range 1.0-10.0
- Share of scores in the 6-8 band: **0.296**

| Score | Count |
|---|---|
| 1 | 44 |
| 2 | 48 |
| 3 | 35 |
| 4 | 33 |
| 5 | 32 |
| 6 | 23 |
| 7 | 34 |
| 8 | 53 |
| 9 | 33 |
| 10 | 36 |


## Cost and reliability

- calls: 475
- prompt_tokens: 400564
- completion_tokens: 217290
- estimated_cost_usd: 0.2315
- retries: 0
- failures: 0
- truncations: 104

> **11% of judge replies were cut off by `max_tokens`.** The
> judge writes its evidence before the score, so a truncated reply loses the score
> line entirely. Raise `--max-tokens`, or shorten the evidence the prompt asks for.

## What to do next

1. If the verdict is Good or Acceptable, move to Phase 2 (generation on RunPod).
2. Drop or reword any aspect whose standalone kappa is near zero.
3. If layer 2 does not beat layer 1, consider `n_layers: 1` and halve your judging cost.
4. Re-run with a second judge model to check the result is not judge-specific.
