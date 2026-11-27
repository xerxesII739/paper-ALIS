# Judge calibration report — `pilot`

Judge model: `deepseek-v4-flash`  
Samples: 20 requested, 20 fully judged

## Verdict

**INVALID — do not interpret these numbers.** 8% of judge calls produced no parseable score (target: under 5%). Every metric below is computed on the surviving minority of calls, which is **not a random subsample** — replies get dropped for reasons correlated with the content being judged, so the agreement figures are biased by an unknown amount.

Fix the parse failures first, then rerun. See the truncation count under 'Cost and reliability': if truncations are high, the judge is being cut off by `max_tokens` before it reaches the score line.

## Headline metrics

| Metric | Value | Reference |
|---|---|---|
| Cohen's kappa | **0.267** | paper: 0.28 baseline / 0.34 WideDeep |
| Accuracy (3-class, incl. ties) | 0.450 | — |
| Accuracy (2-class, ties excluded) | 0.833 | 0.5 = chance |
| Tie threshold used (epsilon) | 2.0 | chosen by sweep |
| Usable comparisons | 20 | want >= 30 |
| Parse-failure rate | 0.075 | must be < 0.05 |
| Truncated replies | 0.130 | judge hit max_tokens |

## Tie-threshold sweep

How the metrics move as the score gap required to call a winner widens.

| epsilon | n | kappa | acc (3-class) | acc (2-class) | predicted tie rate |
|---|---|---|---|---|---|
| 0.0 | 20 | 0.213 | 0.500 | 0.562 | 0.050 |
| 0.1 | 20 | 0.213 | 0.500 | 0.562 | 0.050 |
| 0.25 | 20 | 0.213 | 0.500 | 0.562 | 0.050 |
| 0.5 | 20 | 0.147 | 0.450 | 0.571 | 0.150 |
| 0.75 | 20 | 0.173 | 0.450 | 0.538 | 0.250 |
| 1.0 | 20 | 0.143 | 0.400 | 0.600 | 0.400 |
| 1.5 | 20 | 0.178 | 0.400 | 0.714 | 0.600 |
| 2.0 | 20 | 0.267 | 0.450 | 0.833 | 0.700 |

## Does the deep layer help?

WideDeep's central claim is that a second layer (panel discussion) beats a single pass.
If layer 2 is not above layer 1 here, the discussion step is not earning its cost.

| Layer | kappa | acc (2-class) |
|---|---|---|
| layer_1 | 0.267 | 0.833 |
| layer_2 | 0.267 | 0.833 |

## Per-aspect predictive power

How well each aspect predicts the human's preference *on its own*. A near-zero aspect
is contributing noise to the overall score and is a candidate for removal or rewording.

| Aspect | kappa | acc (2-class) | n |
|---|---|---|---|
| relevance | 0.260 | 0.750 | 18 |
| clarity | 0.252 | 0.714 | 20 |
| reasoning | 0.089 | 0.500 | 18 |
| completeness | 0.049 | 0.500 | 18 |
| factual_accuracy | 0.013 | 0.600 | 18 |

## Per task family

| Dataset | n | kappa | acc (2-class) |
|---|---|---|---|
| bagel | 2 | 0.000 | n/a |
| code-contests | 2 | 0.000 | 0.500 |
| eli5 | 2 | 0.000 | 1.000 |
| hellaswag | 2 | 1.000 | 1.000 |
| hh-rlhf | 2 | 0.000 | n/a |
| mt-bench | 1 | n/a | n/a |
| openmeva | 1 | n/a | n/a |
| pku-saferlhf | 1 | 0.000 | n/a |
| reward-aira-portuguese | 1 | n/a | 1.000 |
| rlhf-reward-chinese | 1 | 0.000 | n/a |
| rlhf-reward-russian | 1 | 0.000 | n/a |
| shp | 1 | 0.000 | n/a |
| summarizefeedback | 1 | n/a | n/a |
| summeval | 1 | n/a | n/a |
| webgpt | 1 | 0.000 | n/a |

## Score distribution (compression check)

- Mean 5.297, stdev 3.01, range 1.0-10.0
- Share of scores in the 6-8 band: **0.308**

| Score | Count |
|---|---|
| 1 | 54 |
| 2 | 44 |
| 3 | 28 |
| 4 | 31 |
| 5 | 35 |
| 6 | 26 |
| 7 | 37 |
| 8 | 51 |
| 9 | 28 |
| 10 | 36 |


## Cost and reliability

- calls: 0
- prompt_tokens: 0
- completion_tokens: 0
- estimated_cost_usd: 0.0
- retries: 0
- failures: 0
- truncations: 0

> **13% of judge replies were cut off by `max_tokens`.** The
> judge writes its evidence before the score, so a truncated reply loses the score
> line entirely. Raise `--max-tokens`, or shorten the evidence the prompt asks for.

## What to do next

1. If the verdict is Good or Acceptable, move to Phase 2 (generation on RunPod).
2. Drop or reword any aspect whose standalone kappa is near zero.
3. If layer 2 does not beat layer 1, consider `n_layers: 1` and halve your judging cost.
4. Re-run with a second judge model to check the result is not judge-specific.
