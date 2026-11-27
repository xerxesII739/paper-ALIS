# Judge calibration report — `pilot5`

Judge model: `deepseek-v4-flash`  
Samples: 20 requested, 20 fully judged

## Verdict

**INVALID — do not interpret these numbers.** 5% of judge calls produced no parseable score (target: under 5%). Every metric below is computed on the surviving minority of calls, which is **not a random subsample** — replies get dropped for reasons correlated with the content being judged, so the agreement figures are biased by an unknown amount.

Fix the parse failures first, then rerun. See the truncation count under 'Cost and reliability': if truncations are high, the judge is being cut off by `max_tokens` before it reaches the score line.

## Headline metrics

| Metric | Value | Reference |
|---|---|---|
| Cohen's kappa | **0.421** | paper: 0.28 baseline / 0.34 WideDeep |
| Accuracy (3-class, incl. ties) | 0.650 | — |
| Accuracy (2-class, ties excluded) | 0.750 | 0.5 = chance |
| Tie threshold used (epsilon) | 0.0 | chosen by sweep |
| Usable comparisons | 20 | want >= 30 |
| Parse-failure rate | 0.052 | must be < 0.05 |
| Truncated replies | 0.072 | judge hit max_tokens |

## Tie-threshold sweep

How the metrics move as the score gap required to call a winner widens.

| epsilon | n | kappa | acc (3-class) | acc (2-class) | predicted tie rate |
|---|---|---|---|---|---|
| 0.0 | 20 | 0.421 | 0.650 | 0.750 | 0.050 |
| 0.1 | 20 | 0.421 | 0.650 | 0.750 | 0.050 |
| 0.25 | 20 | 0.355 | 0.600 | 0.733 | 0.100 |
| 0.5 | 20 | 0.302 | 0.550 | 0.833 | 0.250 |
| 0.75 | 20 | 0.385 | 0.600 | 0.833 | 0.300 |
| 1.0 | 20 | 0.323 | 0.550 | 0.818 | 0.350 |
| 1.5 | 20 | 0.065 | 0.350 | 0.714 | 0.550 |
| 2.0 | 20 | 0.122 | 0.350 | 0.800 | 0.700 |

## Does the deep layer help?

WideDeep's central claim is that a second layer (panel discussion) beats a single pass.
If layer 2 is not above layer 1 here, the discussion step is not earning its cost.

| Layer | kappa | acc (2-class) |
|---|---|---|
| layer_1 | 0.206 | 0.714 |
| layer_2 | 0.421 | 0.750 |

## Per-aspect predictive power

How well each aspect predicts the human's preference *on its own*. A near-zero aspect
is contributing noise to the overall score and is a candidate for removal or rewording.

| Aspect | kappa | acc (2-class) | n |
|---|---|---|---|
| relevance | 0.465 | 0.833 | 18 |
| completeness | 0.446 | 0.818 | 19 |
| factual_accuracy | 0.425 | 0.667 | 18 |
| clarity | 0.134 | 0.600 | 20 |
| reasoning | 0.057 | 0.545 | 18 |

## Per task family

| Dataset | n | kappa | acc (2-class) |
|---|---|---|---|
| bagel | 2 | n/a | 1.000 |
| code-contests | 2 | 1.000 | 1.000 |
| eli5 | 2 | 0.000 | 0.500 |
| hellaswag | 2 | 1.000 | 1.000 |
| hh-rlhf | 2 | n/a | 1.000 |
| mt-bench | 1 | 0.000 | n/a |
| openmeva | 1 | 0.000 | n/a |
| pku-saferlhf | 1 | 0.000 | 0.000 |
| reward-aira-portuguese | 1 | n/a | 1.000 |
| rlhf-reward-chinese | 1 | n/a | 1.000 |
| rlhf-reward-russian | 1 | 0.000 | 0.000 |
| shp | 1 | n/a | 1.000 |
| summarizefeedback | 1 | n/a | n/a |
| summeval | 1 | 0.000 | n/a |
| webgpt | 1 | 0.000 | 0.000 |

## Score distribution (compression check)

- Mean 5.232, stdev 3.038, range 1.0-10.0
- Share of scores in the 6-8 band: **0.301**

| Score | Count |
|---|---|
| 1 | 57 |
| 2 | 44 |
| 3 | 38 |
| 4 | 30 |
| 5 | 30 |
| 6 | 29 |
| 7 | 31 |
| 8 | 54 |
| 9 | 29 |
| 10 | 37 |


## Cost and reliability

- calls: 454
- prompt_tokens: 378379
- completion_tokens: 288226
- estimated_cost_usd: 0.2735
- retries: 0
- failures: 0
- truncations: 75

> **7% of judge replies were cut off by `max_tokens`.** The
> judge writes its evidence before the score, so a truncated reply loses the score
> line entirely. Raise `--max-tokens`, or shorten the evidence the prompt asks for.

## What to do next

1. If the verdict is Good or Acceptable, move to Phase 2 (generation on RunPod).
2. Drop or reword any aspect whose standalone kappa is near zero.
3. If layer 2 does not beat layer 1, consider `n_layers: 1` and halve your judging cost.
4. Re-run with a second judge model to check the result is not judge-specific.
