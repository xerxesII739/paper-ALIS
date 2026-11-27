# Judge calibration report — `calibration-claude`

Judge model: `claude-sonnet-5`  
Samples: 150 requested, 150 fully judged

## Verdict

**INVALID — do not interpret these numbers.** 68% of judge calls produced no parseable score (target: under 5%). Every metric below is computed on the surviving minority of calls, which is **not a random subsample** — replies get dropped for reasons correlated with the content being judged, so the agreement figures are biased by an unknown amount.

Fix the parse failures first, then rerun. See the truncation count under 'Cost and reliability': if truncations are high, the judge is being cut off by `max_tokens` before it reaches the score line.

## Headline metrics

| Metric | Value | Reference |
|---|---|---|
| Cohen's kappa | **0.454** | paper: 0.28 baseline / 0.34 WideDeep |
| Accuracy (3-class, incl. ties) | 0.660 | — |
| Accuracy (2-class, ties excluded) | 0.757 | 0.5 = chance |
| Tie threshold used (epsilon) | 0.25 | chosen by sweep |
| Usable comparisons | 47 | want >= 30 |
| Parse-failure rate | 0.683 | must be < 0.05 |
| Truncated replies | 0.010 | judge hit max_tokens |

## Tie-threshold sweep

How the metrics move as the score gap required to call a winner widens.

| epsilon | n | kappa | acc (3-class) | acc (2-class) | predicted tie rate |
|---|---|---|---|---|---|
| 0.0 | 47 | 0.403 | 0.638 | 0.763 | 0.021 |
| 0.1 | 47 | 0.374 | 0.617 | 0.757 | 0.043 |
| 0.25 | 47 | 0.454 | 0.660 | 0.757 | 0.085 |
| 0.5 | 47 | 0.414 | 0.617 | 0.750 | 0.234 |
| 0.75 | 47 | 0.420 | 0.617 | 0.800 | 0.277 |
| 1.0 | 47 | 0.361 | 0.553 | 0.909 | 0.468 |
| 1.5 | 47 | 0.339 | 0.532 | 0.950 | 0.511 |
| 2.0 | 47 | 0.337 | 0.511 | 1.000 | 0.638 |

## Does the deep layer help?

WideDeep's central claim is that a second layer (panel discussion) beats a single pass.
If layer 2 is not above layer 1 here, the discussion step is not earning its cost.

| Layer | kappa | acc (2-class) |
|---|---|---|
| layer_1 | 0.284 | 0.692 |
| layer_2 | 0.454 | 0.757 |

## Per-aspect predictive power

How well each aspect predicts the human's preference *on its own*. A near-zero aspect
is contributing noise to the overall score and is a candidate for removal or rewording.

| Aspect | kappa | acc (2-class) | n |
|---|---|---|---|
| factual_accuracy | 0.502 | 0.879 | 45 |
| relevance | 0.452 | 0.853 | 47 |
| completeness | 0.326 | 0.786 | 47 |
| clarity | 0.244 | 0.741 | 46 |
| reasoning | 0.233 | 0.700 | 45 |

## Per task family

| Dataset | n | kappa | acc (2-class) |
|---|---|---|---|
| bagel | 4 | 0.200 | 0.500 |
| hellaswag | 4 | 1.000 | 1.000 |
| code-contests | 3 | 0.400 | 1.000 |
| eli5 | 3 | 0.400 | 0.667 |
| hh-rlhf | 3 | 1.000 | 1.000 |
| mt-bench | 3 | 0.250 | 1.000 |
| openmeva | 3 | 1.000 | 1.000 |
| pku-saferlhf | 3 | 0.000 | 0.333 |
| reward-aira-portuguese | 3 | 1.000 | 1.000 |
| rlhf-reward-chinese | 3 | 0.000 | 0.667 |
| rlhf-reward-russian | 3 | -0.500 | 0.333 |
| shp | 3 | 0.400 | 0.667 |
| summarizefeedback | 3 | 0.000 | n/a |
| summeval | 3 | 0.500 | 1.000 |
| webgpt | 3 | 1.000 | 1.000 |

## Score distribution (compression check)

- Mean 4.27, stdev 2.438, range 1.0-10.0
- Share of scores in the 6-8 band: **0.28**

| Score | Count |
|---|---|
| 1 | 144 |
| 2 | 145 |
| 3 | 131 |
| 4 | 114 |
| 5 | 109 |
| 6 | 102 |
| 7 | 71 |
| 8 | 93 |
| 9 | 40 |
| 10 | 2 |


## Cost and reliability

- calls: 1011
- prompt_tokens: 1157233
- completion_tokens: 219296
- estimated_cost_usd: 0.0
- retries: 0
- failures: 2037
- truncations: 60
