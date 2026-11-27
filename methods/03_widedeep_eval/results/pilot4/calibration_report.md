# Judge calibration report — `pilot4`

Judge model: `deepseek-v4-flash`  
Samples: 20 requested, 20 fully judged

## Verdict

**INVALID — do not interpret these numbers.** 8% of judge calls produced no parseable score (target: under 5%). Every metric below is computed on the surviving minority of calls, which is **not a random subsample** — replies get dropped for reasons correlated with the content being judged, so the agreement figures are biased by an unknown amount.

Fix the parse failures first, then rerun. See the truncation count under 'Cost and reliability': if truncations are high, the judge is being cut off by `max_tokens` before it reaches the score line.

## Headline metrics

| Metric | Value | Reference |
|---|---|---|
| Cohen's kappa | **0.385** | paper: 0.28 baseline / 0.34 WideDeep |
| Accuracy (3-class, incl. ties) | 0.600 | — |
| Accuracy (2-class, ties excluded) | 0.714 | 0.5 = chance |
| Tie threshold used (epsilon) | 0.75 | chosen by sweep |
| Usable comparisons | 20 | want >= 30 |
| Parse-failure rate | 0.077 | must be < 0.05 |
| Truncated replies | 0.125 | judge hit max_tokens |

## Tie-threshold sweep

How the metrics move as the score gap required to call a winner widens.

| epsilon | n | kappa | acc (3-class) | acc (2-class) | predicted tie rate |
|---|---|---|---|---|---|
| 0.0 | 20 | 0.350 | 0.600 | 0.688 | 0.050 |
| 0.1 | 20 | 0.350 | 0.600 | 0.688 | 0.050 |
| 0.25 | 20 | 0.350 | 0.600 | 0.688 | 0.050 |
| 0.5 | 20 | 0.291 | 0.550 | 0.714 | 0.150 |
| 0.75 | 20 | 0.385 | 0.600 | 0.714 | 0.200 |
| 1.0 | 20 | 0.259 | 0.500 | 0.727 | 0.350 |
| 1.5 | 20 | 0.357 | 0.550 | 0.889 | 0.500 |
| 2.0 | 20 | 0.257 | 0.450 | 0.833 | 0.700 |

## Does the deep layer help?

WideDeep's central claim is that a second layer (panel discussion) beats a single pass.
If layer 2 is not above layer 1 here, the discussion step is not earning its cost.

| Layer | kappa | acc (2-class) |
|---|---|---|
| layer_1 | 0.380 | 0.667 |
| layer_2 | 0.385 | 0.714 |

## Per-aspect predictive power

How well each aspect predicts the human's preference *on its own*. A near-zero aspect
is contributing noise to the overall score and is a candidate for removal or rewording.

| Aspect | kappa | acc (2-class) | n |
|---|---|---|---|
| clarity | 0.528 | 0.786 | 20 |
| completeness | 0.473 | 0.769 | 18 |
| factual_accuracy | 0.419 | 0.800 | 18 |
| relevance | 0.417 | 0.727 | 18 |
| reasoning | 0.210 | 0.667 | 18 |

## Per task family

| Dataset | n | kappa | acc (2-class) |
|---|---|---|---|
| bagel | 2 | 0.000 | 0.000 |
| code-contests | 2 | 0.333 | 1.000 |
| eli5 | 2 | 0.000 | 0.500 |
| hellaswag | 2 | 1.000 | 1.000 |
| hh-rlhf | 2 | n/a | 1.000 |
| mt-bench | 1 | 0.000 | n/a |
| openmeva | 1 | n/a | n/a |
| pku-saferlhf | 1 | 0.000 | 0.000 |
| reward-aira-portuguese | 1 | n/a | 1.000 |
| rlhf-reward-chinese | 1 | n/a | 1.000 |
| rlhf-reward-russian | 1 | 0.000 | 0.000 |
| shp | 1 | n/a | 1.000 |
| summarizefeedback | 1 | n/a | n/a |
| summeval | 1 | 0.000 | n/a |
| webgpt | 1 | n/a | 1.000 |

## Score distribution (compression check)

- Mean 5.22, stdev 2.955, range 1.0-10.0
- Share of scores in the 6-8 band: **0.352**

| Score | Count |
|---|---|
| 1 | 53 |
| 2 | 45 |
| 3 | 35 |
| 4 | 32 |
| 5 | 22 |
| 6 | 26 |
| 7 | 41 |
| 8 | 63 |
| 9 | 27 |
| 10 | 25 |


## Cost and reliability

- calls: 0
- prompt_tokens: 0
- completion_tokens: 0
- estimated_cost_usd: 0.0
- retries: 0
- failures: 0
- truncations: 0

> **12% of judge replies were cut off by `max_tokens`.** The
> judge writes its evidence before the score, so a truncated reply loses the score
> line entirely. Raise `--max-tokens`, or shorten the evidence the prompt asks for.

## What to do next

1. If the verdict is Good or Acceptable, move to Phase 2 (generation on RunPod).
2. Drop or reword any aspect whose standalone kappa is near zero.
3. If layer 2 does not beat layer 1, consider `n_layers: 1` and halve your judging cost.
4. Re-run with a second judge model to check the result is not judge-specific.
