# Judge calibration report — `calibration-luna`

Judge model: `gpt-5.6-luna`  
Samples: 150 requested, 150 fully judged

## Verdict

**Good.** Agreement is at or above the level the WideDeep paper reported on LLMEval² (0.34). The pointwise adaptation is holding up; proceed to Phase 2.

## Headline metrics

| Metric | Value | Reference |
|---|---|---|
| Cohen's kappa | **0.540** | paper: 0.28 baseline / 0.34 WideDeep |
| Accuracy (3-class, incl. ties) | 0.720 | — |
| Accuracy (2-class, ties excluded) | 0.839 | 0.5 = chance |
| Tie threshold used (epsilon) | 0.25 | tie-rate matched, not kappa-maximising |
| Human tie rate in this sample | 0.140 | epsilon matched to this |
| (sweep max kappa, optimistic) | 0.544 at eps=0.5 | upper bound only — see below |
| Usable comparisons | 150 | want >= 30 |
| Parse-failure rate | 0.000 | must be < 0.05 |
| Truncated replies | 0.000 | judge hit max_tokens |

## Tie-threshold sweep

How the metrics move as the score gap required to call a winner widens.

> **Do not quote the best row here as your result.** Picking the epsilon that
> maximises kappa, on the same data you then score, is circular — it reports an
> upper bound, not an estimate. The headline above instead fixes epsilon by matching
> the judge's tie rate to the humans', a criterion that never looks at agreement.

| epsilon | n | kappa | acc (3-class) | acc (2-class) | predicted tie rate |
|---|---|---|---|---|---|
| 0.0 | 150 | 0.525 | 0.720 | 0.831 | 0.067 |
| 0.1 | 150 | 0.525 | 0.720 | 0.831 | 0.067 |
| 0.25 | 150 | 0.540 | 0.720 | 0.839 | 0.133 |
| 0.5 | 150 | 0.544 | 0.707 | 0.876 | 0.253 |
| 0.75 | 150 | 0.471 | 0.647 | 0.882 | 0.340 |
| 1.0 | 150 | 0.439 | 0.607 | 0.924 | 0.453 |
| 1.5 | 150 | 0.389 | 0.553 | 0.955 | 0.553 |
| 2.0 | 150 | 0.325 | 0.493 | 0.964 | 0.620 |

## Does the deep layer help?

WideDeep's central claim is that a second layer (panel discussion) beats a single pass.
If layer 2 is not above layer 1 here, the discussion step is not earning its cost.

| Layer | kappa | acc (2-class) |
|---|---|---|
| layer_1 | 0.477 | 0.866 |
| layer_2 | 0.540 | 0.839 |

## Per-aspect predictive power

How well each aspect predicts the human's preference *on its own*. A near-zero aspect
is contributing noise to the overall score and is a candidate for removal or rewording.

| Aspect | kappa | acc (2-class) | n |
|---|---|---|---|
| relevance | 0.428 | 0.865 | 150 |
| reasoning | 0.422 | 0.802 | 150 |
| completeness | 0.388 | 0.853 | 150 |
| factual_accuracy | 0.339 | 0.741 | 150 |
| clarity | 0.260 | 0.670 | 150 |

## Per task family

| Dataset | n | kappa | acc (2-class) |
|---|---|---|---|
| bagel | 10 | 0.286 | 0.833 |
| code-contests | 10 | 0.600 | 0.800 |
| eli5 | 10 | -0.250 | 0.600 |
| hellaswag | 10 | 1.000 | 1.000 |
| hh-rlhf | 10 | 0.545 | 0.800 |
| mt-bench | 10 | 0.459 | 1.000 |
| openmeva | 10 | 0.545 | 1.000 |
| pku-saferlhf | 10 | 0.286 | 0.750 |
| reward-aira-portuguese | 10 | 1.000 | 1.000 |
| rlhf-reward-chinese | 10 | 0.310 | 0.750 |
| rlhf-reward-russian | 10 | 0.348 | 0.700 |
| shp | 10 | 0.483 | 0.778 |
| summarizefeedback | 10 | 0.375 | 1.000 |
| summeval | 10 | 0.848 | 1.000 |
| webgpt | 10 | 0.552 | 0.833 |

## Score distribution (compression check)

- Mean 5.205, stdev 2.574, range 1.0-10.0
- Share of scores in the 6-8 band: **0.366**

| Score | Count |
|---|---|
| 1 | 295 |
| 2 | 268 |
| 3 | 301 |
| 4 | 367 |
| 5 | 356 |
| 6 | 407 |
| 7 | 296 |
| 8 | 395 |
| 9 | 192 |
| 10 | 123 |


## Cost and reliability

- calls: 3000
- prompt_tokens: 2002393
- completion_tokens: 477781
- estimated_cost_usd: 0.0
- retries: 7
- failures: 0
- truncations: 0

## What to do next

1. If the verdict is Good or Acceptable, move to Phase 2 (generation on RunPod).
2. Drop or reword any aspect whose standalone kappa is near zero.
3. If layer 2 does not beat layer 1, consider `n_layers: 1` and halve your judging cost.
4. Re-run with a second judge model to check the result is not judge-specific.
