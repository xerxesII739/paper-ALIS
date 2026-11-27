# Judge calibration report — `calibration-sonnet`

Judge model: `claude-sonnet-5-5`  
Samples: 150 requested, 150 fully judged

## Verdict

**Good.** Agreement is at or above the level the WideDeep paper reported on LLMEval² (0.34). The pointwise adaptation is holding up; proceed to Phase 2.

## Headline metrics

| Metric | Value | Reference |
|---|---|---|
| Cohen's kappa | **0.397** | paper: 0.28 baseline / 0.34 WideDeep |
| Accuracy (3-class, incl. ties) | 0.640 | — |
| Accuracy (2-class, ties excluded) | 0.803 | 0.5 = chance |
| Tie threshold used (epsilon) | 0.0 | tie-rate matched, not kappa-maximising |
| Human tie rate in this sample | 0.140 | epsilon matched to this |
| (sweep max kappa, optimistic) | 0.457 at eps=0.25 | upper bound only — see below |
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
| 0.0 | 150 | 0.397 | 0.640 | 0.803 | 0.093 |
| 0.1 | 150 | 0.397 | 0.640 | 0.803 | 0.093 |
| 0.25 | 150 | 0.457 | 0.660 | 0.860 | 0.193 |
| 0.5 | 150 | 0.434 | 0.633 | 0.878 | 0.267 |
| 0.75 | 150 | 0.407 | 0.600 | 0.919 | 0.360 |
| 1.0 | 150 | 0.375 | 0.560 | 0.946 | 0.460 |
| 1.5 | 150 | 0.384 | 0.553 | 0.941 | 0.533 |
| 2.0 | 150 | 0.305 | 0.473 | 0.981 | 0.647 |

## Does the deep layer help?

WideDeep's central claim is that a second layer (panel discussion) beats a single pass.
If layer 2 is not above layer 1 here, the discussion step is not earning its cost.

| Layer | kappa | acc (2-class) |
|---|---|---|
| layer_1 | 0.405 | 0.816 |
| layer_2 | 0.397 | 0.803 |

## Per-aspect predictive power

How well each aspect predicts the human's preference *on its own*. A near-zero aspect
is contributing noise to the overall score and is a candidate for removal or rewording.

| Aspect | kappa | acc (2-class) | n |
|---|---|---|---|
| relevance | 0.394 | 0.879 | 150 |
| reasoning | 0.387 | 0.830 | 150 |
| factual_accuracy | 0.381 | 0.771 | 150 |
| clarity | 0.348 | 0.762 | 150 |
| completeness | 0.330 | 0.871 | 150 |

## Per task family

| Dataset | n | kappa | acc (2-class) |
|---|---|---|---|
| bagel | 10 | 0.400 | 0.700 |
| code-contests | 10 | 0.524 | 0.800 |
| eli5 | 10 | -0.154 | 0.444 |
| hellaswag | 10 | 1.000 | 1.000 |
| hh-rlhf | 10 | 0.286 | 0.857 |
| mt-bench | 10 | 0.250 | 1.000 |
| openmeva | 10 | 0.219 | 1.000 |
| pku-saferlhf | 10 | 0.259 | 0.667 |
| reward-aira-portuguese | 10 | 1.000 | 1.000 |
| rlhf-reward-chinese | 10 | 0.167 | 0.625 |
| rlhf-reward-russian | 10 | 0.423 | 0.778 |
| shp | 10 | 0.333 | 0.750 |
| summarizefeedback | 10 | 0.559 | 0.833 |
| summeval | 10 | 0.394 | 1.000 |
| webgpt | 10 | 0.254 | 0.833 |

## Score distribution (compression check)

- Mean 4.561, stdev 2.204, range 1.0-10.0
- Share of scores in the 6-8 band: **0.319**

| Score | Count |
|---|---|
| 1 | 241 |
| 2 | 401 |
| 3 | 462 |
| 4 | 380 |
| 5 | 453 |
| 6 | 416 |
| 7 | 315 |
| 8 | 227 |
| 9 | 99 |
| 10 | 6 |


## Cost and reliability

- calls: 3000
- prompt_tokens: 3406699
- completion_tokens: 477601
- estimated_cost_usd: 11.5894
- retries: 0
- failures: 0
- truncations: 0

## What to do next

1. If the verdict is Good or Acceptable, move to Phase 2 (generation on RunPod).
2. Drop or reword any aspect whose standalone kappa is near zero.
3. If layer 2 does not beat layer 1, consider `n_layers: 1` and halve your judging cost.
4. Re-run with a second judge model to check the result is not judge-specific.
