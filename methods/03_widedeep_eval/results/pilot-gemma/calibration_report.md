# Judge calibration report — `pilot-gemma`

Judge model: `gemma4:e4b`  
Samples: 20 requested, 20 fully judged

## Verdict

**INCONCLUSIVE — sample too small.** Only 20 usable comparisons (want at least 30, ideally 150+). Kappa on this few samples has a confidence interval wide enough to span most of its range, so the value below is not evidence of anything either way. Rerun with a larger `--limit`.

## Headline metrics

| Metric | Value | Reference |
|---|---|---|
| Cohen's kappa | **0.380** | paper: 0.28 baseline / 0.34 WideDeep |
| Accuracy (3-class, incl. ties) | 0.600 | — |
| Accuracy (2-class, ties excluded) | 0.769 | 0.5 = chance |
| Tie threshold used (epsilon) | 0.25 | tie-rate matched, not kappa-maximising |
| Human tie rate in this sample | 0.200 | epsilon matched to this |
| (sweep max kappa, optimistic) | 0.440 at eps=0.0 | upper bound only — see below |
| Usable comparisons | 20 | want >= 30 |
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
| 0.0 | 20 | 0.440 | 0.650 | 0.733 | 0.150 |
| 0.1 | 20 | 0.440 | 0.650 | 0.733 | 0.150 |
| 0.25 | 20 | 0.380 | 0.600 | 0.769 | 0.250 |
| 0.5 | 20 | 0.248 | 0.500 | 0.727 | 0.350 |
| 0.75 | 20 | 0.254 | 0.500 | 0.800 | 0.400 |
| 1.0 | 20 | 0.254 | 0.500 | 0.800 | 0.400 |
| 1.5 | 20 | 0.185 | 0.450 | 0.778 | 0.450 |
| 2.0 | 20 | 0.085 | 0.350 | 0.833 | 0.600 |

## Does the deep layer help?

WideDeep's central claim is that a second layer (panel discussion) beats a single pass.
If layer 2 is not above layer 1 here, the discussion step is not earning its cost.

| Layer | kappa | acc (2-class) |
|---|---|---|
| layer_1 | 0.248 | 0.727 |
| layer_2 | 0.380 | 0.769 |

## Per-aspect predictive power

How well each aspect predicts the human's preference *on its own*. A near-zero aspect
is contributing noise to the overall score and is a candidate for removal or rewording.

| Aspect | kappa | acc (2-class) | n |
|---|---|---|---|
| clarity | 0.516 | 0.750 | 20 |
| relevance | 0.453 | 0.769 | 20 |
| reasoning | 0.291 | 0.692 | 20 |
| completeness | 0.194 | 0.692 | 20 |
| factual_accuracy | 0.071 | 0.625 | 20 |

## Per task family

| Dataset | n | kappa | acc (2-class) |
|---|---|---|---|
| bagel | 2 | 0.000 | n/a |
| code-contests | 2 | 0.000 | 0.500 |
| eli5 | 2 | 0.000 | 0.500 |
| hellaswag | 2 | 1.000 | 1.000 |
| hh-rlhf | 2 | n/a | 1.000 |
| mt-bench | 1 | 0.000 | n/a |
| openmeva | 1 | 0.000 | n/a |
| pku-saferlhf | 1 | 0.000 | n/a |
| reward-aira-portuguese | 1 | n/a | 1.000 |
| rlhf-reward-chinese | 1 | n/a | 1.000 |
| rlhf-reward-russian | 1 | n/a | 1.000 |
| shp | 1 | 0.000 | 0.000 |
| summarizefeedback | 1 | n/a | n/a |
| summeval | 1 | n/a | n/a |
| webgpt | 1 | n/a | 1.000 |

## Score distribution (compression check)

- Mean 5.485, stdev 3.027, range 1.0-10.0
- Share of scores in the 6-8 band: **0.29**

| Score | Count |
|---|---|
| 1 | 41 |
| 2 | 54 |
| 3 | 46 |
| 4 | 26 |
| 5 | 31 |
| 6 | 42 |
| 7 | 13 |
| 8 | 61 |
| 9 | 43 |
| 10 | 43 |


## Cost and reliability

- calls: 400
- prompt_tokens: 284129
- completion_tokens: 20412
- estimated_cost_usd: 0.0
- retries: 0
- failures: 0
- truncations: 0

## What to do next

1. If the verdict is Good or Acceptable, move to Phase 2 (generation on RunPod).
2. Drop or reword any aspect whose standalone kappa is near zero.
3. If layer 2 does not beat layer 1, consider `n_layers: 1` and halve your judging cost.
4. Re-run with a second judge model to check the result is not judge-specific.
