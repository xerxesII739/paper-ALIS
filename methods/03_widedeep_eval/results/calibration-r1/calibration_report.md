# Judge calibration report — `calibration-r1`

Judge model: `deepseek-r1:7b`  
Samples: 150 requested, 150 fully judged

## Verdict

**Weak.** Better than chance, but well below the paper. Do not trust small gaps between models. Look at the score distribution below — compression is the usual culprit — and tighten the rubric anchors.

## Headline metrics

| Metric | Value | Reference |
|---|---|---|
| Cohen's kappa | **0.240** | paper: 0.28 baseline / 0.34 WideDeep |
| Accuracy (3-class, incl. ties) | 0.533 | — |
| Accuracy (2-class, ties excluded) | 0.706 | 0.5 = chance |
| Tie threshold used (epsilon) | 0.5 | tie-rate matched, not kappa-maximising |
| Human tie rate in this sample | 0.140 | epsilon matched to this |
| (sweep max kappa, optimistic) | 0.314 at eps=0.0 | upper bound only — see below |
| Usable comparisons | 150 | want >= 30 |
| Parse-failure rate | 0.002 | must be < 0.05 |
| Truncated replies | 0.008 | judge hit max_tokens |

## Tie-threshold sweep

How the metrics move as the score gap required to call a winner widens.

> **Do not quote the best row here as your result.** Picking the epsilon that
> maximises kappa, on the same data you then score, is circular — it reports an
> upper bound, not an estimate. The headline above instead fixes epsilon by matching
> the judge's tie rate to the humans', a criterion that never looks at agreement.

| epsilon | n | kappa | acc (3-class) | acc (2-class) | predicted tie rate |
|---|---|---|---|---|---|
| 0.0 | 150 | 0.314 | 0.600 | 0.710 | 0.047 |
| 0.1 | 150 | 0.314 | 0.600 | 0.710 | 0.047 |
| 0.25 | 150 | 0.274 | 0.567 | 0.709 | 0.093 |
| 0.5 | 150 | 0.240 | 0.533 | 0.706 | 0.153 |
| 0.75 | 150 | 0.261 | 0.533 | 0.702 | 0.213 |
| 1.0 | 150 | 0.259 | 0.493 | 0.735 | 0.393 |
| 1.5 | 150 | 0.187 | 0.420 | 0.710 | 0.493 |
| 2.0 | 150 | 0.173 | 0.373 | 0.760 | 0.647 |

## Does the deep layer help?

WideDeep's central claim is that a second layer (panel discussion) beats a single pass.
If layer 2 is not above layer 1 here, the discussion step is not earning its cost.

| Layer | kappa | acc (2-class) |
|---|---|---|
| layer_1 | 0.279 | 0.742 |
| layer_2 | 0.240 | 0.706 |

## Per-aspect predictive power

How well each aspect predicts the human's preference *on its own*. A near-zero aspect
is contributing noise to the overall score and is a candidate for removal or rewording.

| Aspect | kappa | acc (2-class) | n |
|---|---|---|---|
| relevance | 0.237 | 0.660 | 150 |
| factual_accuracy | 0.219 | 0.632 | 149 |
| clarity | 0.211 | 0.673 | 149 |
| reasoning | 0.207 | 0.673 | 149 |
| completeness | 0.122 | 0.653 | 147 |

## Per task family

| Dataset | n | kappa | acc (2-class) |
|---|---|---|---|
| bagel | 10 | 0.333 | 0.750 |
| code-contests | 10 | 0.143 | 0.667 |
| eli5 | 10 | 0.000 | 0.667 |
| hellaswag | 10 | 0.623 | 0.889 |
| hh-rlhf | 10 | -0.400 | 0.300 |
| mt-bench | 10 | 0.296 | 1.000 |
| openmeva | 10 | 0.265 | 0.833 |
| pku-saferlhf | 10 | -0.071 | 0.500 |
| reward-aira-portuguese | 10 | 1.000 | 1.000 |
| rlhf-reward-chinese | 10 | 0.444 | 0.778 |
| rlhf-reward-russian | 10 | 0.259 | 0.750 |
| shp | 10 | 0.167 | 0.625 |
| summarizefeedback | 10 | 0.420 | 0.800 |
| summeval | 10 | 0.091 | 0.800 |
| webgpt | 10 | -0.364 | 0.250 |

## Score distribution (compression check)

- Mean 4.977, stdev 2.57, range 1.0-10.0
- Share of scores in the 6-8 band: **0.323**

| Score | Count |
|---|---|
| 1 | 334 |
| 2 | 298 |
| 3 | 449 |
| 4 | 79 |
| 5 | 652 |
| 6 | 201 |
| 7 | 337 |
| 8 | 428 |
| 9 | 102 |
| 10 | 114 |


## Cost and reliability

- calls: 3033
- prompt_tokens: 2019575
- completion_tokens: 1309594
- estimated_cost_usd: 0.0
- retries: 0
- failures: 0
- truncations: 36

## What to do next

1. If the verdict is Good or Acceptable, move to Phase 2 (generation on RunPod).
2. Drop or reword any aspect whose standalone kappa is near zero.
3. If layer 2 does not beat layer 1, consider `n_layers: 1` and halve your judging cost.
4. Re-run with a second judge model to check the result is not judge-specific.
