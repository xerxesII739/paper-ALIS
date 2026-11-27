# Judge calibration report — `calibration-qwen`

Judge model: `qwen3.5:4b`  
Samples: 150 requested, 150 fully judged

## Verdict

**Good.** Agreement is at or above the level the WideDeep paper reported on LLMEval² (0.34). The pointwise adaptation is holding up; proceed to Phase 2.

## Headline metrics

| Metric | Value | Reference |
|---|---|---|
| Cohen's kappa | **0.378** | paper: 0.28 baseline / 0.34 WideDeep |
| Accuracy (3-class, incl. ties) | 0.627 | — |
| Accuracy (2-class, ties excluded) | 0.816 | 0.5 = chance |
| Tie threshold used (epsilon) | 0.25 | tie-rate matched, not kappa-maximising |
| Human tie rate in this sample | 0.140 | epsilon matched to this |
| (sweep max kappa, optimistic) | 0.420 at eps=0.0 | upper bound only — see below |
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
| 0.0 | 150 | 0.420 | 0.667 | 0.794 | 0.020 |
| 0.1 | 150 | 0.420 | 0.667 | 0.794 | 0.020 |
| 0.25 | 150 | 0.378 | 0.627 | 0.816 | 0.107 |
| 0.5 | 150 | 0.405 | 0.627 | 0.838 | 0.200 |
| 0.75 | 150 | 0.395 | 0.607 | 0.874 | 0.280 |
| 1.0 | 150 | 0.401 | 0.587 | 0.914 | 0.413 |
| 1.5 | 150 | 0.332 | 0.513 | 0.968 | 0.547 |
| 2.0 | 150 | 0.319 | 0.493 | 0.982 | 0.600 |

## Does the deep layer help?

WideDeep's central claim is that a second layer (panel discussion) beats a single pass.
If layer 2 is not above layer 1 here, the discussion step is not earning its cost.

| Layer | kappa | acc (2-class) |
|---|---|---|
| layer_1 | 0.394 | 0.826 |
| layer_2 | 0.378 | 0.816 |

## Per-aspect predictive power

How well each aspect predicts the human's preference *on its own*. A near-zero aspect
is contributing noise to the overall score and is a candidate for removal or rewording.

| Aspect | kappa | acc (2-class) | n |
|---|---|---|---|
| clarity | 0.421 | 0.837 | 150 |
| relevance | 0.381 | 0.824 | 150 |
| reasoning | 0.357 | 0.808 | 150 |
| factual_accuracy | 0.303 | 0.798 | 150 |
| completeness | 0.292 | 0.831 | 150 |

## Per task family

| Dataset | n | kappa | acc (2-class) |
|---|---|---|---|
| bagel | 10 | 0.091 | 0.556 |
| code-contests | 10 | 0.286 | 0.750 |
| eli5 | 10 | 0.167 | 0.750 |
| hellaswag | 10 | 0.796 | 1.000 |
| hh-rlhf | 10 | 0.737 | 0.900 |
| mt-bench | 10 | 0.250 | 1.000 |
| openmeva | 10 | 0.118 | 0.800 |
| pku-saferlhf | 10 | 0.074 | 0.556 |
| reward-aira-portuguese | 10 | 1.000 | 1.000 |
| rlhf-reward-chinese | 10 | 0.394 | 0.857 |
| rlhf-reward-russian | 10 | 0.464 | 0.875 |
| shp | 10 | 0.483 | 0.778 |
| summarizefeedback | 10 | 0.189 | 0.667 |
| summeval | 10 | 0.559 | 1.000 |
| webgpt | 10 | 0.254 | 0.833 |

## Score distribution (compression check)

- Mean 3.755, stdev 2.521, range 1.0-10.0
- Share of scores in the 6-8 band: **0.135**

| Score | Count |
|---|---|
| 1 | 538 |
| 2 | 630 |
| 3 | 721 |
| 4 | 118 |
| 5 | 345 |
| 6 | 118 |
| 7 | 156 |
| 8 | 130 |
| 9 | 174 |
| 10 | 70 |


## Cost and reliability

- calls: 3000
- prompt_tokens: 2167156
- completion_tokens: 192069
- estimated_cost_usd: 0.0
- retries: 0
- failures: 0
- truncations: 0

## What to do next

1. If the verdict is Good or Acceptable, move to Phase 2 (generation on RunPod).
2. Drop or reword any aspect whose standalone kappa is near zero.
3. If layer 2 does not beat layer 1, consider `n_layers: 1` and halve your judging cost.
4. Re-run with a second judge model to check the result is not judge-specific.
