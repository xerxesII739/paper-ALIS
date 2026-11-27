# Judge calibration report — `calibration-gemma`

Judge model: `gemma4:e4b`  
Samples: 150 requested, 150 fully judged

## Verdict

**Good.** Agreement is at or above the level the WideDeep paper reported on LLMEval² (0.34). The pointwise adaptation is holding up; proceed to Phase 2.

## Headline metrics

| Metric | Value | Reference |
|---|---|---|
| Cohen's kappa | **0.493** | paper: 0.28 baseline / 0.34 WideDeep |
| Accuracy (3-class, incl. ties) | 0.693 | — |
| Accuracy (2-class, ties excluded) | 0.822 | 0.5 = chance |
| Tie threshold used (epsilon) | 0.25 | tie-rate matched, not kappa-maximising |
| Human tie rate in this sample | 0.140 | epsilon matched to this |
| (sweep max kappa, optimistic) | 0.493 at eps=0.25 | upper bound only — see below |
| Usable comparisons | 150 | want >= 30 |
| Parse-failure rate | 0.001 | must be < 0.05 |
| Truncated replies | 0.000 | judge hit max_tokens |

## Tie-threshold sweep

How the metrics move as the score gap required to call a winner widens.

> **Do not quote the best row here as your result.** Picking the epsilon that
> maximises kappa, on the same data you then score, is circular — it reports an
> upper bound, not an estimate. The headline above instead fixes epsilon by matching
> the judge's tie rate to the humans', a criterion that never looks at agreement.

| epsilon | n | kappa | acc (3-class) | acc (2-class) | predicted tie rate |
|---|---|---|---|---|---|
| 0.0 | 150 | 0.457 | 0.680 | 0.811 | 0.067 |
| 0.1 | 150 | 0.457 | 0.680 | 0.811 | 0.067 |
| 0.25 | 150 | 0.493 | 0.693 | 0.822 | 0.120 |
| 0.5 | 150 | 0.466 | 0.667 | 0.844 | 0.187 |
| 0.75 | 150 | 0.474 | 0.667 | 0.849 | 0.220 |
| 1.0 | 150 | 0.410 | 0.607 | 0.868 | 0.333 |
| 1.5 | 150 | 0.381 | 0.580 | 0.882 | 0.373 |
| 2.0 | 150 | 0.316 | 0.520 | 0.878 | 0.453 |

## Does the deep layer help?

WideDeep's central claim is that a second layer (panel discussion) beats a single pass.
If layer 2 is not above layer 1 here, the discussion step is not earning its cost.

| Layer | kappa | acc (2-class) |
|---|---|---|
| layer_1 | 0.436 | 0.821 |
| layer_2 | 0.493 | 0.822 |

## Per-aspect predictive power

How well each aspect predicts the human's preference *on its own*. A near-zero aspect
is contributing noise to the overall score and is a candidate for removal or rewording.

| Aspect | kappa | acc (2-class) | n |
|---|---|---|---|
| completeness | 0.426 | 0.785 | 150 |
| relevance | 0.425 | 0.798 | 150 |
| reasoning | 0.423 | 0.807 | 150 |
| clarity | 0.420 | 0.832 | 150 |
| factual_accuracy | 0.334 | 0.804 | 150 |

## Per task family

| Dataset | n | kappa | acc (2-class) |
|---|---|---|---|
| bagel | 10 | 0.385 | 0.857 |
| code-contests | 10 | 0.107 | 0.625 |
| eli5 | 10 | 0.375 | 0.875 |
| hellaswag | 10 | 0.643 | 1.000 |
| hh-rlhf | 10 | 0.423 | 0.778 |
| mt-bench | 10 | 0.351 | 1.000 |
| openmeva | 10 | 0.219 | 0.833 |
| pku-saferlhf | 10 | 0.091 | 0.600 |
| reward-aira-portuguese | 10 | 1.000 | 1.000 |
| rlhf-reward-chinese | 10 | 0.615 | 0.800 |
| rlhf-reward-russian | 10 | 0.545 | 0.800 |
| shp | 10 | 0.444 | 0.778 |
| summarizefeedback | 10 | 0.559 | 0.833 |
| summeval | 10 | 0.848 | 1.000 |
| webgpt | 10 | 0.403 | 0.714 |

## Score distribution (compression check)

- Mean 5.739, stdev 3.037, range 1.0-10.0
- Share of scores in the 6-8 band: **0.288**

| Score | Count |
|---|---|
| 1 | 287 |
| 2 | 348 |
| 3 | 316 |
| 4 | 247 |
| 5 | 179 |
| 6 | 253 |
| 7 | 149 |
| 8 | 460 |
| 9 | 430 |
| 10 | 327 |


## Cost and reliability

- calls: 2996
- prompt_tokens: 2083380
- completion_tokens: 152323
- estimated_cost_usd: 0.0
- retries: 24
- failures: 4
- truncations: 0

## What to do next

1. If the verdict is Good or Acceptable, move to Phase 2 (generation on RunPod).
2. Drop or reword any aspect whose standalone kappa is near zero.
3. If layer 2 does not beat layer 1, consider `n_layers: 1` and halve your judging cost.
4. Re-run with a second judge model to check the result is not judge-specific.
