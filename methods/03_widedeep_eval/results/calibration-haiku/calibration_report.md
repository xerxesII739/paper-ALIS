# Judge calibration report — `calibration-haiku`

Judge model: `claude-haiku-4-5`  
Samples: 150 requested, 150 fully judged

## Verdict

**Good.** Agreement is at or above the level the WideDeep paper reported on LLMEval² (0.34). The pointwise adaptation is holding up; proceed to Phase 2.

## Headline metrics

| Metric | Value | Reference |
|---|---|---|
| Cohen's kappa | **0.431** | paper: 0.28 baseline / 0.34 WideDeep |
| Accuracy (3-class, incl. ties) | 0.653 | — |
| Accuracy (2-class, ties excluded) | 0.800 | 0.5 = chance |
| Tie threshold used (epsilon) | 0.25 | tie-rate matched, not kappa-maximising |
| Human tie rate in this sample | 0.140 | epsilon matched to this |
| (sweep max kappa, optimistic) | 0.431 at eps=0.0 | upper bound only — see below |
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
| 0.0 | 150 | 0.431 | 0.673 | 0.781 | 0.013 |
| 0.1 | 150 | 0.431 | 0.673 | 0.781 | 0.013 |
| 0.25 | 150 | 0.431 | 0.653 | 0.800 | 0.133 |
| 0.5 | 150 | 0.364 | 0.593 | 0.838 | 0.240 |
| 0.75 | 150 | 0.395 | 0.593 | 0.875 | 0.353 |
| 1.0 | 150 | 0.387 | 0.567 | 0.932 | 0.473 |
| 1.5 | 150 | 0.296 | 0.480 | 0.932 | 0.580 |
| 2.0 | 150 | 0.257 | 0.427 | 0.978 | 0.693 |

## Does the deep layer help?

WideDeep's central claim is that a second layer (panel discussion) beats a single pass.
If layer 2 is not above layer 1 here, the discussion step is not earning its cost.

| Layer | kappa | acc (2-class) |
|---|---|---|
| layer_1 | 0.449 | 0.835 |
| layer_2 | 0.431 | 0.800 |

## Per-aspect predictive power

How well each aspect predicts the human's preference *on its own*. A near-zero aspect
is contributing noise to the overall score and is a candidate for removal or rewording.

| Aspect | kappa | acc (2-class) | n |
|---|---|---|---|
| clarity | 0.395 | 0.771 | 150 |
| reasoning | 0.368 | 0.782 | 150 |
| completeness | 0.350 | 0.848 | 150 |
| relevance | 0.337 | 0.812 | 150 |
| factual_accuracy | 0.251 | 0.743 | 150 |

## Per task family

| Dataset | n | kappa | acc (2-class) |
|---|---|---|---|
| bagel | 10 | 0.231 | 0.714 |
| code-contests | 10 | 0.048 | 0.600 |
| eli5 | 10 | -0.250 | 0.500 |
| hellaswag | 10 | 1.000 | 1.000 |
| hh-rlhf | 10 | 0.444 | 0.875 |
| mt-bench | 10 | 0.351 | 1.000 |
| openmeva | 10 | 0.516 | 0.833 |
| pku-saferlhf | 10 | 0.038 | 0.556 |
| reward-aira-portuguese | 10 | 1.000 | 1.000 |
| rlhf-reward-chinese | 10 | 0.167 | 0.625 |
| rlhf-reward-russian | 10 | 0.464 | 0.875 |
| shp | 10 | 0.615 | 0.800 |
| summarizefeedback | 10 | 0.286 | 0.833 |
| summeval | 10 | 0.545 | 1.000 |
| webgpt | 10 | 0.559 | 1.000 |

## Score distribution (compression check)

- Mean 4.699, stdev 2.198, range 1.0-9.0
- Share of scores in the 6-8 band: **0.328**

| Score | Count |
|---|---|
| 1 | 126 |
| 2 | 541 |
| 3 | 367 |
| 4 | 393 |
| 5 | 476 |
| 6 | 311 |
| 7 | 429 |
| 8 | 245 |
| 9 | 112 |


## Cost and reliability

- calls: 3000
- prompt_tokens: 2441063
- completion_tokens: 321354
- estimated_cost_usd: 4.0478
- retries: 0
- failures: 0
- truncations: 0

## What to do next

1. If the verdict is Good or Acceptable, move to Phase 2 (generation on RunPod).
2. Drop or reword any aspect whose standalone kappa is near zero.
3. If layer 2 does not beat layer 1, consider `n_layers: 1` and halve your judging cost.
4. Re-run with a second judge model to check the result is not judge-specific.
