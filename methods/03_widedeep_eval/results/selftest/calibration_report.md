# Judge calibration report — `selftest`

Judge model: `mock`  
Samples: 12 requested, 12 fully judged

## Verdict

**INCONCLUSIVE — sample too small.** Only 12 usable comparisons (want at least 30, ideally 150+). Kappa on this few samples has a confidence interval wide enough to span most of its range, so the value below is not evidence of anything either way. Rerun with a larger `--limit`.

## Headline metrics

| Metric | Value | Reference |
|---|---|---|
| Cohen's kappa | **1.000** | paper: 0.28 baseline / 0.34 WideDeep |
| Accuracy (3-class, incl. ties) | 1.000 | — |
| Accuracy (2-class, ties excluded) | 1.000 | 0.5 = chance |
| Tie threshold used (epsilon) | 0.0 | tie-rate matched, not kappa-maximising |
| Human tie rate in this sample | 0.000 | epsilon matched to this |
| (sweep max kappa, optimistic) | 1.000 at eps=0.0 | upper bound only — see below |
| Usable comparisons | 12 | want >= 30 |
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
| 0.0 | 12 | 1.000 | 1.000 | 1.000 | 0.000 |
| 0.1 | 12 | 1.000 | 1.000 | 1.000 | 0.000 |
| 0.25 | 12 | 1.000 | 1.000 | 1.000 | 0.000 |
| 0.5 | 12 | 1.000 | 1.000 | 1.000 | 0.000 |
| 0.75 | 12 | 1.000 | 1.000 | 1.000 | 0.000 |
| 1.0 | 12 | 1.000 | 1.000 | 1.000 | 0.000 |
| 1.5 | 12 | 1.000 | 1.000 | 1.000 | 0.000 |
| 2.0 | 12 | 1.000 | 1.000 | 1.000 | 0.000 |

## Does the deep layer help?

WideDeep's central claim is that a second layer (panel discussion) beats a single pass.
If layer 2 is not above layer 1 here, the discussion step is not earning its cost.

| Layer | kappa | acc (2-class) |
|---|---|---|
| layer_1 | 1.000 | 1.000 |
| layer_2 | 1.000 | 1.000 |

## Per-aspect predictive power

How well each aspect predicts the human's preference *on its own*. A near-zero aspect
is contributing noise to the overall score and is a candidate for removal or rewording.

| Aspect | kappa | acc (2-class) | n |
|---|---|---|---|
| factual_accuracy | 1.000 | 1.000 | 12 |
| relevance | 1.000 | 1.000 | 12 |
| completeness | 1.000 | 1.000 | 12 |
| reasoning | 1.000 | 1.000 | 12 |
| clarity | 1.000 | 1.000 | 12 |

## Per task family

| Dataset | n | kappa | acc (2-class) |
|---|---|---|---|
| code-contests | 2 | 1.000 | 1.000 |
| eli5 | 2 | 1.000 | 1.000 |
| hh-rlhf | 2 | n/a | 1.000 |
| mt-bench | 2 | n/a | 1.000 |
| summeval | 2 | 1.000 | 1.000 |
| webgpt | 2 | n/a | 1.000 |

## Score distribution (compression check)

- Mean 6.229, stdev 2.874, range 3.0-10.0
- Share of scores in the 6-8 band: **0.079**

| Score | Count |
|---|---|
| 3 | 71 |
| 4 | 49 |
| 8 | 19 |
| 9 | 76 |
| 10 | 25 |


## Cost and reliability

- calls: 240
- prompt_tokens: 85607
- completion_tokens: 9600
- estimated_cost_usd: 0.0
- retries: 0
- failures: 0
- truncations: 0

## What to do next

1. If the verdict is Good or Acceptable, move to Phase 2 (generation on RunPod).
2. Drop or reword any aspect whose standalone kappa is near zero.
3. If layer 2 does not beat layer 1, consider `n_layers: 1` and halve your judging cost.
4. Re-run with a second judge model to check the result is not judge-specific.
