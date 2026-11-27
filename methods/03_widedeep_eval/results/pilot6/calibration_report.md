# Judge calibration report — `pilot6`

Judge model: `deepseek-v4-flash`  
Samples: 20 requested, 20 fully judged

## Verdict

**INCONCLUSIVE — sample too small.** Only 20 usable comparisons (want at least 30, ideally 150+). Kappa on this few samples has a confidence interval wide enough to span most of its range, so the value below is not evidence of anything either way. Rerun with a larger `--limit`.

## Headline metrics

| Metric | Value | Reference |
|---|---|---|
| Cohen's kappa | **0.320** | paper: 0.28 baseline / 0.34 WideDeep |
| Accuracy (3-class, incl. ties) | 0.500 | — |
| Accuracy (2-class, ties excluded) | 0.667 | 0.5 = chance |
| Tie threshold used (epsilon) | 2.0 | chosen by sweep |
| Usable comparisons | 20 | want >= 30 |
| Parse-failure rate | 0.025 | must be < 0.05 |
| Truncated replies | 0.040 | judge hit max_tokens |

## Tie-threshold sweep

How the metrics move as the score gap required to call a winner widens.

| epsilon | n | kappa | acc (3-class) | acc (2-class) | predicted tie rate |
|---|---|---|---|---|---|
| 0.0 | 20 | 0.141 | 0.450 | 0.643 | 0.100 |
| 0.1 | 20 | 0.141 | 0.450 | 0.643 | 0.100 |
| 0.25 | 20 | 0.141 | 0.450 | 0.643 | 0.100 |
| 0.5 | 20 | 0.141 | 0.450 | 0.643 | 0.100 |
| 0.75 | 20 | 0.104 | 0.400 | 0.636 | 0.300 |
| 1.0 | 20 | 0.185 | 0.450 | 0.636 | 0.350 |
| 1.5 | 20 | 0.275 | 0.500 | 0.636 | 0.400 |
| 2.0 | 20 | 0.320 | 0.500 | 0.667 | 0.550 |

## Does the deep layer help?

WideDeep's central claim is that a second layer (panel discussion) beats a single pass.
If layer 2 is not above layer 1 here, the discussion step is not earning its cost.

| Layer | kappa | acc (2-class) |
|---|---|---|
| layer_1 | 0.247 | 0.857 |
| layer_2 | 0.320 | 0.667 |

## Per-aspect predictive power

How well each aspect predicts the human's preference *on its own*. A near-zero aspect
is contributing noise to the overall score and is a candidate for removal or rewording.

| Aspect | kappa | acc (2-class) | n |
|---|---|---|---|
| relevance | 0.468 | 0.800 | 19 |
| reasoning | 0.106 | 0.714 | 19 |
| factual_accuracy | 0.082 | 0.750 | 19 |
| completeness | 0.079 | 0.500 | 20 |
| clarity | 0.041 | 0.667 | 20 |

## Per task family

| Dataset | n | kappa | acc (2-class) |
|---|---|---|---|
| bagel | 2 | 0.000 | n/a |
| code-contests | 2 | 0.000 | 0.500 |
| eli5 | 2 | 0.000 | 1.000 |
| hellaswag | 2 | 1.000 | 1.000 |
| hh-rlhf | 2 | 0.000 | 1.000 |
| mt-bench | 1 | n/a | n/a |
| openmeva | 1 | n/a | n/a |
| pku-saferlhf | 1 | 0.000 | 0.000 |
| reward-aira-portuguese | 1 | n/a | 1.000 |
| rlhf-reward-chinese | 1 | 0.000 | n/a |
| rlhf-reward-russian | 1 | 0.000 | 0.000 |
| shp | 1 | 0.000 | n/a |
| summarizefeedback | 1 | n/a | n/a |
| summeval | 1 | n/a | n/a |
| webgpt | 1 | 0.000 | n/a |

## Score distribution (compression check)

- Mean 5.346, stdev 2.932, range 1.0-10.0
- Share of scores in the 6-8 band: **0.31**

| Score | Count |
|---|---|
| 1 | 43 |
| 2 | 52 |
| 3 | 36 |
| 4 | 27 |
| 5 | 44 |
| 6 | 42 |
| 7 | 28 |
| 8 | 51 |
| 9 | 24 |
| 10 | 43 |


## Cost and reliability

- calls: 429
- prompt_tokens: 346910
- completion_tokens: 329744
- estimated_cost_usd: 0.294
- retries: 0
- failures: 0
- truncations: 39

> **4% of judge replies were cut off by `max_tokens`.** The
> judge writes its evidence before the score, so a truncated reply loses the score
> line entirely. Raise `--max-tokens`, or shorten the evidence the prompt asks for.

## What to do next

1. If the verdict is Good or Acceptable, move to Phase 2 (generation on RunPod).
2. Drop or reword any aspect whose standalone kappa is near zero.
3. If layer 2 does not beat layer 1, consider `n_layers: 1` and halve your judging cost.
4. Re-run with a second judge model to check the result is not judge-specific.
