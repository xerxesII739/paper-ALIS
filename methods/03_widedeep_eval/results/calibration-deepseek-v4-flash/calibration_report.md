# Judge calibration report — `calibration-deepseek-v4-flash`

Judge model: `deepseek-v4-flash`  
Samples: 150 requested, 150 fully judged

## Verdict

**Good.** Agreement is at or above the level the WideDeep paper reported on LLMEval² (0.34). The pointwise adaptation is holding up; proceed to Phase 2.

## Headline metrics

| Metric | Value | Reference |
|---|---|---|
| Cohen's kappa | **0.468** | paper: 0.28 baseline / 0.34 WideDeep |
| Accuracy (3-class, incl. ties) | 0.673 | — |
| Accuracy (2-class, ties excluded) | 0.832 | 0.5 = chance |
| Tie threshold used (epsilon) | 0.5 | chosen by sweep |
| Usable comparisons | 150 | want >= 30 |
| Parse-failure rate | 0.004 | must be < 0.05 |
| Truncated replies | 0.011 | judge hit max_tokens |

## Tie-threshold sweep

How the metrics move as the score gap required to call a winner widens.

| epsilon | n | kappa | acc (3-class) | acc (2-class) | predicted tie rate |
|---|---|---|---|---|---|
| 0.0 | 150 | 0.461 | 0.687 | 0.823 | 0.040 |
| 0.1 | 150 | 0.461 | 0.687 | 0.823 | 0.040 |
| 0.25 | 150 | 0.465 | 0.680 | 0.815 | 0.100 |
| 0.5 | 150 | 0.468 | 0.673 | 0.832 | 0.153 |
| 0.75 | 150 | 0.465 | 0.660 | 0.848 | 0.227 |
| 1.0 | 150 | 0.435 | 0.627 | 0.892 | 0.313 |
| 1.5 | 150 | 0.406 | 0.593 | 0.939 | 0.393 |
| 2.0 | 150 | 0.364 | 0.540 | 0.955 | 0.527 |

## Does the deep layer help?

WideDeep's central claim is that a second layer (panel discussion) beats a single pass.
If layer 2 is not above layer 1 here, the discussion step is not earning its cost.

| Layer | kappa | acc (2-class) |
|---|---|---|
| layer_1 | 0.492 | 0.869 |
| layer_2 | 0.468 | 0.832 |

## Per-aspect predictive power

How well each aspect predicts the human's preference *on its own*. A near-zero aspect
is contributing noise to the overall score and is a candidate for removal or rewording.

| Aspect | kappa | acc (2-class) | n |
|---|---|---|---|
| relevance | 0.442 | 0.825 | 150 |
| reasoning | 0.401 | 0.798 | 149 |
| completeness | 0.319 | 0.815 | 150 |
| clarity | 0.317 | 0.740 | 150 |
| factual_accuracy | 0.287 | 0.752 | 150 |

## Per task family

| Dataset | n | kappa | acc (2-class) |
|---|---|---|---|
| bagel | 10 | 0.333 | 0.750 |
| code-contests | 10 | 0.623 | 0.889 |
| eli5 | 10 | 0.423 | 0.778 |
| hellaswag | 10 | 0.796 | 1.000 |
| hh-rlhf | 10 | 0.194 | 0.714 |
| mt-bench | 10 | 0.250 | 1.000 |
| openmeva | 10 | 0.516 | 0.833 |
| pku-saferlhf | 10 | 0.107 | 0.625 |
| reward-aira-portuguese | 10 | 1.000 | 1.000 |
| rlhf-reward-chinese | 10 | 0.138 | 0.625 |
| rlhf-reward-russian | 10 | 0.423 | 0.778 |
| shp | 10 | 0.394 | 0.857 |
| summarizefeedback | 10 | 0.688 | 1.000 |
| summeval | 10 | 0.706 | 1.000 |
| webgpt | 10 | 0.403 | 0.714 |

## Score distribution (compression check)

- Mean 5.004, stdev 3.044, range 1.0-10.0
- Share of scores in the 6-8 band: **0.278**

| Score | Count |
|---|---|
| 1 | 467 |
| 2 | 454 |
| 3 | 274 |
| 4 | 257 |
| 5 | 214 |
| 6 | 227 |
| 7 | 226 |
| 8 | 378 |
| 9 | 227 |
| 10 | 265 |


## Cost and reliability

- calls: 3050
- prompt_tokens: 2339160
- completion_tokens: 1903930
- estimated_cost_usd: 1.7712
- retries: 0
- failures: 0
- truncations: 60

## What to do next

1. If the verdict is Good or Acceptable, move to Phase 2 (generation on RunPod).
2. Drop or reword any aspect whose standalone kappa is near zero.
3. If layer 2 does not beat layer 1, consider `n_layers: 1` and halve your judging cost.
4. Re-run with a second judge model to check the result is not judge-specific.
