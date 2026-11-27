# NEI human audit: results

Sample: 30 questions from the paper's CausalProbe-2024 E and H samples (stratified random per paper sample (E, H): 6 outside, 6 in_paragraph, 3 uncertain; groups from the two AI judges; seed 2026). The labeller did not see the AI labels. Labelling rule: the same stated / implied / outside definition the AI judges were given. Labelled by labeller 1: 30; double-labelled: 0.

## Agreement on the questions the NEI scoring uses

The NEI scoring only uses questions where both AI judges agree on the group (in paragraph or outside). On those, the human label is compared with the judges' group.

| questions | n | human matches the judges' group | 95% CI (Wilson) |
|---|---|---|---|
| all used by the scoring | 24 | 23 (96%) | 80% to 99% |
| judges: in paragraph | 12 | 12 (100%) | |
| judges: needs outside facts | 12 | 11 (92%) | |

On the 6 questions the two judges disagree on (left out of the scoring), the human labelled 4 as in paragraph and 2 as outside.

## Cohen's kappa against each AI judge (all audited questions)

| comparison | n | Cohen's kappa | 95% CI | raw agreement |
|---|---|---|---|---|
| human vs GPT-4.1, 3 labels | 30 | 0.59 | 0.32 to 0.80 | 73% |
| human vs GPT-4.1, 2 groups | 30 | 0.80 | 0.53 to 1.00 | 90% |
| human vs Gemini 3.1 Pro, 3 labels | 30 | 0.47 | 0.23 to 0.70 | 67% |
| human vs Gemini 3.1 Pro, 2 groups | 30 | 0.68 | 0.40 to 0.93 | 83% |

'2 groups' (in paragraph versus outside) is the grouping the NEI probe uses for scoring; the 3-label kappa also counts stated-versus-implied differences, which the probe does not use. Intervals are wide because the sample is small. Single labeller.
