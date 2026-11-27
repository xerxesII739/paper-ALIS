# NEI human audit on the CausalProbe2026 sets: results

Sample: 50 questions (all 38 outside questions in restored-all E and H (both judges agree) + 3 in-paragraph questions (both judges agree) at random from each of new E, new H, restored-all E, restored-all H; seed 2026). One labeller, who did not see the AI labels. Labelling rule: the same stated / implied / outside definition the AI judges were given.

## Does the human label fall in the judges' group?

| judges' group | n | human agrees | 95% CI (Wilson) |
|---|---|---|---|
| needs outside facts | 38 | 35 (92%) | 79% to 97% |
| answer in the paragraph | 12 | 11 (92%) | 65% to 98% |

By dataset (human agrees / questions):

| dataset | outside | in paragraph |
|---|---|---|
| new-E | 0 / 0 | 3 / 3 |
| new-H | 0 / 0 | 3 / 3 |
| restoredall-E | 20 / 20 | 3 / 3 |
| restoredall-H | 15 / 18 | 2 / 3 |

## Cohen's kappa against each AI judge

| comparison | n | Cohen's kappa | 95% CI | raw agreement |
|---|---|---|---|---|
| human vs GPT-4.1, 2 groups | 50 | 0.79 | 0.56 to 0.95 | 92% |
| human vs GPT-4.1, 3 labels | 50 | 0.71 | 0.49 to 0.90 | 88% |
| human vs Gemini 3.1 Pro, 2 groups | 50 | 0.79 | 0.56 to 0.95 | 92% |
| human vs Gemini 3.1 Pro, 3 labels | 50 | 0.76 | 0.54 to 0.94 | 90% |

'2 groups' (in paragraph versus outside) is the grouping the NEI probe uses for scoring. The sample is built on purpose (all outside questions, a small random set of in-paragraph ones), so kappa depends on that mix: read the per-group rates first. The in-paragraph group is small, so its interval is wide. Single labeller.
