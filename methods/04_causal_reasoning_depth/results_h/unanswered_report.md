# Unanswered items report

An item is *unanswered* when the scorer finds no choice in the model's output; it counts as wrong. Reasons: **error** (API call failed), **empty** (nothing returned, typically token budget used up while thinking), **no_choice** (text written but no choice picked). Full outputs: `unanswered_cases.csv`.

| Run | Items | Unanswered | error | empty | no_choice |
|---|---|---|---|---|---|
| gemini-3.5-flash-lite_cot | 88 | 0 | 0 | 0 | 0 |
| gemini-3.5-flash-lite_vanilla | 88 | 0 | 0 | 0 | 0 |
| gpt-5.4-nano_cot | 88 | 0 | 0 | 0 | 0 |
| gpt-5.4-nano_vanilla | 88 | 0 | 0 | 0 | 0 |
