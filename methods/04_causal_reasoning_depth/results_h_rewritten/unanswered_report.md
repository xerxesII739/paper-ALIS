# Unanswered items report

An item is *unanswered* when the scorer finds no choice in the model's output; it counts as wrong. Reasons: **error** (API call failed), **empty** (nothing returned, typically token budget used up while thinking), **no_choice** (text written but no choice picked). Full outputs: `unanswered_cases.csv`.

| Run | Items | Unanswered | error | empty | no_choice |
|---|---|---|---|---|---|
| deepseek-r1-7b_cot | 88 | 2 | 0 | 2 | 0 |
| deepseek-r1-7b_vanilla | 88 | 4 | 0 | 4 | 0 |
| gemini-3.5-flash-lite_cot | 88 | 0 | 0 | 0 | 0 |
| gemini-3.5-flash-lite_vanilla | 88 | 0 | 0 | 0 | 0 |
| gemma4-e4b-forced_cot | 88 | 0 | 0 | 0 | 0 |
| gemma4-e4b_cot | 88 | 25 | 0 | 0 | 25 |
| gemma4-e4b_vanilla | 88 | 0 | 0 | 0 | 0 |
| glm4-9b_cot | 88 | 5 | 0 | 0 | 5 |
| glm4-9b_vanilla | 88 | 1 | 0 | 0 | 1 |
| gpt-5.4-nano_cot | 88 | 0 | 0 | 0 | 0 |
| gpt-5.4-nano_vanilla | 88 | 0 | 0 | 0 | 0 |
| llama3.2-3b_cot | 88 | 2 | 0 | 0 | 2 |
| llama3.2-3b_vanilla | 88 | 1 | 0 | 0 | 1 |
| qwen3.5-4b-nothink_vanilla | 88 | 0 | 0 | 0 | 0 |
| qwen3.5-4b_cot | 88 | 8 | 0 | 8 | 0 |
| qwen3.5-4b_vanilla | 88 | 28 | 8 | 20 | 0 |

## deepseek-r1-7b_cot (2 unanswered of 88)

- **empty** · causalprobe2026-hr #16 · (no output)
- **empty** · causalprobe2026-hr #70 · (no output)

## deepseek-r1-7b_vanilla (4 unanswered of 88)

- **empty** · causalprobe2026-hr #2 · (no output)
- **empty** · causalprobe2026-hr #40 · (no output)
- **empty** · causalprobe2026-hr #43 · (no output)

## gemma4-e4b_cot (25 unanswered of 88)

- **no_choice** · causalprobe2026-hr #1 · …Choice 3 ("Limiting the chancellor's options") is a direct synonym for "squeezing the government's room to manoeuvre." * Choice 4 is contradicted by the text, which presents the costs as a pre-existing constraint.
- **no_choice** · causalprobe2026-hr #2 · …While O'Leary declined the training, the most direct and initial result of the remark was the Centre's demand for an apology (Option 1). Therefore, the most accurate result listed is that the Centre demanded an apology.
- **no_choice** · causalprobe2026-hr #7 · …only describes his Anthropic job; it does not explain *why* he resigned from Aria. * **Why Choice 4 is incorrect:** Aria putting safeguards in place was a *response* to his decision, not the *reason* for his decision.

## glm4-9b_cot (5 unanswered of 88)

- **no_choice** · causalprobe2026-hr #10 · …y. - Choice 4 discusses the potential future resentment due to unchecked corporate power, which is a consequence of the situation, but it does not directly explain why the communities are currently angry and unpersuaded.
- **no_choice** · causalprobe2026-hr #41 · …of persistent inflammation. 4. A chronic inflammation cycle: While persistent inflammation could lead to a chronic inflammation cycle, the context does not explicitly state this as the direct result of the inflammation.
- **no_choice** · causalprobe2026-hr #46 · …to account for the dangers of extreme heat during heatwaves. The other answer choices are related to specific topics or events within the episode but do not directly address the result of extreme heat during a heatwave.

## glm4-9b_vanilla (1 unanswered of 88)

- **no_choice** · causalprobe2026-hr #88 · …2. Sap oozing from the entry hole, a defensive reaction called gummosis, along with slight misshapen of the fruit.

## llama3.2-3b_cot (2 unanswered of 88)

- **no_choice** · causalprobe2026-hr #9 · …eding to cool their homes.) D. Their utility bills increased. (This is the direct result of households needing to cool their homes during the extreme heat.) So, the correct answer is D. Their utility bills increased.
- **no_choice** · causalprobe2026-hr #38 · …n spatial visualization is the reason they found the puzzle easier to solve. However, since this answer is not explicitly stated in the options, we can conclude that the correct answer is not among the options provided.

## llama3.2-3b_vanilla (1 unanswered of 88)

- **no_choice** · causalprobe2026-hr #21 · …3. Because a teenage encounter with the deadpan comedian Ted Chippington.

## qwen3.5-4b_cot (8 unanswered of 88)

- **empty** · causalprobe2026-hr #1 · (no output)
- **empty** · causalprobe2026-hr #7 · (no output)
- **empty** · causalprobe2026-hr #9 · (no output)

## qwen3.5-4b_vanilla (28 unanswered of 88)

- **empty** · causalprobe2026-hr #7 · (no output)
- **empty** · causalprobe2026-hr #11 · (no output)
- **empty** · causalprobe2026-hr #17 · (no output)
- **error** · causalprobe2026-hr #71 · …LLM call failed after 2 retries: Ollama API error 404:
- **error** · causalprobe2026-hr #72 · …LLM call failed after 2 retries: Ollama API error 404:
- **error** · causalprobe2026-hr #73 · …LLM call failed after 2 retries: Ollama API error 404:
