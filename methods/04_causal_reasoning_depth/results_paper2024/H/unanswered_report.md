# Unanswered items report

An item is *unanswered* when the scorer finds no choice in the model's output; it counts as wrong. Reasons: **error** (API call failed), **empty** (nothing returned, typically token budget used up while thinking), **no_choice** (text written but no choice picked). Full outputs: `unanswered_cases.csv`.

| Run | Items | Unanswered | error | empty | no_choice |
|---|---|---|---|---|---|
| deepseek-r1-7b_cot | 88 | 8 | 0 | 8 | 0 |
| deepseek-r1-7b_vanilla | 88 | 0 | 0 | 0 | 0 |
| gemini-3.5-flash-lite_cot | 88 | 1 | 0 | 0 | 1 |
| gemini-3.5-flash-lite_vanilla | 88 | 2 | 0 | 0 | 2 |
| gemma4-e4b_cot | 88 | 28 | 0 | 0 | 28 |
| gemma4-e4b_vanilla | 88 | 0 | 0 | 0 | 0 |
| glm4-9b_cot | 88 | 10 | 0 | 0 | 10 |
| glm4-9b_vanilla | 88 | 0 | 0 | 0 | 0 |
| gpt-5.4-nano_cot | 88 | 1 | 0 | 0 | 1 |
| gpt-5.4-nano_vanilla | 88 | 0 | 0 | 0 | 0 |
| llama3.2-3b_cot | 88 | 8 | 0 | 0 | 8 |
| llama3.2-3b_vanilla | 88 | 0 | 0 | 0 | 0 |
| qwen3.5-4b-nothink_cot | 88 | 0 | 0 | 0 | 0 |
| qwen3.5-4b-nothink_vanilla | 88 | 0 | 0 | 0 | 0 |

## deepseek-r1-7b_cot (8 unanswered of 88)

- **empty** · causalprobe2024-h #2 · (no output)
- **empty** · causalprobe2024-h #11 · (no output)
- **empty** · causalprobe2024-h #21 · (no output)

## gemini-3.5-flash-lite_cot (1 unanswered of 88)

- **no_choice** · causalprobe2024-h #22 · …but wait—alcohol and caffeine are stimulants/substances. Let's select the best fit based on general medical knowledge often paired with these texts: alcohol and caffeine in the evening disrupt sleep. Therefore, **4**.

## gemini-3.5-flash-lite_vanilla (2 unanswered of 88)

- **no_choice** · causalprobe2024-h #22 · …n the provided context, none of the answer choices directly mention the consequences of consuming alcohol or caffeine in the evening. Therefore, there is no information in the text to support any of the choices provided.
- **no_choice** · causalprobe2024-h #53 · …comprehension test and I must pick one without explaining, I cannot select an answer factually derived from the text. Please note that the provided context does not contain the information needed to answer this question.

## gemma4-e4b_cot (28 unanswered of 88)

- **no_choice** · causalprobe2024-h #2 · …cial pressure within the immigrant community. Robert's fear of being exposed or rejected by his own people is the driving force that makes him prioritize his personal safety and relationship over the collective struggle.
- **no_choice** · causalprobe2024-h #6 · …that he has already admitted it. * *Option 1 (Denial):* While his denial is part of the controversy, the investigation itself is fundamentally about the accuracy of his original statements regarding the gatherings.
- **no_choice** · causalprobe2024-h #9 · …he ongoing threat of the attacks themselves. * Choice 4 (Increased frequency of Russian bombings) is the overarching cause and the direct justification for requesting military aid to defend against Russian attacks.

## glm4-9b_cot (10 unanswered of 88)

- **no_choice** · causalprobe2024-h #3 · …cost savings for Royal Mail (which could be a positive outcome for the company) while also highlighting the concerns about the negative impact on vulnerable groups, which is a significant concern raised by the proposal.
- **no_choice** · causalprobe2024-h #10 · …ny's stock price. The other answer choices either describe general information about Arm Holdings or the company's relationships with customers and partners, which do not directly address the stock market value increase.
- **no_choice** · causalprobe2024-h #15 · …ar had absorbed planets or planetary material. The other answer choices are related to the methods or potential findings of the study, but they do not directly address the result of the analysis as stated in the context.

## gpt-5.4-nano_cot (1 unanswered of 88)

- **no_choice** · causalprobe2024-h #2 · …Robert broke the strike because **Ivar insisted on breaking it**.

## llama3.2-3b_cot (8 unanswered of 88)

- **no_choice** · causalprobe2024-h #8 · …is more related to the sudden change in light and temperature rather than the Moon blocking the Sun. Based on the analysis, options 2 and 3 are correct results of the Moon blocking the Sun during a total solar eclipse.
- **no_choice** · causalprobe2024-h #11 · …f these points are explicitly stated as the cause of the conflicting visions. Since none of the options directly address the article's concerns, we can conclude that the correct answer is not among the provided options.
- **no_choice** · causalprobe2024-h #12 · …ticism, not greater transparency. * Option 4 is incorrect because von der Leyen's campaign strategy is focused on avoiding direct confrontation with rivals, which is unlikely to increase support from pro-European voters.
