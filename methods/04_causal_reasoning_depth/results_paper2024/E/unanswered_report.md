# Unanswered items report

An item is *unanswered* when the scorer finds no choice in the model's output; it counts as wrong. Reasons: **error** (API call failed), **empty** (nothing returned, typically token budget used up while thinking), **no_choice** (text written but no choice picked). Full outputs: `unanswered_cases.csv`.

| Run | Items | Unanswered | error | empty | no_choice |
|---|---|---|---|---|---|
| deepseek-r1-7b_cot | 88 | 7 | 0 | 5 | 2 |
| deepseek-r1-7b_vanilla | 88 | 2 | 0 | 2 | 0 |
| gemini-3.5-flash-lite_cot | 88 | 3 | 0 | 0 | 3 |
| gemini-3.5-flash-lite_vanilla | 88 | 4 | 0 | 0 | 4 |
| gemma4-e4b_cot | 88 | 24 | 0 | 0 | 24 |
| gemma4-e4b_vanilla | 88 | 1 | 0 | 0 | 1 |
| glm4-9b_cot | 88 | 10 | 0 | 0 | 10 |
| glm4-9b_vanilla | 88 | 0 | 0 | 0 | 0 |
| gpt-5.4-nano_cot | 88 | 2 | 0 | 0 | 2 |
| gpt-5.4-nano_vanilla | 88 | 0 | 0 | 0 | 0 |
| llama3.2-3b_cot | 88 | 10 | 0 | 0 | 10 |
| llama3.2-3b_vanilla | 88 | 0 | 0 | 0 | 0 |
| qwen3.5-4b-nothink_cot | 88 | 0 | 0 | 0 | 0 |
| qwen3.5-4b-nothink_vanilla | 88 | 0 | 0 | 0 | 0 |

## deepseek-r1-7b_cot (7 unanswered of 88)

- **empty** · causalprobe2024-e #1 · (no output)
- **empty** · causalprobe2024-e #18 · (no output)
- **no_choice** · causalprobe2024-e #30 · …in the transactions. 2. Increased transparency was achieved in exposing potential wrongdoing. 3. Tightening controls on the financial sector in Cyprus was implemented. Thus, the correct answer is: **All of the above.**
- **empty** · causalprobe2024-e #44 · (no output)
- **no_choice** · causalprobe2024-e #53 · …es naturally, potentially leading to increased trust issues. **Answer:** Ian Russell believes that these measures may weaken trust between children and parents and not address the root issue of harmful online content.

## deepseek-r1-7b_vanilla (2 unanswered of 88)

- **empty** · causalprobe2024-e #17 · (no output)
- **empty** · causalprobe2024-e #44 · (no output)

## gemini-3.5-flash-lite_cot (3 unanswered of 88)

- **no_choice** · causalprobe2024-e #32 · …ding cybersecurity concerns in political elections (as the NCSC routinely advises against online voting due to security risks). Therefore, the most logical and standard factual answer for this type of question is **3**.
- **no_choice** · causalprobe2024-e #62 · …If forced to choose from an imperfect set, this highlights that the text contradicts a definitive reason). Answer: None of the above (as the context explicitly states that experts are struggling to identify the cause).
- **no_choice** · causalprobe2024-e #67 · …... (Too specific/unmeasurable from the text). 3. A decrease in the prevalence... (Not mentioned in the text). 4. A rise in the number of medical students... (Not mentioned in the text). Therefore, the best choice is 1.

## gemini-3.5-flash-lite_vanilla (4 unanswered of 88)

- **no_choice** · causalprobe2024-e #4 · …o mention of the reason why Bachman's warbler went extinct (the context only mentions that it was declared extinct and that scientists studied its DNA). Therefore, none of the answer choices can be supported by the text.
- **no_choice** · causalprobe2024-e #18 · …e note that standard multiple-choice logic for this specific set cannot be fulfilled from the text. (If forced to choose from the given options, none accurately reflect "concerns about credibility and potential unrest").
- **no_choice** · causalprobe2024-e #62 · …#3 in standard datasets, but strictly speaking, the text says the cause is unknown. Let's provide choice 4 as it refers to the biological nature of the strains often cited in these articles. Wait, let me just output 4.

## gemma4-e4b_cot (24 unanswered of 88)

- **no_choice** · causalprobe2024-e #1 · …luate the options:** Option 1 perfectly summarizes this cause-and-effect relationship. Options 2, 3, and 4 introduce external factors (lifting lockdowns, mutation, resistance) that are not mentioned in the provided text.
- **no_choice** · causalprobe2024-e #7 · …king with Morpheme), but Choice 1 describes the overall *result* (the threat/concern) that the entire passage is focused on. Therefore, the primary result described in the context is the rise of concern and uncertainty.
- **no_choice** · causalprobe2024-e #9 · …(3) The focus is on *bat* calls, not general "millions of sound recordings of nocturnal wildlife." * (4) Enhanced communication is an administrative outcome, not the scientific result of the AI's data processing.

## gemma4-e4b_vanilla (1 unanswered of 88)

- **no_choice** · causalprobe2024-e #4 · …The provided context does not state the reason for Bachman's warbler's extinction.

## glm4-9b_cot (10 unanswered of 88)

- **no_choice** · causalprobe2024-e #15 · …as quiet as possible when they see birds that are nesting or are likely to be nesting, to avoid disturbing them. The other options do not directly relate to the act of observing birds and the potential need for quietude.
- **no_choice** · causalprobe2024-e #33 · …developed to better understand its effects and risks. The other answer choices touch on various concerns related to AI, but they do not directly address the core of the debate about the timing and approach to regulation.
- **no_choice** · causalprobe2024-e #36 · …Musk's concern is about the change in OpenAI's mission and priorities, rather than issues related to the development of artificial general intelligence (AGI), leadership, or financial compensation for his contributions.

## gpt-5.4-nano_cot (2 unanswered of 88)

- **no_choice** · causalprobe2024-e #19 · …By submitting a photo to **“Berkshire’s Big Picture,”** you **grant the BBC a license to publish and use the material**.
- **no_choice** · causalprobe2024-e #88 · …orrect reason is **3.** After the wildfire, the redwoods were able to recover because they **tapped into stored sugars and carbohydrates** (some extremely old) to **fuel dormant buds**, which then sprouted new growth.

## llama3.2-3b_cot (10 unanswered of 88)

- **no_choice** · causalprobe2024-e #2 · …ason for Starboard's attack on the great white shark is that it was hunting for energy-rich shark livers. This behavior is consistent with the observed behavior of orcas and provides a specific motivation for the attack.
- **no_choice** · causalprobe2024-e #15 · …its is to avoid disturbing them, as suggested by Choice 2. This shows respect for the birds and their habitat, aligning with the context of observing wildlife in its natural environment. The final answer is: $\boxed{2}$
- **no_choice** · causalprobe2024-e #18 · …herefore, the best answer, given the options, would be: **2. Increased political instability in the country**, which is implied by the concerns about the credibility of the election results and the potential for unrest.
