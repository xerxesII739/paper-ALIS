# Unanswered items report

An item is *unanswered* when the scorer finds no choice in the model's output; it counts as wrong. Reasons: **error** (API call failed), **empty** (nothing returned, typically token budget used up while thinking), **no_choice** (text written but no choice picked). Full outputs: `unanswered_cases.csv`.

| Run | Items | Unanswered | error | empty | no_choice |
|---|---|---|---|---|---|
| deepseek-r1-7b-16k_cot | 176 | 14 | 11 | 0 | 3 |
| deepseek-r1-7b-16k_vanilla | 176 | 3 | 3 | 0 | 0 |
| deepseek-r1-7b-forced_cot | 176 | 4 | 0 | 4 | 0 |
| deepseek-r1-7b_cot | 176 | 10 | 0 | 7 | 3 |
| deepseek-r1-7b_vanilla | 176 | 1 | 0 | 1 | 0 |
| gemini-3.5-flash-lite_cot | 176 | 0 | 0 | 0 | 0 |
| gemini-3.5-flash-lite_vanilla | 176 | 0 | 0 | 0 | 0 |
| gemma4-e4b-forced_cot | 176 | 0 | 0 | 0 | 0 |
| gemma4-e4b_cot | 176 | 49 | 0 | 0 | 49 |
| gemma4-e4b_vanilla | 176 | 0 | 0 | 0 | 0 |
| glm4-9b-forced_cot | 176 | 0 | 0 | 0 | 0 |
| glm4-9b_cot | 176 | 6 | 0 | 0 | 6 |
| glm4-9b_vanilla | 176 | 0 | 0 | 0 | 0 |
| gpt-5.4-nano_cot | 176 | 2 | 0 | 0 | 2 |
| gpt-5.4-nano_vanilla | 176 | 0 | 0 | 0 | 0 |
| llama3.2-3b-forced_cot | 176 | 1 | 0 | 0 | 1 |
| llama3.2-3b_cot | 176 | 11 | 0 | 0 | 11 |
| llama3.2-3b_vanilla | 176 | 1 | 0 | 0 | 1 |
| qwen3.5-4b-forced_cot | 176 | 7 | 4 | 3 | 0 |
| qwen3.5-4b-nothink_vanilla | 176 | 0 | 0 | 0 | 0 |
| qwen3.5-4b_cot | 176 | 6 | 0 | 6 | 0 |
| qwen3.5-4b_vanilla | 176 | 16 | 0 | 16 | 0 |

## deepseek-r1-7b-16k_cot (14 unanswered of 176)

- **no_choice** · causalprobe2026-e #8 · …ed by the townspeople's embrace of color. This change represents a departure from the rigid 1950s norms, and Big Bob, as a traditional figure, resists this progress, using coercive measures to maintain order and control.
- **error** · causalprobe2026-e #31 · …js" lang="en-US"> <!--<![endif]--> <head> <title>runpod.net | 524: A timeout occurred</title> <meta charset="UTF-8" /> <meta http-equiv="Content-Type" content="text/html; charset=UTF-8" /> <meta http-equiv="X-UA-Compati
- **error** · causalprobe2026-e #33 · …js" lang="en-US"> <!--<![endif]--> <head> <title>runpod.net | 524: A timeout occurred</title> <meta charset="UTF-8" /> <meta http-equiv="Content-Type" content="text/html; charset=UTF-8" /> <meta http-equiv="X-UA-Compati
- **no_choice** · copa #31 · …The woman was in a good mood.
- **error** · copa #604 · …js" lang="en-US"> <!--<![endif]--> <head> <title>runpod.net | 524: A timeout occurred</title> <meta charset="UTF-8" /> <meta http-equiv="Content-Type" content="text/html; charset=UTF-8" /> <meta http-equiv="X-UA-Compati
- **no_choice** · copa #353 · …The cause cannot be determined from the given premise as there is no information about the meal's temperature. The answer is that there's no information provided to conclude whether the meal was cold or spicy.

## deepseek-r1-7b-16k_vanilla (3 unanswered of 176)

- **error** · copa #90 · …js" lang="en-US"> <!--<![endif]--> <head> <title>runpod.net | 524: A timeout occurred</title> <meta charset="UTF-8" /> <meta http-equiv="Content-Type" content="text/html; charset=UTF-8" /> <meta http-equiv="X-UA-Compati
- **error** · copa #605 · …js" lang="en-US"> <!--<![endif]--> <head> <title>runpod.net | 524: A timeout occurred</title> <meta charset="UTF-8" /> <meta http-equiv="Content-Type" content="text/html; charset=UTF-8" /> <meta http-equiv="X-UA-Compati
- **error** · copa #433 · …js" lang="en-US"> <!--<![endif]--> <head> <title>runpod.net | 524: A timeout occurred</title> <meta charset="UTF-8" /> <meta http-equiv="Content-Type" content="text/html; charset=UTF-8" /> <meta http-equiv="X-UA-Compati

## deepseek-r1-7b-forced_cot (4 unanswered of 176)

- **empty** · copa #282 · (no output)
- **empty** · copa #229 · (no output)
- **empty** · copa #28 · (no output)

## deepseek-r1-7b_cot (10 unanswered of 176)

- **no_choice** · causalprobe2026-e #8 · …ed by the townspeople's embrace of color. This change represents a departure from the rigid 1950s norms, and Big Bob, as a traditional figure, resists this progress, using coercive measures to maintain order and control.
- **empty** · causalprobe2026-e #31 · (no output)
- **no_choice** · copa #31 · …The woman was in a good mood.
- **empty** · copa #604 · (no output)
- **empty** · copa #345 · (no output)
- **no_choice** · copa #353 · …The cause cannot be determined from the given premise as there is no information about the meal's temperature. The answer is that there's no information provided to conclude whether the meal was cold or spicy.

## deepseek-r1-7b_vanilla (1 unanswered of 176)

- **empty** · copa #90 · (no output)

## gemma4-e4b_cot (49 unanswered of 176)

- **no_choice** · causalprobe2026-e #1 · …cman "recommended the crew for the honor, and Donald Trump selected them." 4. **Match the facts:** The medal was given *because* of the successful, record-breaking mission, which led to the recommendation and selection.
- **no_choice** · causalprobe2026-e #2 · …r doesn't say seabird deaths caused the proposal). * Choice 2 is not mentioned in the text (no mention of avian flu). * Choice 4 contradicts the letter's main warning (the letter warns of a "serious threat").
- **no_choice** · causalprobe2026-e #8 · …racter's command (2). His goal is to maintain the rigid status quo, which means he is afraid of the progress the color symbolizes. Choice 4 describes a potential *result* of his actions, not the *reason* he started them.

## glm4-9b_cot (6 unanswered of 176)

- **no_choice** · causalprobe2026-e #37 · …r of incidents is likely higher than the number the observatory is able to document. The other options do not directly address the method of data collection, which is the primary reason for the potential underestimation.
- **no_choice** · causalprobe2026-e #56 · …sed companies to design dark patterns, which is a reverse causation that is not supported by the study's findings. The study indicates that the use of dark patterns is a cause of the high breach rate, not a result of it.
- **no_choice** · causalprobe2026-e #62 · …cular AI system domestically, this would not prevent the AI from being developed or misused in other countries, indicating that the issue is not just a domestic one but an international concern that requires cooperation.

## gpt-5.4-nano_cot (2 unanswered of 176)

- **no_choice** · causalprobe2026-e #20 · …ithout proper eye protection can cause serious retinal damage **because the reduced glare during the eclipse tricks people into staring at it longer than they normally would, overriding the natural reflex to look away**.
- **no_choice** · causalprobe2026-e #38 · …ween the English and French versions of the migration memorandum**—the **English text included an extra phrase committing France to accept returned Channel migrants**, which was not clearly present in the French version.

## llama3.2-3b-forced_cot (1 unanswered of 176)

- **no_choice** · causalprobe2026-e #25 · …rectly at the sun during a solar eclipse. However, the article does provide a general explanation: the sun's radiation remains strong enough to silently damage the eyes, even when the sun appears dimmer. Final answer: 0

## llama3.2-3b_cot (11 unanswered of 176)

- **no_choice** · causalprobe2026-e #25 · …radiation remains strong enough to silently damage the eyes, even when the sun appears dimmer during an eclipse. This answer is not among the options provided, but it is the correct explanation according to the article.
- **no_choice** · causalprobe2026-e #31 · …is not mentioned in the context. Based on the information provided, the most likely reason for the case against Tulisa Contostavlos ultimately collapsing is that Mahmood was found to have lied in his pre-trial evidence.
- **no_choice** · causalprobe2026-e #43 · …t actually happened; B&Q did not already have stoma-friendly toilets before the campaign. * Option 4 is also incorrect; the article does not mention B&Q closing its disabled toilets due to complaints from stoma patients.

## llama3.2-3b_vanilla (1 unanswered of 176)

- **no_choice** · causalprobe2026-e #16 · …3. Because Iraq's oil-export revenues had nearly collapsed due to the US-Israeli war on Iran, leaving state coffers empty.

## qwen3.5-4b-forced_cot (7 unanswered of 176)

- **empty** · copa #33 · (no output)
- **empty** · copa #782 · (no output)
- **error** · copa #345 · …js" lang="en-US"> <!--<![endif]--> <head> <title>runpod.net | 524: A timeout occurred</title> <meta charset="UTF-8" /> <meta http-equiv="Content-Type" content="text/html; charset=UTF-8" /> <meta http-equiv="X-UA-Compati
- **error** · copa #991 · …js" lang="en-US"> <!--<![endif]--> <head> <title>runpod.net | 524: A timeout occurred</title> <meta charset="UTF-8" /> <meta http-equiv="Content-Type" content="text/html; charset=UTF-8" /> <meta http-equiv="X-UA-Compati
- **empty** · copa #907 · (no output)
- **error** · copa #371 · …js" lang="en-US"> <!--<![endif]--> <head> <title>runpod.net | 524: A timeout occurred</title> <meta charset="UTF-8" /> <meta http-equiv="Content-Type" content="text/html; charset=UTF-8" /> <meta http-equiv="X-UA-Compati

## qwen3.5-4b_cot (6 unanswered of 176)

- **empty** · copa #914 · (no output)
- **empty** · copa #33 · (no output)
- **empty** · copa #782 · (no output)

## qwen3.5-4b_vanilla (16 unanswered of 176)

- **empty** · causalprobe2026-e #26 · (no output)
- **empty** · causalprobe2026-e #39 · (no output)
- **empty** · causalprobe2026-e #55 · (no output)
