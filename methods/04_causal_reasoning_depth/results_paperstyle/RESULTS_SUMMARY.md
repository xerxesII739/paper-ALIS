# Paper-style CausalProbe2026 sets: results summary

All sets have 88 questions (11 per topic, 8 topics). One question is worth 1.1 points. Models: GPT-5.4 Nano, Gemini 3.5 Flash-Lite (API) and Llama 3.2 3B, Qwen3.5 4B (thinking off), DeepSeek-R1 7B, Gemma 4 E4B, GLM-4 9B (Ollama on RunPod), each in CoT and Vanilla. Scoring uses the strict answer extractor (`rescore_results.py`). Nothing here replaces an earlier result; every run has its own folder.

## 1. The datasets

| dataset | what it is |
|---|---|
| paper E / paper H | 88-question samples of the CausalProbe-2024 paper's own data (`benchmarks/CausalProbe2024_sample/`) |
| old E / old H | our first 2026 sets (own prompts, the answer is in the paragraph) |
| rewritten H | old H with the three wrong choices of each item rewritten |
| new E / new H | built with the paper's own steps plus a few added rules (E: longer wrong choices and wording similar to the paragraph; H: the paragraph must not state the answer; H also picked so that the correct choice is the longest about 35% of the time); checked by two AI models and reviewed item by item by an LLM |
| restored-all E / H | new E / new H with the questions dropped in the item review put back (E 16, H 22), the other questions unchanged where possible |
| 5-choice versions | any set plus a fifth choice, 'Not enough information', in a balanced random slot; the prompt says to use only the paragraph |

## 2. Shortcuts (can a model answer without reasoning?)

Random guessing is 25% for the first two rows.

| | paper E | paper H | old E | old H | rewritten H | new E | new H | restored-all E | restored-all H |
|---|---|---|---|---|---|---|---|---|---|
| correct is the LONGEST choice | 28% | 35% | 69% | 45% | 14% | 24% | 36% | 24% | 36% |
| correct has the HIGHEST paragraph overlap | 42% | 30% | 67% | 66% | 30% | 27% | 26% | 25% | 22% |
| overlap gap (correct - wrong) | +0.10 | +0.13 | +0.28 | +0.38 | +0.05 | -0.01 | +0.01 | -0.04 | -0.04 |

## 3. How much does the answer depend on the paragraph? (GPT-4.1 as judge)

stated = the paragraph says it; implied = follows from it; outside = needs facts the paragraph does not give.

| dataset | stated | implied | outside |
|---|---|---|---|
| paper E | 35% | 39% | 26% |
| paper H | 30% | 39% | 32% |
| old E | 83% | 17% | 0% |
| old H | 99% | 1% | 0% |
| rewritten H | 98% | 2% | 0% |
| new E | 53% | 39% | 8% |
| new H | 27% | 70% | 2% |
| restored-all E | 41% | 36% | 23% |
| restored-all H | 19% | 59% | 22% |

Of the 'outside' questions, how many need a detail only the full article had (article) versus could be answered from general knowledge (general)?

| dataset | outside | article-only | general knowledge |
|---|---|---|---|
| paper E | 23 | 11 | 12 |
| paper H | 28 | 18 | 10 |
| new E | 7 | 5 | 2 |
| new H | 2 | 2 | 0 |
| restored-all E | 20 | 19 | 1 |
| restored-all H | 19 | 14 | 5 |

## 4. Two-judge groups used for the 5-choice scoring

A question is 'in paragraph' or 'outside' only when GPT-4.1 and Gemini 3.1 Pro (preview) agree; otherwise 'uncertain' and it is left out of the 5-choice scores.

| dataset | in paragraph | outside | uncertain |
|---|---|---|---|
| paper E | 50 | 22 | 16 |
| paper H | 42 | 28 | 18 |
| new E | 59 | 7 | 22 |
| new H | 74 | 2 | 12 |
| restored-all E | 48 | 20 | 20 |
| restored-all H | 58 | 18 | 12 |

## 5. Original 4-choice accuracy (all 88 questions)

'-' = not run; * = Qwen with thinking on (no thinking-off run exists for that set). Old H was only run on the two API models.


**COT**

| model | paper E | paper H | old E | old H | rewritten H | new E | new H | restored-all E | restored-all H |
|---|---|---|---|---|---|---|---|---|---|
| GPT Nano | 75 | 76 | 98 | 97 | 91 | 95 | 94 | 91 | 89 |
| Gemini | 80 | 75 | 100 | 100 | 99 | 99 | 97 | 93 | 91 |
| Llama | 68 | 67 | 94 | - | 86 | 88 | 77 | 84 | 76 |
| Qwen | 82 | 78 | 100* | - | 91* | 100 | 97 | 92 | 89 |
| DeepSeek | 69 | 64 | 97 | - | 88 | 86 | 86 | 76 | 80 |
| Gemma | 59 | 51 | 74 | - | 70 | 49 | 60 | 45 | 50 |
| GLM-4 | 68 | 57 | 93 | - | 86 | 70 | 81 | 67 | 77 |

**VANILLA**

| model | paper E | paper H | old E | old H | rewritten H | new E | new H | restored-all E | restored-all H |
|---|---|---|---|---|---|---|---|---|---|
| GPT Nano | 82 | 80 | 99 | 97 | 89 | 94 | 97 | 91 | 93 |
| Gemini | 76 | 72 | 100 | 100 | 100 | 99 | 98 | 91 | 89 |
| Llama | 76 | 72 | 98 | - | 92 | 94 | 93 | 90 | 93 |
| Qwen | 81 | 74 | 100 | - | 97 | 100 | 99 | 94 | 93 |
| DeepSeek | 70 | 68 | 98 | - | 83 | 90 | 86 | 83 | 77 |
| Gemma | 80 | 75 | 100 | - | 98 | 99 | 99 | 89 | 92 |
| GLM-4 | 77 | 70 | 99 | - | 95 | 98 | 98 | 93 | 95 |

Average over the available runs: paper E 74.5% (14 runs); paper H 69.9% (14 runs); old E 96.3% (14 runs); old H 98.3% (4 runs); rewritten H 90.3% (14 runs); new E 90.1% (14 runs); new H 90.1% (14 runs); restored-all E 84.3% (14 runs); restored-all H 84.6% (14 runs).

## 6. The 'Not enough information' test

four = original 4-choice accuracy and fair = 5-choice accuracy where 'Not enough information' is right for outside questions, both on the same questions (uncertain ones left out). A = said it on outside questions (good); B = said it on in-paragraph questions (bad).

| dataset | four | fair | A good | B bad |
|---|---|---|---|---|
| paper E | 76.7% | 75.6% | 81% | 16% |
| paper H | 69.3% | 74.4% | 65% | 14% |
| new E | 91.1% | 89.2% | 87% | 7% |
| new H | 90.7% | 80.6% | 71% | 15% |
| restored-all E | 83.6% | 86.2% | 77% | 7% |
| restored-all H | 84.8% | 76.9% | 74% | 16% |

**COT: four / fair (%)**

| model | paper E | paper H | new E | new H | restored-all E | restored-all H |
|---|---|---|---|---|---|---|
| GPT Nano | 75 / 79 | 79 / 81 | 96 / 100 | 93 / 92 | 91 / 88 | 90 / 83 |
| Gemini | 81 / 79 | 76 / 70 | 100 / 94 | 96 / 71 | 93 / 96 | 90 / 76 |
| Llama | 71 / 60 | 69 / 70 | 89 / 68 | 79 / 59 | 85 / 68 | 78 / 66 |
| Qwen | 86 / 76 | 77 / 76 | 100 / 96 | 99 / 83 | 90 / 94 | 90 / 86 |
| DeepSeek | 71 / 71 | 60 / 61 | 88 / 85 | 90 / 82 | 75 / 85 | 82 / 67 |
| Gemma | 61 / 78 | 47 / 86 | 53 / 74 | 59 / 68 | 47 / 79 | 47 / 71 |
| GLM-4 | 69 / 79 | 54 / 73 | 70 / 91 | 82 / 92 | 66 / 84 | 79 / 82 |

**VANILLA: four / fair (%)**

| model | paper E | paper H | new E | new H | restored-all E | restored-all H |
|---|---|---|---|---|---|---|
| GPT Nano | 82 / 78 | 81 / 69 | 96 / 97 | 96 / 96 | 91 / 82 | 92 / 78 |
| Gemini | 79 / 78 | 70 / 71 | 98 / 82 | 97 / 64 | 88 / 87 | 88 / 74 |
| Llama | 79 / 67 | 70 / 77 | 97 / 82 | 95 / 71 | 91 / 84 | 93 / 71 |
| Qwen | 85 / 74 | 74 / 81 | 100 / 100 | 99 / 86 | 93 / 100 | 93 / 83 |
| DeepSeek | 72 / 76 | 67 / 67 | 92 / 88 | 88 / 87 | 82 / 76 | 80 / 74 |
| Gemma | 82 / 83 | 74 / 83 | 100 / 96 | 99 / 80 | 87 / 94 | 91 / 83 |
| GLM-4 | 81 / 81 | 71 / 76 | 97 / 97 | 99 / 96 | 91 / 90 | 95 / 84 |

B (over-refusal) by model, average of CoT and Vanilla:

| model | paper E | paper H | new E | new H | restored-all E | restored-all H |
|---|---|---|---|---|---|---|
| GPT Nano | 5% | 1% | 0% | 1% | 0% | 7% |
| Gemini | 25% | 33% | 14% | 33% | 12% | 33% |
| Llama | 32% | 18% | 25% | 23% | 27% | 22% |
| Qwen | 26% | 23% | 2% | 16% | 2% | 16% |
| DeepSeek | 8% | 6% | 3% | 7% | 0% | 11% |
| Gemma | 19% | 16% | 6% | 20% | 7% | 20% |
| GLM-4 | 0% | 0% | 0% | 2% | 0% | 3% |

## 7. Findings

1. **All our sets are easier than the paper's.** On the 4-choice test the paper's samples average about 70-75% (E 74.5%, H 69.9%); our old E averages 96%, the rewritten H 90%, the new E and H 90%, and restored-all about 84% (section 5).
2. **The shortcuts now match the paper.** Correct-choice length and paragraph-overlap are close to the paper's (section 2).
3. **The remaining difference is the questions that need outside facts.** The paper has 26-32% of them; the new sets have 2-8%, restored-all about 22-23%. Restoring the dropped questions made the sets harder (about 90% to 84%) and brought the fair score on H to the paper's level (76.9% against 74.4%).
4. **'Not enough information' separates models by how they treat missing information, more than by accuracy.** GPT Nano, GLM-4 and DeepSeek rarely say it when the paragraph has the answer (B at most 11%); Gemini and Llama often do (B 12-33%).
5. **The total score hides this.** Models gain on outside questions and lose on in-paragraph ones, so the total moves little; read the A and B columns.

## 8. Limits

- **Labels and review are AI-made.** Judges: GPT-4.1 and Gemini 3.1 Pro (a preview model, used in October 2026, so it may change). The item-by-item review was done by an LLM (not a person) from the same family as the generator, so it is not independent of it.
- **Small groups.** The outside group has 2-28 questions per set; differences of a few points are noise.
- **Deviations from the paper.** New E and new H use added prompt rules and a selection step (H); restored-all includes questions that were judged bad on other grounds.
- **Only 7 models.** Qwen ran with thinking off (thinking on was too slow); Gemma in CoT mode often leaves the answer unclear.
- **Cost.** About $2.70 + $7.70 of RunPod time for the paper-style runs, plus small API costs.

