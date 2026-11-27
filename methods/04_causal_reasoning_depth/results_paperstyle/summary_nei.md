# NEI experiment: summary (7 models x 2 modes, 88 items per dataset)

four = original 4-choice accuracy; fair = 5-choice accuracy with 'Not enough information' right for outside questions;
A = said it on outside questions (good); B = said it on in-paragraph questions (bad). Uncertain questions left out.

## Average over the 14 runs

| dataset | questions (in / outside / uncertain) | four | fair | A good | B bad |
|---|---|---|---|---|---|
| paper E | 50 / 22 / 16 | 76.7% | 75.6% | 81% | 16% |
| paper H | 42 / 28 / 18 | 69.3% | 74.4% | 65% | 14% |
| new E | 59 / 7 / 22 | 91.1% | 89.2% | 87% | 7% |
| new H | 74 / 2 / 12 | 90.7% | 80.6% | 71% | 15% |
| restored-all E | 48 / 20 / 20 | 83.6% | 86.2% | 77% | 7% |
| restored-all H | 58 / 18 / 12 | 84.8% | 76.9% | 74% | 16% |

## Fair score by model (average of CoT and Vanilla)

| model | paper E | paper H | new E | new H | restored-all E | restored-all H |
|---|---|---|---|---|---|---|
| gpt-5.4-nano | 78% | 75% | 98% | 94% | 85% | 80% |
| gemini-3.5-flash-lite | 78% | 71% | 88% | 68% | 91% | 75% |
| llama3.2-3b | 63% | 74% | 75% | 65% | 76% | 68% |
| qwen3.5-4b-nothink | 75% | 79% | 98% | 84% | 97% | 84% |
| deepseek-r1-7b | 74% | 64% | 86% | 84% | 81% | 70% |
| gemma4-e4b | 81% | 84% | 85% | 74% | 87% | 77% |
| glm4-9b | 80% | 74% | 94% | 94% | 87% | 83% |

## B (bad: said 'Not enough information' when the paragraph had the answer), by model (average of CoT and Vanilla)

| model | paper E | paper H | new E | new H | restored-all E | restored-all H |
|---|---|---|---|---|---|---|
| gpt-5.4-nano | 5% | 1% | 0% | 1% | 0% | 7% |
| gemini-3.5-flash-lite | 25% | 33% | 14% | 33% | 12% | 33% |
| llama3.2-3b | 32% | 18% | 25% | 23% | 27% | 22% |
| qwen3.5-4b-nothink | 26% | 23% | 2% | 16% | 2% | 16% |
| deepseek-r1-7b | 8% | 6% | 3% | 7% | 0% | 11% |
| gemma4-e4b | 19% | 16% | 6% | 20% | 7% | 20% |
| glm4-9b | 0% | 0% | 0% | 2% | 0% | 3% |
