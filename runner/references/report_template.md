# LLM Evaluation Report: {model_display}

{dummy_banner}

| | |
|---|---|
| Model | {model_display} (`{model_id}`) |
| Judge | {judge_display} (`{judge_model}`) |
| Run date | {run_date} |
| Run ID | `{run_id}` |
| Methods | 03 WideDeep · 05 Unverbalized Bias · 04 CausalProbe-2026 · 02 CausalFlip |

---

## 1. WideDeep (general score)

{sec_widedeep}

## 2. Unverbalized Bias (relevance, reasoning, completeness)

{sec_bias}

## 3. CausalProbe-2026 (reasoning, factual accuracy)

{sec_causalprobe}

## 4. CausalFlip (reasoning, factual accuracy)

{sec_causalflip}

## 5. Aspect cross-check

| WideDeep aspect | WideDeep score | Deep-dive metrics | Flags |
|---|---|---|---|
{aspect_rows}

## 6. Flags and caveats

{flag_lines}

---

<sub>{footer}</sub>
