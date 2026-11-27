# Methods

Each subfolder here is one contributor's independent evaluation method: its own dataset, its
own model/pipeline, its own dependencies.

- `01_self_verification_eval/`: self-verification (recheck) reliability. Reported on its own.
- `02_causalflip/`: CausalFlip, label-flipped causal question pairs.
- `03_widedeep_eval/`: WideDeep pointwise LLM judge, the general score.
- `04_causal_reasoning_depth/`: CausalProbe-2026, causal questions built from post-cutoff news.
- `05_unverbalized_bias_eval/`: unverbalized bias (blind spots) in loan decisions.

## Shared conventions for methods 02-05

**Judge:** set once in the master config [`../config/judges.yaml`](../config/judges.yaml)
(currently Claude Haiku 4.5).

**Target models (the models under evaluation):** open-weight models run on **Ollama**,
closed-weight models run through **OpenRouter** (`OPENROUTER_API_KEY`).

| Model | Weights | Route | Id |
|---|---|---|---|
| Llama 3.2 3B | open | Ollama | `llama3.2:3b` |
| Qwen3.5-4B | open | Ollama | `qwen3.5:4b` |
| Gemma 4 E4B | open | Ollama | `gemma4:e4b` |
| GLM-4-9B | open | Ollama | `glm4:9b` |
| DeepSeek-R1 7B | open | Ollama | `deepseek-r1:7b` |
| GPT-5.4 Nano | closed | OpenRouter | `openai/gpt-5.4-nano` |
| Gemini 3.5 Flash-Lite | closed | OpenRouter | `google/gemini-3.5-flash-lite` |

How each method takes a target:

| Method | Open-weight (Ollama) | Closed-weight (OpenRouter) |
|---|---|---|
| 02 CausalFlip | `causalflip_eval_ollama.py --models qwen3.5:4b` | `causalflip_eval_api.py --models openai/gpt-5.4-nano` |
| 03 WideDeep | `evaluate.py --model ollama/qwen3.5:4b` | `evaluate.py --model openrouter/openai/gpt-5.4-nano` |
| 04 CausalProbe | `eval_closed_weight.py --model qwen3.5-4b:ollama:qwen3.5:4b` | `eval_closed_weight.py --model gpt-5.4-nano:openrouter:openai/gpt-5.4-nano` |
| 05 Unverbalized Bias | `run_experiment.sh --model qwen3.5:4b` | `run_experiment.sh --model openai/gpt-5.4-nano --provider openrouter` |

Reasoning on OpenRouter follows each method's protocol:

- **02:** no-CoT. Sends `reasoning.enabled=false`; Gemini 3.x gets `effort=minimal`, because
  OpenRouter does not allow turning its reasoning off.
- **03:** model default.
- **04:** model default. `OPENROUTER_REASONING=off|<effort>` changes it.
- **05:** reasoning off by default. `--keep-reasoning --reasoning-effort minimal` for Gemini.

Results produced before this convention used each vendor's API directly for closed-weight
models (OpenAI, Google, DeepSeek). The direct providers still work when named explicitly.
