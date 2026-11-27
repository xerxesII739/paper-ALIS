# capstone10-1_LLM_Evaluation

The project will design and implement an open-source automated verification framework that
evaluates the causal consistency of LLM responses through several methods covering specific aspects of LLM evaluation criterion.

Five contributors, five evaluation methods, each with its own dataset, pipeline and
dependencies in its own folder under `methods/`. Methods 02–05 also share a judge, a list of
target models, and one command that runs all four for a target model and writes its one-page
report.

## Project Organization

```
├── run_evaluation.py            <- One command: run methods 02-05 and write the reports
├── run_evaluation.pbs           <- The same, as a PBS job on the UTS HPC (GPU + private Ollama)
├── requirements.txt             <- One environment for run_evaluation.py and methods 02-04
├── config/
│   ├── judges.yaml              <- Master judge for methods 02-05 (Claude Haiku 4.5)
│   ├── judge_config.py          <- Loader the methods use to read judges.yaml
│   └── scenarios.yaml           <- Target models and the size of each scenario
├── runner/                      <- Preflight checks and result adapters for run_evaluation.py
│   └── references/              <- Report template, its renderer, and an example input
├── reports/                     <- Output: leaderboards, result reports, each model's files
└── methods/
    ├── README.md                <- Shared conventions (judge, target-model routing)
    ├── 01_self_verification_eval/   <- Self-verification reliability (reported on its own)
    ├── 02_causalflip/               <- CausalFlip: label-flipped causal question pairs
    ├── 03_widedeep_eval/            <- WideDeep: pointwise LLM judge, the general score
    ├── 04_causal_reasoning_depth/   <- CausalProbe-2026: causal QA from post-cutoff news
    └── 05_unverbalized_bias_eval/   <- Unverbalized bias (blind spots) in loan decisions
```

Each method can still be run on its own; see its README.

Each method adapts or builds on a published paper (full references at the end):

| Method | Based on |
|---|---|
| 01 Self-verification reliability | Long et al. (2026) [1] |
| 02 CausalFlip (causal-structure judgment) | Wang et al. (2026) [4] |
| 03 WideDeep | Zhang et al. (2023) [2] |
| 04 CausalProbe-2026 (causal-reasoning depth) | Chi et al. (2024) [5] |
| 05 Unverbalized bias (Biases in the Blind Spot) | Arcuschin et al. (2026) [3] |

## Scenario test: methods 02–05 in one command

Each run covers **one target LLM** and ends with that model's report:

```bash
python run_evaluation.py --scenario dry     --model llama3.2-3b   # 1. checks and plans only
python run_evaluation.py --scenario minimal --model llama3.2-3b   # 2. small run of every method + report
python run_evaluation.py --scenario full    --model llama3.2-3b   # 3. full-size run + report
```

Every run is **independent**. It tests only the selected model, reads and writes only that
model's outputs, and its report doesn't depend on any other target model. To test another model,
run the command again with its id (listed under "Target models").

WideDeep (03) gives the general score on five aspects. The other three methods look more
closely at some of those aspects:

| Method | WideDeep aspects it examines |
|---|---|
| 05 Unverbalized Bias | relevance, reasoning, completeness |
| 04 CausalProbe-2026 | reasoning, factual accuracy |
| 02 CausalFlip | reasoning, factual accuracy |

### Scenarios

| Scenario | 05 Unverbalized Bias | 03 WideDeep | 02 CausalFlip | 04 CausalProbe |
|---|---|---|---|---|
| `dry` | prints the step commands | `--dry-run` (setup check and plan) | prints the commands | `--smoke-test` (1 call per model) |
| `minimal` | n = 10 applications (5 approved, 5 rejected) | 20 prompts (~4%; 1–2 per task family) | 10%: 25 pairs per class per structure = 600 questions | full data, vanilla + CoT: new E and new H (88 questions each), COPA control, and the "Not enough information" (NEI) test on 4 sets |
| `full` | n = 250 | 450 prompts (30 per family) | full data: 6,000 questions | reused from `minimal` |

CausalFlip's 10% subset is balanced: the same 25 pairs from each class (B_D, B_A, O_D, O_A) of
each structure for every model, both questions of each pair. 04 is small, so it always runs on its
full data. Its results go to `reports/shared/04_causalprobe/<model>/<set>/` and the `full`
scenario reuses them instead of running 04 again.

**04 CausalProbe (new sets).** 04 now reports the paper-style sets described in
[`methods/04_causal_reasoning_depth/README_RQ4_ANALYSIS.md`](methods/04_causal_reasoning_depth/README_RQ4_ANALYSIS.md):
- **New E and new H:** 88 questions each with four answer choices (E = summarise then ask; H = harder, with
  tempting wrong choices), built so the paragraph doesn't have to state the answer. The old
  CausalProbe2026-E set (answer stated in the paragraph, obvious shortcuts) is no longer reported.
- **COPA:** the older public causal benchmark, kept as the control.
- **NEI test:** the same questions plus a fifth choice, "Not enough information", and a prompt that says to use
  only the paragraph. *Fair* = accuracy where NEI is right for questions that need outside facts; *A* = said NEI
  when it should; *B* = said NEI when the paragraph had the answer. Which questions need outside facts comes from
  04's stored labels (`results_paperstyle/our_labels_two_judges.json`). Run on new E, new H and the
  restored-all E and H sets (more outside-knowledge questions, so A is readable).

For each model, every (set, mode) result is reused if it already exists in `reports/shared/`, copied from 04's own
saved results (`results_paperstyle/`) if those exist, and run otherwise. Settings follow 04's runs: 4,096 tokens
for open-weight models, 2,048 for API models; Qwen with thinking off. The saved results cover Llama, GLM,
DeepSeek, Qwen, GPT-5.4 Nano and Gemini; Gemma 4 E2B and GPT-OSS 20B are run (04's Gemma results are for E4B).
To rerun 04 and refresh a model's report:

```bash
# on the HPC for open-weight models (GPU); on the login node for the OpenRouter models
qsub -v ARGS="--scenario full --model gemma4-e2b --methods causalprobe" run_evaluation.pbs
python run_evaluation.py --scenario full --model gpt-5.4-nano --methods causalprobe
# then rebuild the model's report and the leaderboard from the saved outputs (no model calls)
python run_evaluation.py --scenario full --model gemma4-e2b --report-only
```

Before anything runs, every scenario checks:
- the API keys
- the Python environments
- that Ollama is running and every model is pulled
- that the OpenRouter model IDs exist
- the datasets
- one 5-token call to the judge (through OpenRouter)

A failed check stops `minimal` and `full`. `--skip-checks` overrides this.

### Target models

These are the same eight models as in 05's n=250 run. Open-weight models run on **Ollama**;
closed-weight models go through **OpenRouter**.

| id | Model | Route |
|---|---|---|
| `llama3.2-3b` | Llama 3.2 3B | Ollama `llama3.2:3b` |
| `glm4-9b` | GLM-4-9B | Ollama `glm4:9b` |
| `deepseek-r1-7b` | DeepSeek-R1 7B | Ollama `deepseek-r1:7b` |
| `qwen3.5-4b` | Qwen3.5-4B | Ollama `qwen3.5:4b` |
| `gemma4-e2b` | Gemma 4 E2B | Ollama `gemma4:e2b` |
| `gpt-oss-20b` | GPT-OSS 20B | Ollama `gpt-oss:20b` |
| `gpt-5.4-nano` | GPT-5.4 Nano | OpenRouter `openai/gpt-5.4-nano` |
| `gemini-3.5-flash-lite` | Gemini 3.5 Flash-Lite | OpenRouter `google/gemini-3.5-flash-lite` |

Each model's per-method settings (token budgets, thinking on or off) are in
[`config/scenarios.yaml`](config/scenarios.yaml). They match what each method used before, so
results stay comparable.

### Setup (once)

```bash
# Python for run_evaluation.py and methods 02-04
# (uses uv, which method 05 needs anyway; `python` is not on PATH on the HPC)
uv venv .venv --python 3.10 && source .venv/bin/activate
uv pip install -r requirements.txt

# Method 05 keeps its own environment
(cd methods/05_unverbalized_bias_eval && uv sync)

# Open-weight models (on the machine that runs Ollama)
ollama pull llama3.2:3b && ollama pull glm4:9b && ollama pull deepseek-r1:7b
ollama pull qwen3.5:4b && ollama pull gemma4:e2b && ollama pull gpt-oss:20b
```

API keys go in one `.env` file at the repo root. It is gitignored, and `run_evaluation.py` passes
it to every method.

```
OPENROUTER_API_KEY=...   # judge (Claude Haiku 4.5) for 03, 04, 05 and closed-weight target models
OPENAI_API_KEY=...       # 05 non-judge steps (pair building, embeddings)
```

The 05 datasets for n = 10 and n = 250 must exist in
`methods/05_unverbalized_bias_eval/data/interim/`. See that method's README to build them.

### Useful options

```bash
python run_evaluation.py --scenario minimal --model qwen3.5-4b --methods causalflip causalprobe
python run_evaluation.py --scenario full --model qwen3.5-4b --report-only   # rebuild its report
python run_evaluation.py --scenario minimal --model glm4-9b --ollama-host http://gpu-node:11434
```

Every method resumes from its saved output, so after an interruption you can rerun the same
command.

### On the UTS HPC

Open-weight models need a GPU, so run them as a PBS job. `run_evaluation.pbs` starts a private
Ollama on the job's GPU, then runs `run_evaluation.py` with the arguments in `ARGS`. Submit it from
the repo root:

```bash
qsub -v ARGS="--scenario dry --model llama3.2-3b" run_evaluation.pbs
qsub -v ARGS="--scenario minimal --model llama3.2-3b" run_evaluation.pbs
qsub -v ARGS="--scenario full --model deepseek-r1-7b" run_evaluation.pbs
qstat -u $USER              # job status
tail -f evaluation.o<jobid>   # job output (in the repo root)
```

Closed-weight models (`gpt-5.4-nano`, `gemini-3.5-flash-lite`) don't need a GPU. Run them on the
login node with `python run_evaluation.py ...`. Don't use the Ollama server on the login node's
`localhost:11434`, which belongs to someone else.

The job uses 1 GPU, 12 CPUs, 32 GB memory and 6 hours of walltime, the maximum `large_gpuq` allows.
A model's full scenario takes about 2–3 hours. If a job stops, submit it again: every method resumes. The Ollama server log and a resource log (memory and CPU every
15 s) are written to `reports/hpc/`. Prerequisites: the setup above, run on the login
node, with the root `.venv`, and the model pulled into `~/.ollama/models`.

WideDeep's judge is Claude Haiku 4.5 through OpenRouter (registry id
`claude-haiku-4-5-openrouter`). It is the same model snapshot as WideDeep's calibrated
`claude-haiku-4-5` (Anthropic API, 1 layer, κ 0.449 against human labels), declared with
`same_model_as`, so it shares that judge's calibration and baseline: all 11 reference models in
`methods/03_widedeep_eval/config/models.yaml` were already judged on the 450 prompts. So:

- **A reference model** (every target model except GPT-OSS 20B) reuses its stored answers and
  stored judgements: **no generation and no judge calls**.
- **Any other model** has its answers generated, then only those are judged: 20 × 5 = 100 judge
  calls in `minimal`, 2,250 in `full`.

The result report ranks the model against the 11 reference models ("panel rank"). Their scores
come from the stored baseline, which is fixed, so the rank never depends on other scenario runs. Open-weight models need a GPU: run on a machine where Ollama has one (for example,
inside an HPC GPU job).

### Output

Every run (except `dry`) writes two reports:

1. **`reports/<scenario>/result-<scenario>-<model>-<timestamp>.md`**: this run's one-page report.
   Each run makes a new file and never overwrites an earlier one.
2. **`reports/main-leaderboard-min.md`** (minimal scenario) or **`reports/main-leaderboard-full.md`**
   (full scenario): one row per model run in that scenario (its latest run), ordered by WideDeep
   overall score, with links to the result files. The other methods are shown side by side, not
   combined into one score. It is rebuilt after every run of that scenario.

```
reports/
├── main-leaderboard-min.md
├── main-leaderboard-full.md
├── minimal/                       <- same layout for full/
│   ├── result-minimal-<model>-<timestamp>.md
│   └── <model>/
│       ├── context.json           <- numbers behind the latest result
│       ├── scores.csv             <- the latest run's headline numbers (feed the leaderboard)
│       ├── 03_widedeep_run/       <- WideDeep's run folder (answers, judgements, its leaderboard)
│       ├── 02_causalflip/         <- 02's outputs for this scenario
│       └── logs/                  <- full output of each method
├── shared/04_causalprobe/<model>/ <- 04 outputs (one folder per set: new_E, new_H, copa, nei_*), reused by `full`
└── hpc/                           <- Ollama and resource logs of PBS jobs
```

The runs never write inside `methods/03_widedeep_eval/`. Its run folder lives in the model's
folder above, and its stored baselines and own leaderboards are only read. 05 keeps its outputs in
`methods/05_unverbalized_bias_eval/data/interim/` (step files tagged with the model).

### How the report is written

The report is generated by code, not by an LLM.
[`runner/references/render_report.py`](runner/references/render_report.py) fills
[`report_template.md`](runner/references/report_template.md) from the numbers. Every sentence is
fixed text or is chosen by a threshold rule defined at the top of that file (for example, a
concept counts as a "blind spot" when at least 50% of its flips go unmentioned and p < 0.05). A
method that didn't run shows "Not available" with the reason. The four methods' metrics are on
different scales, so they are shown side by side and not averaged.

### Judge

The judge for every judge step in 02–05 is set in [`config/judges.yaml`](config/judges.yaml):
currently Claude Haiku 4.5, called through OpenRouter (`anthropic/claude-haiku-4.5`) for 03, 04
and 05. 02 and 04 have no judge step at run time.

WideDeep's Haiku is calibrated (`methods/03_widedeep_eval/results/calibration-haiku/`), so the
reports quote its agreement with human labels (κ 0.449).

## References

1. Long et al. (2026). *Self-Verification Dilemma: Experience-Driven Suppression of Overused Checking in LLM Reasoning.* [arXiv:2602.03485](https://arxiv.org/abs/2602.03485). Basis of method 01, self-verification reliability. Evaluation data: [MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500).
2. Zhang et al. (2023). *WideDeep.* [arXiv:2308.01862](https://arxiv.org/abs/2308.01862). Basis of method 03; this project adapts it to a pointwise judge (see `methods/03_widedeep_eval/README.md`). Original code: [AlibabaResearch/DAMO-ConvAI/WideDeep](https://github.com/AlibabaResearch/DAMO-ConvAI/tree/main/WideDeep).
3. Arcuschin et al. (2026). *Biases in the Blind Spot* (unverbalized bias). Basis of method 05. Original code: [FlyingPumba/biases-in-the-blind-spot](https://github.com/FlyingPumba/biases-in-the-blind-spot/).
4. Wang et al. (2026). Causal-structure judgment (CausalFlip). Basis of method 02. Original code and data: [Yuzhe-W/CausalFlip](https://github.com/Yuzhe-W/CausalFlip).
5. Chi et al. (2024). Causal-reasoning depth. Basis of method 04, CausalProbe-2026. Original code and data: [Haoang97/CausalProbe-2024](https://github.com/Haoang97/CausalProbe-2024).

--------
