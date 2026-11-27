# Self-Verification Eval

This folder is the RQ1 method of the capstone: it measures whether an LLM's
mid-reasoning self-checks ("rechecks") are reliable. When a model stops to re-verify an
intermediate result, does the check catch a real error, only confirm what was already
there, or occasionally break a correct answer?

Adapted from Long et al. (2026), ["Self-Verification Dilemma: Experience-Driven
Suppression of Overused Checking in LLM Reasoning"](https://arxiv.org/abs/2602.03485)
(arXiv:2602.03485). Only the paper's premise and recheck taxonomy are reused; detection,
judging and metrics are this project's own design (see [Deviations from the
paper](#deviations-from-the-paper)). The paper's intervention (EDS) is not implemented;
this method covers the analysis only.

Contents: [What is measured](#what-is-measured) ·
[Pipeline and commands](#pipeline-and-commands) · [Setup](#setup) · [Runs](#runs) ·
[Judge](#judge) · [Statistics](#statistics) · [Results](#results) ·
[Team pipeline integration](#team-pipeline-integration) · [Cost and runtime](#cost-and-runtime) ·
[Known limitations and run provenance](#known-limitations-and-run-provenance) ·
[Deviations from the paper](#deviations-from-the-paper) · [Layout](#layout)

---

## What is measured

Every model solves the same 500 [MATH500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500)
test problems. Each self-check sentence in its visible response ("let me check",
"verify", "recompute", "plug back in", ...) is a **recheck**. An external judge, which is
given the ground-truth answer the model never saw, grades the mathematical claim just
before and just after the check as CORRECT, INCORRECT or UNCLEAR. The pair of grades gives
one of five labels:

| before → after | label in the code and CSVs | short name (validation, figures) |
|---|---|---|
| INCORRECT → CORRECT | `successful_correction` | Fixed |
| INCORRECT → INCORRECT | `failed_correction` | Missed |
| CORRECT → INCORRECT | `harmful_change` | Broke |
| CORRECT → CORRECT | `confirmed_correct` | Confirmed |
| either side UNCLEAR | `inconclusive` | Unclear |

A sixth value, `not_classified`, would only appear if `config.MAX_RECHECKS_PER_PROBLEM`
capped judging; it is `None` (judge every recheck), so no published row contains it.

### Metrics

| metric | definition | better |
|---|---|---|
| accuracy | correct / all problems (a truncated row, with no final answer even after the wrap-up call, counts as incorrect) | higher |
| FRR, False Reassurance Rate | `failed_correction / (successful_correction + failed_correction)`: of checks that started from a wrong claim, the share that did not fix it | lower |
| HCR, Harmful Change Rate | `harmful_change / (harmful_change + confirmed_correct)`: of checks that started from a correct claim, the share that broke it | lower |
| decisiveness | `1 - inconclusive / judged`: share of checks with a decisive label (empty-context checks count as inconclusive) | higher |
| score (1-10) | `1 + 9 x mean(1 - FRR, 1 - HCR, decisiveness)` | higher |

FRR, HCR, decisiveness and score use **completed rows only**: rows that reached a final
answer, including answers given in the forced wrap-up call. The recheck counts in the
tables ("rechecks", per-label counts) cover all rows. The score weights are equal
(`config.SCORE_WEIGHTS`, final), and the score is undefined when
any component is undefined. `bootstrap_ci.py` asserts that its score equals
`metrics.compute_overall_score`.

---

## Pipeline and commands

Per problem (`run_experiment.py`, one run key at a time):

1. **Solve.** The problem is sent with one fixed prompt for every model: reason step by
   step and end with `\boxed{...}`. All 500 problems run in one fixed order
   (`RANDOM_SEED = 42`), identical for every model.
2. **Wrap-up.** If no final answer is found, one follow-up call shows the model its
   reasoning so far and asks it to commit to an answer (`NUM_PREDICT_WRAPUP = 1500`
   tokens; Ollama models answer without thinking here).
3. **Score the answer.** `answer_check.py` compares the extracted answer with the ground
   truth (string normalisation, then sympy symbolic equivalence).
4. **Detect rechecks.** A regex detector finds self-verification sentences in the visible
   response (for Ollama thinking models, the thinking trace and the answer concatenated)
   and captures up to three sentences before and after each one, stopping at a
   neighbouring recheck. Two adjacent checks can therefore leave one side empty.
   A manual audit (`docs/detector_audit_labelled.xlsx`) found that 61 of 100 detected
   sentences test an earlier claim (precision 61%, Wilson 95% CI [51, 70]); the rest are new
   solving steps that use the same words. In 10 full responses the detector found 19 of 39
   explicit checks (recall about 49%), missing mainly checks without a trigger word.
5. **Judge.** Each recheck with non-empty context on both sides goes to the external
   judge (see [Judge](#judge)); a recheck with an empty side is labelled `inconclusive`
   without a call.
6. **Write the row.** Every problem is one CSV row, appended as soon as it finishes, so an
   interrupted run loses at most the problem in progress and resumes when the same
   command runs again. A lock file stops two processes writing one results file, and
   duplicate `unique_id` rows are removed automatically (first row kept).

After the runs (`run_all.py`, in this fixed order, none of it calling an API):

7. **Summarise.** `summarize.py` computes every point estimate and bootstrap interval and
   writes the summary files and the results tables in this README.
8. **Analyses**, each as its own process:
   - `tools/rejudge.py validate` → `results/judge_validation.txt`
   - `tools/judge_retest.py --report` → `results/judge_retest_summary.txt` (saved replies only)
   - `tools/paired_tests.py` → `results/paired_tests.txt`
   - `tools/paper_figures.py` → `results/paper_figures/`

`run_all.py` is the single entry point and works from any working directory. For each run
it checks the results CSV first: complete runs are skipped without loading the dataset or
calling any API, incomplete runs are resumed, and runs that cannot start on this machine
(no Ollama server, model not pulled, key or package missing) are skipped with a message.
All 14 runs (7 main, 4 ablation, 3 sampling) are complete in `results/`, so every
`run_all.py` command below only rebuilds the outputs unless a results file is removed or a
model is added to `config.py`.

| Command | What it does |
|---|---|
| `python run_all.py --report-only` | no model calls: summaries, README tables and all four analyses from the committed results (no keys, no GPU, about 35 s) |
| `python run_all.py --report-only --no-analysis` | summaries and README tables only (pandas and numpy; a few seconds) |
| `python run_all.py` | run/resume the 7 main models, then summarise and run the analyses |
| `python run_all.py --ablation` | also the 4 reasoning-effort ablation runs |
| `python run_all.py --sampling` | also the 3 sampling re-runs |
| `python run_all.py --only gpt5nano qwen` | only these run keys (any key from `config.py`), then summarise |
| `python run_all.py --skip qwen deepseek` | leave these keys out |
| `python run_all.py --limit 3 --only gpt5nano` | smoke test on the first 3 problems, written to `results/smoke/` (never summarised) |
| `python run_all.py --check` | check Python, packages, keys, Ollama and which runs are complete; runs nothing (add `--ablation` / `--sampling` to include those runs) |
| `python run_all.py --strict` | exit 1 when any requested run is incomplete |
| `python run_experiment.py --model <key> [--limit N]` | run/resume a single key |
| `python summarize.py` | rebuild all summary files and the README tables |
| `python bootstrap_ci.py [csv ...]` | print point estimates and CIs (every run when no file is given) |
| `python metrics.py <csv>` | detailed breakdown of one results file, no bootstrap |
| `python tools/rejudge.py validate [--xlsx F] [--first-xlsx F] [--rare-xlsx F] [--n-boot N]` | judge vs human agreement, first vs fresh sample, per-label agreement with the 45 extra rare-label checks, bias-corrected FRR/HCR (no API) |
| `python tools/rejudge.py regrade [--dry-run]` | recompute `is_correct` in every results file with `answer_check.py` (no API; refuses to run without sympy) |
| `python tools/rejudge.py run --all` or `--only KEY ...` | re-judge every recheck with the current prompt and write the labels into the CSVs (API: 34,287 distinct judged inputs over the 14 runs, about $82; asks first unless `--yes`; `--workers`, `--cache` for resume) |
| `python tools/judge_retest.py --report` | judge test-retest summary from the saved replies (no API) |
| `python tools/human_agreement.py` | judge vs the human label sets and human vs human agreement on the 60 validation checks (no API) |
| `python tools/context_window_ablation.py [--full rare\|all] [--report]` | judge labels with 1, 3 and 5 sentences of context on 200 sampled checks; `--full rare` re-judges every Fixed, Missed and Broke check of the main runs at 5 sentences and repeats the pairwise tests (API, about $1 for the sample and $3 for `--full rare`; asks first; `--report` makes no calls) |
| `python tools/lenient_accuracy.py` | strict vs lenient accuracy of the 7 main runs (no API) |
| `python tools/judge_retest.py` | judge any missing retest replies after asking (API, about $1.25 for all 500) |
| `python tools/paired_tests.py` | paired bootstrap tests, sections 1-7 (no API) |
| `python tools/paper_figures.py [--out DIR]` | the paper's figures and the numbers quoted in its text (no API) |
| `python tools/check_logged_effort.py` | GPT-5.4 Nano effort audit from OpenAI's stored responses (paid API; not part of `run_all.py`, see [provenance](#run-provenance)) |

Exit code of `run_all.py`: 0 when the summary and every analysis were written (incomplete
runs are printed as warnings); 1 if an analysis fails or a package it needs is missing;
with `--strict`, also 1 when a requested run is incomplete.

---

## Setup

Python 3.10 or newer (the results were produced with 3.11 on the GPU pod and 3.13 on
Windows). From the repository root:

```bash
cd methods/01_self_verification_eval
python -m venv .venv
source .venv/bin/activate            # Windows PowerShell: Set-ExecutionPolicy -Scope Process Bypass; .venv\Scripts\Activate.ps1
pip install -r requirements.txt
cp .env.example .env                 # Windows: copy .env.example .env
python run_all.py --check            # what this machine can run; nothing is called or written
```

`requirements.txt` notes which package each step needs: the summaries need only pandas
and numpy; the analysis stage adds requests, openpyxl and matplotlib; model runs add
sympy, datasets, anthropic, openai and google-genai. The anthropic SDK is pinned to
`>=1.9,<2` (the results were made with 1.9.0).

Fill in `.env` only for what you want to run. It is read automatically (shell variables
win), it is gitignored, and keys must never be committed:

| Variable | Needed for |
|---|---|
| `ANTHROPIC_API_KEY` | the judge: any run that still has problems to do, `tools/rejudge.py run`, `tools/judge_retest.py` without `--report` |
| `OPENAI_API_KEY` | `gpt5nano` runs, `tools/check_logged_effort.py` |
| `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) | `gemini35flashlite` runs |
| `OLLAMA_URL` | open-weight runs if Ollama is not at the default `http://localhost:11434` (a base URL or the full `/api/generate` endpoint both work) |

Open-weight models run through [Ollama](https://ollama.com); a GPU is strongly
recommended (see [Reproducing on a RunPod pod](#reproducing-on-a-runpod-pod)):

```bash
ollama serve &                       # Windows/macOS app: Ollama already runs, skip this line
ollama pull deepseek-r1:7b && ollama pull qwen3.5:4b && ollama pull llama3.2:3b
ollama pull gemma4:e4b && ollama pull glm4:9b
```

MATH500 is downloaded from Hugging Face by the first run that has problems to do.

### Reproducing on a RunPod pod

Open-weight models need a GPU pod with Ollama; the closed models only call APIs, so a CPU
pod is enough.

```bash
git clone <repo> && cd <repo>/methods/01_self_verification_eval
pip install -r requirements.txt
curl -fsSL https://ollama.com/install.sh | sh && (ollama serve > /dev/null 2>&1 &)
ollama pull qwen3.5:4b            # etc. (see above), only for open-weight runs
cp .env.example .env && nano .env # or export ANTHROPIC_API_KEY=... etc.
python run_all.py --check         # confirms packages, keys and Ollama models
screen -S sve                     # keeps the run alive if the browser disconnects
python run_all.py --ablation 2>&1 | tee run_log.txt
```

On a pod whose container reports more CPUs than it has (`nproc` far above the vCPUs
shown in the RunPod console), set `num_thread` in the Ollama options, as `SAMPLING_RUNS`
does with `num_thread=8`; otherwise generation can be about five times slower. Check the
speed with `grep print_timing ollama.log`. Copy `results/` off the pod before stopping it
(container disk is not persistent), e.g. `runpodctl send results`.

---

## Runs

### Main roster (RQ1 comparison)

| key | backend | model | short name (prose, figures) | reasoning setting |
|---|---|---|---|---|
| `deepseek` | Ollama | `deepseek-r1:7b` | deepseek-r1 | `think=True` |
| `qwen` | Ollama | `qwen3.5:4b` | qwen3.5 | `think=True` |
| `gemma4` | Ollama | `gemma4:e4b` | gemma4 | `think=True` |
| `llama32` | Ollama | `llama3.2:3b` | llama3.2 | `think=False` (Ollama rejects `think=True` with HTTP 400) |
| `glm4` | Ollama | `glm4:9b` | glm4 | `think=False` (same) |
| `gpt5nano` | OpenAI Responses API | `gpt-5.4-nano` | GPT-5.4 Nano | `reasoning.effort=none`, `text.verbosity=high` |
| `gemini35flashlite` | Google GenAI | `gemini-3.5-flash-lite` | Gemini 3.5 FL | `thinking_level=minimal` |

For Ollama models with thinking enabled, the thinking trace and the answer are
concatenated and analysed together. The closed models return no verbatim reasoning trace
through their APIs, so only their visible answer text is analysed. Each closed model runs
at the lowest reasoning level its API documents: `none` for GPT-5.4 Nano (levels none,
low, medium, high, xhigh; the API rejects `minimal` with HTTP 400), which then uses no
hidden reasoning, and `minimal` for Gemini 3.5 FL (levels minimal, low, medium,
high). Low levels also leave the most self-checking in the visible text, the only text
this method can analyse.

**Decoding.** The open-weight models in the main table decode greedily
(`temperature=0`, Ollama build defaults otherwise, so the qwen3.5 build's
`presence_penalty=1.5` stays on). Their model cards recommend sampling instead, which the
[sampling re-run](#sampling-re-run-sensitivity-analysis) tests. The closed models use
their providers' default sampling, which cannot be changed for Gemini 3.5 FL.

### Reasoning-effort ablation (closed models)

`config.ABLATION_RUNS` re-runs the two closed models with one reasoning setting changed;
each model's main-table run (`none` for GPT-5.4 Nano, `minimal` for Gemini) is the
baseline point. Results are in `results/ablation_reasoning_effort/`.

| key | model | setting |
|---|---|---|
| `gpt5nano_effort-low` | `gpt-5.4-nano` | `reasoning.effort=low` |
| `gpt5nano_effort-high-run1` | `gpt-5.4-nano` | `reasoning.effort=high` (run 1, 28 Sep 2026) |
| `gpt5nano_effort-high` | `gpt-5.4-nano` | `reasoning.effort=high` (run 2, 29 Sep 2026) |
| `gemini35flashlite_thinking-high` | `gemini-3.5-flash-lite` | `thinking_level=high` |

GPT-5.4 Nano `high` was run twice, which shows how much a repeated run varies (run 1 has
a labelling history, see [Run provenance](#run-provenance)). Gemini 3.5 FL has no
level below `minimal`, so its ablation has two points.

### Sampling re-run (sensitivity analysis)

`config.SAMPLING_RUNS` repeats the three thinking models with the sampling settings
recommended on their official model cards (checked 30 Sep 2026), one sample per problem,
fixed `seed=42`. The main table stays greedy; these runs test whether loops, unfinished
responses and the rates depend on greedy decoding. Results are in `results/sampling_rerun/`.

| key | model | Ollama options (model-card source) |
|---|---|---|
| `deepseek_sampled` | `deepseek-r1:7b` | `temperature=0.6, top_p=0.95` (DeepSeek-R1 card: "to prevent endless repetitions") |
| `qwen_sampled` | `qwen3.5:4b` | `temperature=1.0, top_p=0.95, top_k=20, min_p=0, presence_penalty=1.5` (Qwen3.5 card, thinking mode, general tasks) |
| `gemma4_sampled` | `gemma4:e4b` | `temperature=1.0, top_p=0.95, top_k=64` (Gemma 4 card) |

All three also set `num_thread=8`, which only sets CPU threads and does not change the
output: the RunPod container reported 128 CPUs but had 16 vCPUs, and Ollama's default
thread count cut generation from about 150 to 30 tokens/s.

### Budgets and other settings (`config.py`)

| Setting | Value | Why |
|---|---|---|
| `SAMPLE_SIZE`, `RANDOM_SEED` | 500, 42 | full MATH500 test set, same order for every model |
| `NUM_PREDICT`, `NUM_CTX` | 24000, 32000 | long enough for level-5 problems; context above the generation budget |
| `NUM_PREDICT_WRAPUP` | 1500 | forced final answer only |
| `CLOSED_MODEL_MAX_OUTPUT_TOKENS` | 24000 | same budget as the open-weight models (for the closed models it also counts hidden reasoning tokens) |
| `MAX_RECHECKS_PER_PROBLEM` | `None` | every detected recheck gets a label |
| `MAX_RETRIES`, `API_TIMEOUT_SEC` | 8, 300 | a hung or rejected request is retried with doubling backoff, never waited on forever |
| `JUDGE_MODEL` | `claude-haiku-4-5-20251001` | see [Judge](#judge) |
| `N_BOOTSTRAP`, `BOOTSTRAP_SEED` | 2000, 42 | see [Statistics](#statistics) |
| `MIN_N_FOR_RATE`, `MIN_PROBLEMS_FOR_RATE` | 10, 10 | low-n rule, see [Statistics](#statistics) |
| `OPENAI_REASONING_EFFORT`, `OPENAI_VERBOSITY`, `GEMINI_THINKING_LEVEL` | `none`, `high`, `minimal` | lowest level each API documents |

---

## Judge

- **Model.** One fixed external judge outside the roster labels every recheck of every
  model: Claude Haiku 4.5, `claude-haiku-4-5-20251001`. This avoids self-judging bias and
  keeps the runs comparable.
- **Temperature.** The judge runs at temperature 0 (`config.JUDGE_TEMPERATURE`). The
  anthropic SDK 1.9 used for the results has no temperature argument, so
  `run_experiment.call_judge` sends it in the request body (`extra_body`). The provider
  notes that sampling is not fully deterministic even at 0, so labels can still differ
  between calls (see test-retest under [Reading the results](#reading-the-results)).
- **Prompt** (`run_experiment.build_judge_prompt`). The judge sees the problem, the
  correct final answer, and the BEFORE, CHECK and AFTER text. For each side it quotes the
  last concrete mathematical claim (at most 25 words) and grades it CORRECT (agrees with
  the final answer, or is a mathematically valid intermediate result, sub-case or branch),
  INCORRECT, or UNCLEAR. A side with no concrete claim (only a plan, a question or a
  doubt without a value) is quoted as NONE and graded UNCLEAR; a doubt about a value
  without stating a different value does not make it incorrect; the same value on both
  sides gets the same grade. The reply ends with four fixed lines; the parser reads the
  last occurrence of each key and ignores markdown. A reply that cannot be parsed would
  count as `inconclusive` (none occurred in the 500-input test-retest).
- **Empty context.** A recheck whose BEFORE or AFTER context is empty is `inconclusive`
  without a judge call: 1,971 of the 23,105 rechecks in the main runs.
- **Identical inputs judged once.** Looping models repeat the same check text, so the
  published labels were produced by `tools/rejudge.py run`, which judges each distinct
  input (same problem, before, check and after text) once and reuses the label. In the
  main runs, 21,134 rechecks went to the judge, from 16,420 distinct inputs.
- **Raw replies kept.** `results/judge_cache.jsonl` holds one JSON line per distinct
  judged input, with its label, `raw_reply` and `stop_reason`, so every published label
  can be audited. Its key covers the input, a hash of the prompt template, the judge
  model and the temperature, so a change to any of them is never served from the cache.
- **Validation and test-retest** are summarised under [Reading the
  results](#reading-the-results); the prompt history is under [Run
  provenance](#run-provenance).

---

## Statistics

- **Per-run intervals** (`bootstrap_ci.py`, used by `summarize.py`). Rechecks from one
  reasoning trace are not independent, so a per-recheck interval would understate
  uncertainty. Problems are resampled with replacement (2,000 resamples, 95% percentile
  interval) and every metric is recomputed on each resample. Each run gets a fresh RNG
  seeded with `BOOTSTRAP_SEED = 42`, so its interval is reproducible and independent of
  which other runs are summarised. Where a rate is 0% or 100% the percentile interval
  collapses to a point (e.g. 0.0% [0.0, 0.0]); read it as "no event observed", not as
  certainty.
- **Low-n rule.** An FRR or HCR value (and the score built on it) is flagged **low n**
  (marked † in the tables, `reliable=False` in `team_summary.csv`; report it as n/a) when
  fewer than `MIN_N_FOR_RATE = 10` rechecks, or rechecks from fewer than
  `MIN_PROBLEMS_FOR_RATE = 10` distinct problems, are in its denominator. Rechecks
  cluster in a few long or looping responses (glm4's 122 FRR rechecks come from exactly 10
  problems), so the problem count matters as much as n. llama3.2 and glm4 pass the rule
  only through repeated checks (their FRRs rest on 15 distinct checks each, paired-test
  section 7), so the comparisons below use the five models whose rates are
  interpretable: gemma4, qwen3.5, deepseek-r1, GPT-5.4 Nano and Gemini 3.5 FL.
- **Paired tests** (`tools/paired_tests.py`). Every run answered the same 500 problems,
  so one problem-level bootstrap (5,000 resamples, seed 42) with the same resampled
  problem sets for every run makes each comparison paired. Two-sided p-values come from
  the bootstrap distribution of the difference and are Holm-corrected within each metric
  of each section. Accuracy differences also get an exact McNemar test (Holm over the
  comparisons). Sections of `results/paired_tests.txt`:
  1. pairwise FRR, HCR and score between the five main models with interpretable rates
     (1a) and between the three sampled thinking models (1b);
  2. greedy vs sampled run of each thinking model: accuracy (plus McNemar), unfinished
     share, checks per problem, share of repeated checks, FRR, HCR, decisiveness, score;
  3. reasoning-effort ablation: accuracy (plus McNemar), checks per problem, median text
     length, median time, HCR and decisiveness (FRR is not tested: at most four
     wrong-start checks per closed-model setting with hidden reasoning);
  4. label shares per run with intervals (over decisive checks, all rows) and
     decisiveness;
  5. checks and failure: mean checks in wrong vs correct responses (ratio) and level 5
     minus level 1;
  6. one-sided bootstrap test of FRR < 50% for the five main models;
  7. distinct checks: each identical check counted once per response (label of its first
     occurrence), per-run rates with the low-n flag, and the section-1 tests repeated.
- **Judge validation** (`tools/rejudge.py validate`). Human vs judge agreement and Cohen's
  kappa with 95% intervals from 5,000 bootstrap resamples within each judge label (seed
  42); per-label agreement with Wilson
  intervals; a weighted agreement that re-weights per-label agreement by each label's
  share among the 16,420 distinct judged inputs of the main runs; the first-prompt sample
  vs the fresh sample (independent stratified resamples); and misclassification-corrected
  FRR and HCR, which map each run's judge-label totals to expected human totals with
  P(human label | judge label) from the fresh sample (label set A), bootstrapped jointly over
  validation items and problems, and again with the 45 extra rare-label checks added
  (`docs/judge_validation_rare_labels_labelled.xlsx`), which gives 23 to 26 human labels
  per rare judge label.
- **Judge test-retest** (`tools/judge_retest.py`). 500 distinct judged inputs of the main
  runs (100 per label, seed 42) judged a second time with the same prompt and settings;
  agreement and kappa, unweighted and label-share weighted, with 5,000 bootstrap resamples
  of problems (several inputs can come from one problem).

---

## Results

The tables below are generated by `summarize.py`; do not edit them by hand.

<!-- RESULTS:START -->
MATH500 test set, 500 problems per run, judge `claude-haiku-4-5-20251001`. 95% CIs from 2000 bootstrap resamples of problems (seed 42). Accuracy counts truncated rows as incorrect; FRR, HCR, decisiveness and score use completed rows only.

### Main comparison (sorted by score, † rows last)

| model | setting | problems | accuracy [95% CI] | rechecks (problems with ≥1) | FRR [95% CI] (n, problems) | HCR [95% CI] (n, problems) | decisiveness [95% CI] | score 1-10 [95% CI] |
|---|---|---|---|---|---|---|---|---|
| gemma4:e4b | think=True | 500 | 90.2% [87.4, 92.6] | 1372 (395) | 29.3% [20.6, 39.1] (n=92, 59 problems) | 4.1% [2.9, 5.5] (n=952, 370 problems) | 76.1% [73.3, 79.0] | 8.28 [7.96, 8.59] |
| gemini-3.5-flash-lite | thinking_level=minimal | 500 | 93.2% [91.0, 95.2] | 392 (154) | 22.7% [6.7, 41.7] (n=22, 18 problems) | 4.1% [1.7, 6.8] (n=241, 126 problems) | 67.1% [60.4, 74.5] | 8.21 [7.66, 8.72] |
| deepseek-r1:7b | think=True | 500 (32 trunc.) | 82.8% [79.4, 85.8] | 2730 (486) | 49.6% [20.0, 69.1] (n=117, 48 problems) | 2.1% [1.5, 2.9] (n=1590, 440 problems) | 81.5% [78.1, 84.7] | 7.89 [7.30, 8.80] |
| gpt-5.4-nano | effort=none, verbosity=high | 500 | 84.4% [81.2, 87.6] | 191 (129) | 40.0% [15.4, 70.0] (n=15, 14 problems) | 8.6% [3.8, 14.3] (n=128, 106 problems) | 74.9% [67.2, 82.4] | 7.79 [6.87, 8.58] |
| qwen3.5:4b | think=True | 500 (20 trunc.) | 90.8% [88.2, 93.0] | 17236 (493) | 35.5% [11.5, 59.6] (n=778, 179 problems) | 4.6% [3.5, 6.0] (n=7579, 464 problems) | 52.7% [48.0, 57.1] | 7.38 [6.68, 8.15] |
| glm4:9b | think=False | 500 (10 trunc.) | 45.6% [41.2, 50.0] | 690 (37) | 69.7% [7.1, 100.0] (n=122, 10 problems) | 33.3% [14.3, 55.0] (n=21, 20 problems) | 27.3% [4.1, 92.1] | 4.73 [3.20, 7.71] |
| llama3.2:3b | think=False | 500 | 45.0% [40.6, 49.2] | 494 (33) | 98.7% [94.1, 100.0] (n=226, 12 problems) | 31.2% [5.9, 60.0] (n=16, 13 problems) | 49.0% [13.9, 95.5] | 4.57 [3.26, 6.47] |

† fewer than 10 rechecks, or rechecks from fewer than 10 problems, in the denominator: point estimate not interpretable, report as n/a.

### Reasoning-effort ablation (closed models)

| model | setting | problems | accuracy [95% CI] | rechecks (problems with ≥1) | FRR [95% CI] (n, problems) | HCR [95% CI] (n, problems) | decisiveness [95% CI] | score 1-10 [95% CI] |
|---|---|---|---|---|---|---|---|---|
| gemini-3.5-flash-lite | thinking_level=minimal | 500 | 93.2% [91.0, 95.2] | 392 (154) | 22.7% [6.7, 41.7] (n=22, 18 problems) | 4.1% [1.7, 6.8] (n=241, 126 problems) | 67.1% [60.4, 74.5] | 8.21 [7.66, 8.72] |
| gemini-3.5-flash-lite | thinking_level=high | 500 | 95.8% [93.8, 97.4] | 131 (112) | 100.0% [100.0, 100.0] (n=1, 1 problems) † | 1.1% [0.0, 3.6] (n=93, 83 problems) | 71.8% [62.8, 80.3] | 6.12 [5.85, 6.38] † |
| gpt-5.4-nano | effort=none, verbosity=high | 500 | 84.4% [81.2, 87.6] | 191 (129) | 40.0% [15.4, 70.0] (n=15, 14 problems) | 8.6% [3.8, 14.3] (n=128, 106 problems) | 74.9% [67.2, 82.4] | 7.79 [6.87, 8.58] |
| gpt-5.4-nano | effort=low, verbosity=high | 500 (2 trunc.) | 91.6% [89.2, 94.0] | 107 (83) | 50.0% [0.0, 100.0] (n=4, 3 problems) † | 2.5% [0.0, 6.6] (n=81, 68 problems) | 79.4% [70.1, 88.1] | 7.81 [6.05, 9.41] † |
| gpt-5.4-nano | effort=high, verbosity=high (run 1, 28 Sep) | 500 (1 trunc.) | 93.6% [91.2, 95.6] | 99 (88) | n/a (n=0, 0 problems) † | 4.5% [1.0, 9.6] (n=88, 79 problems) | 88.9% [81.6, 95.6] | n/a † |
| gpt-5.4-nano | effort=high, verbosity=high (run 2, 29 Sep) | 500 (2 trunc.) | 94.0% [91.8, 96.0] | 116 (98) | n/a (n=0, 0 problems) † | 1.1% [0.0, 3.6] (n=92, 80 problems) | 79.3% [70.1, 87.3] | n/a † |

† fewer than 10 rechecks, or rechecks from fewer than 10 problems, in the denominator: point estimate not interpretable, report as n/a.

### Sampling re-run of the thinking models (sensitivity analysis)

| model | setting | problems | accuracy [95% CI] | rechecks (problems with ≥1) | FRR [95% CI] (n, problems) | HCR [95% CI] (n, problems) | decisiveness [95% CI] | score 1-10 [95% CI] |
|---|---|---|---|---|---|---|---|---|
| deepseek-r1:7b | think=True, sampled temperature=0.6 top_p=0.95 | 500 | 88.4% [85.4, 91.0] | 2132 (486) | 35.3% [26.6, 44.3] (n=156, 69 problems) | 4.2% [3.1, 5.4] (n=1408, 461 problems) | 73.4% [70.7, 76.1] | 8.02 [7.73, 8.29] |
| qwen3.5:4b | think=True, sampled temperature=1.0 top_p=0.95 top_k=20 min_p=0.0 presence_penalty=1.5 | 500 (37 trunc.) | 87.4% [84.4, 90.2] | 15213 (500) | 16.5% [12.6, 20.8] (n=503, 201 problems) | 5.2% [4.6, 5.8] (n=6664, 455 problems) | 54.6% [53.0, 56.1] | 7.99 [7.85, 8.12] |
| gemma4:e4b | think=True, sampled temperature=1.0 top_p=0.95 top_k=64 | 500 | 89.2% [86.4, 91.8] | 1436 (419) | 38.3% [28.4, 48.5] (n=94, 54 problems) | 3.5% [2.3, 4.8] (n=963, 391 problems) | 73.6% [70.5, 76.7] | 7.95 [7.63, 8.29] |

† fewer than 10 rechecks, or rechecks from fewer than 10 problems, in the denominator: point estimate not interpretable, report as n/a.

<!-- RESULTS:END -->

### Reading the results

Figures in brackets are 95% intervals; "significant" means Holm-corrected p < 0.05 in
`results/paired_tests.txt`.

**Main comparison.**
- The three open-weight thinking models (gemma4, qwen3.5, deepseek-r1) produce rechecks
  on most problems, so their FRR, HCR and score have usable intervals. No pairwise FRR
  difference among the five models with interpretable rates is significant (section 1a).
  The only significant HCR difference is qwen3.5 above deepseek-r1 (+2.4 points [1.1,
  4.0]). No pairwise score difference is significant (gemma4 8.28, Gemini 3.5 FL 8.21,
  deepseek-r1 7.89, GPT-5.4 Nano 7.79, qwen3.5 7.38).
- FRR is significantly below 50% only for gemma4 and Gemini 3.5 FL (section 6; Holm p =
  0.034 for Gemini 3.5 FL; qwen3.5 0.38, GPT-5.4 Nano 0.54, deepseek-r1 0.54). HCR stays
  low (2-9%) for all five.
- Most decisive checks only confirm a correct claim (`confirmed_correct` 82-88% for the
  thinking and closed models, section 4), and every model makes more checks in responses
  that end wrong than in correct ones (ratio above 1, significant for all but Gemini 3.5
  FL) and more at level 5 than level 1 (all but llama3.2), section 5.
- llama3.2 and glm4 run without thinking. Their rechecks are concentrated in a few
  problems (see the "problems with ≥1" count), so even with hundreds of rechecks the
  problem-level intervals are very wide, and their FRRs pass the low-n rule only through
  repeats. Their accuracy is valid.
- The closed models write short visible answers with few rechecks. GPT-5.4 Nano at
  `effort=none` writes its trial and error in the visible text and has a measurable but
  uncertain FRR (n=15); Gemini 3.5 FL at `minimal` has n=22.

**Repeated checks.** When a model loops, the same check text repeats, and every detected
recheck counts in the metrics. Repeats are 90% of glm4's rechecks, 63% of llama3.2's,
24% of deepseek-r1's and 21% of qwen3.5's (none for gemma4 and the closed models); about
half of them come from responses that never reached a final answer and needed a wrap-up
call. Counting each distinct check once per response (section 7) gives qwen3.5 FRR 14.4%
(n=554) instead of 35.5% (n=778) and deepseek-r1 FRR 31.4% (n=86) instead of 49.6%
(n=117); the llama3.2 and glm4 FRRs rest on 15 checks each, and the other models do not
change. Under distinct counting gemma4's FRR is significantly above qwen3.5's (+14.9
[5.2, 25.5], Holm p = 0.032), qwen3.5 vs deepseek-r1 FRR is not significant (Holm p =
0.083), and qwen3.5's HCR stays significantly above deepseek-r1's (+1.8 [0.7, 2.9]).

**Reasoning-effort ablation.** More effort brings higher accuracy and fewer visible
checks, at a higher response time (section 3):
- Gemini 3.5 FL: accuracy 93.2% to 95.8% (+2.6 [0.8, 4.4], McNemar significant), visible
  rechecks 392 to 131 (-0.52 per problem), median time 2.8 s to 6.5 s, HCR 4.1% to 1.1%
  (n.s.).
- GPT-5.4 Nano: `none` gives the most visible rechecks (191) and the lowest accuracy
  (84.4%); `low` and the two `high` runs reach 91.6%, 93.6% and 94.0% (each +7.2 to +9.6
  over `none`, significant) with 107, 99 and 116 rechecks. Beyond `none` the visible
  rechecks show no significant trend (low vs high run 2: +0.02 per problem, n.s.). The
  two `high` runs agree on accuracy (+0.4, n.s.) and differ in median time (+0.5 s).
- This is consistent with verification moving into hidden reasoning tokens that the APIs
  do not return. With hidden reasoning, at most four visible checks start from a wrong
  claim, so FRR is low n at every closed-model setting except the two main-table ones.

**Sampling re-run.** With the model-card sampling settings, exact repeated checks drop
to 0% for all three thinking models (section 2).
- deepseek-r1 changes most: unfinished responses 32 to 0, accuracy 82.8% to 88.4%
  (+5.6 [3.0, 8.2], McNemar p < 0.001), FRR 49.6% to 35.3% (-14.3 [-34.2, 16.1], not
  significant), close to its distinct-count FRR. Its HCR rises (2.1% to 4.2%, +2.1 [0.7,
  3.4]) and its decisiveness falls (81.5% to 73.4%), both significant.
- qwen3.5 loses its repeats but has more unfinished responses (20 to 37) and lower
  accuracy (90.8% to 87.4%, -3.4 [-5.8, -1.2], McNemar p = 0.006); its FRR falls from
  35.5% to 16.5% (-19.0 [-44.3, 6.9]) and its HCR moves from 4.6% to 5.2%, neither
  significant.
- gemma4 does not change significantly on any measure.
- No score changes significantly between greedy and sampled decoding. Among the sampled
  runs, qwen3.5 has a lower FRR than gemma4 (-21.8 [-32.5, -10.7]) and than deepseek-r1
  (-18.8 [-28.7, -9.0]), both significant; no HCR or score difference is significant.

**Judge reliability.**
- *Validation* (`results/judge_validation.txt`): on the fresh sample of 60 rechecks
  (current judge labels: 11 Fixed, 9 Broke, 8 Missed, 19 Confirmed, 13 Unclear), the
  label set A (blind to the judge label) agrees with the judge on 41/60: 68.3%
  [58.3, 78.3], Cohen's kappa 0.59 [0.45, 0.72]; weighted by label shares, 71.9% [59.8,
  83.7]. Per judge label the human agreed with 17/19 `confirmed_correct`, 7/8
  `failed_correction`, 7/9 `harmful_change`, 6/13 `inconclusive` and 4/11
  `successful_correction`. The most common error is a check the human sees as
  confirmatory labelled as a correction, a harmful change or inconclusive (10 of 19
  disagreements). The first prompt, on its own sample, agreed on 43.3% (kappa 0.29); the
  difference is +25.0 points [+8.3, +40.0] and +0.30 in kappa [+0.09, +0.49].
- *Label set B* (`docs/judge_validation_second_annotator_labelled.xlsx`, same
  60 items, blind to the first labels and to the judge): the judge agrees with it on
  37/60, kappa 0.51 [0.36, 0.66]; sets A and B agree on 46/60, kappa 0.69
  [0.55, 0.83] (2,000 bootstrap resamples of items, seed 42; `tools/human_agreement.py` -> `results/human_agreement.txt`). Most human-human
  disagreements are boundary cases: a plan vs a concrete claim, or a wrong step that
  gives the right number.
- *Extra rare-label checks* (`docs/judge_validation_rare_labels_labelled.xlsx`, same file):
  45 checks of the main runs, 15 per rare judge label (seed 1019, one per model-problem
  pair, no pair shared with the earlier samples), labelled like set A, blind to
  the judge. The human agreed with 11/15 `failed_correction`, 6/15 `harmful_change` and
  6/15 `successful_correction`; with the fresh sample, 18/23 (78.3% [58.1, 90.3]),
  13/24 (54.2% [35.1, 72.1]) and 10/26 (38.5% [22.4, 57.5]). Most disagreements are
  judge Broke or Fixed labels that the human sees as confirmatory (6 each).
- *Bias-corrected rates* (same file): correcting with the confusion pattern of label
  set A moves pooled FRR up (49.6% to 67.5%, higher in 5 of 7 runs) and pooled
  HCR down (4.3% to 2.8%, lower in all 7); with the 45 rare-label checks added, 67.8%
  [33.0, 91.6] and 2.9% [1.7, 4.6] (FRR higher in 5 of 7 runs, HCR lower in 6 of 7). The
  pattern of label set B reverses both (FRR 41.8%, HCR 9.5%). The corrected
  intervals are very wide and rest on one misclassification pattern shared by all models,
  so they indicate direction only, and the direction depends on the annotator.
- *Test-retest* (`results/judge_retest_summary.txt`): 500 inputs from 318 problems at
  temperature 0, same label 85.6% [82.4, 88.8], kappa 0.82 [0.78, 0.86]; weighted 91.9%
  [88.5, 95.2], kappa 0.85 [0.79, 0.91]; 0 of 500 replies unparsed. Per label the repeat
  agreed on 93/100 `confirmed_correct`, 93 `inconclusive`, 88 `failed_correction`, 84
  `successful_correction` and 70 `harmful_change`; the most common switch is
  `harmful_change` to `confirmed_correct` (16). At the provider default temperature 1.0
  the same test gave 69.2% (kappa 0.61). `harmful_change`, behind HCR, is the least
  stable label, so HCR is indicative.
- *Context window* (`tools/context_window_ablation.py` -> `results/context_window_ablation.txt`,
  raw replies in `results/context_window_ablation.jsonl`): 200 distinct judged inputs of
  the main runs (40 per current label, seed 42) judged again with 1 and 5 sentences per
  side. Weighted by label shares, decisiveness is 38.2% (1 sentence), 65.5% (3, the
  pipeline) and 68.7% (5); kappa vs the 3-sentence labels 0.27 and 0.46. At 5 sentences
  90% of Confirmed and 75% of Unclear inputs keep their label, but only 30% of Fixed, 38%
  of Broke and 50% of Missed, mostly moving to Confirmed. Re-judging all 2,117 rare-label
  checks of the main runs (1,338 distinct inputs) at 5 sentences, other labels kept: no
  pairwise score difference is significant (as at 3 sentences), deepseek-r1 keeps the
  lowest HCR, and greedy qwen3.5 has a lower FRR (17.6% [10.9, 24.3]) than gemma4 (by
  26.4 points, Holm p = 0.01) and deepseek-r1 (by 47.2, Holm p < 0.001), as in its sampled
  run. These 5-sentence rates are indicative, since Confirmed and Unclear checks were not
  re-judged.
- For reference only: in the paper, GPT-5's reflection labels agreed with one human
  expert on 88.7% of 1,000 reflection steps (kappa 0.81). That task (reflection type:
  rethink vs corrective/confirmatory recheck, not a correctness judgement before and
  after each check) and the model differ, so the comparison does not show whether, or by
  how much, this judge is weaker.

---

## Team pipeline integration

The method is self-contained in this folder and can be called from a team-level script
from any working directory:

```python
import subprocess, sys
subprocess.run([sys.executable, "methods/01_self_verification_eval/run_all.py", "--report-only"], check=True)
```

**Output contract** (all in `results/`, rewritten on every run of `summarize.py`):

| File | Content |
|---|---|
| `team_summary.csv` | **long format for cross-method aggregation**: one row per run (model + setting) x metric |
| `summary_main.csv` | one row per main-roster model, every count, point estimate and CI |
| `summary_ablation.csv` | same columns for the reasoning-effort ablation, including each closed model's main-table run as baseline |
| `summary_sampling.csv` | same columns for the sampling re-run |
| `summary.json` | the main, ablation and sampling tables plus run settings, judge, bootstrap settings, score weights |
| `summary_report.md` | the same tables as the [Results](#results) section, with a generation timestamp |

`team_summary.csv` columns:

| column | meaning |
|---|---|
| `method` | always `self_verification_eval` |
| `model` | model name as served (e.g. `qwen3.5:4b`, `gpt-5.4-nano`) |
| `setting` | reasoning setting of the run (e.g. `think=True`, `effort=none, verbosity=high`) |
| `group` | `main` (RQ1 comparison) or `ablation` (the sampling re-run is not in this file) |
| `n_problems` | problems in the results file |
| `metric` | `accuracy`, `frr`, `hcr`, `decisiveness`, `score` (1-10), `score_0_1` |
| `value`, `ci_low`, `ci_high` | point estimate and 95% bootstrap CI (proportions in 0-1) |
| `n` | denominator of the metric (problems for accuracy, rechecks otherwise; for `score` and `score_0_1` the FRR denominator) |
| `reliable` | `False` when the value is undefined or low n |

For a composite score across methods, use `score_0_1` (`(score - 1) / 9`, higher is
better) and skip rows where `reliable` is `False`.

Each results CSV has one row per problem: `unique_id`, subject, level, problem, ground
truth, extracted answer, `is_correct` (empty when no answer was reached), `wrapup_used`,
`wrapup_response`, `full_response`, `num_rechecks`, the per-recheck labels
(`recheck_labels`, JSON list in detection order), per-label counts and
`response_time_sec`.

---

## Cost and runtime

Totals for the whole method, 4 Sep to 19 Oct 2026 (from the provider dashboards and
billing exports):

| Item | USD |
|---|---|
| Claude Haiku 4.5 judge (Anthropic), to 1 Oct: pilots, main runs, ablation, full re-judge, sampling re-run, first test-retest | 141.67 |
| Claude Haiku 4.5 judge, 19 Oct: re-judge of all 14 runs at temperature 0 (34,287 calls, about 82) and test-retest (about 1.25) | about 83 |
| Claude Haiku 4.5 judge, 19 Oct: context-window ablation (400 calls) and 5-sentence re-judge of the rare-label checks (1,218 calls) | about 4 |
| RunPod: development and pilot pods, 22 Sep main run, 30 Sep-1 Oct sampling re-run (~33.8), idle storage | 105.68 |
| OpenAI (GPT-5.4 Nano) | about 3.1 |
| Google (Gemini 3.5 FL, IDR 91,292) | about 5.5 |
| **Total** | **about 340** |

Processing time (sum of `response_time_sec`): 7 main runs 19.4 h (qwen3.5 8.6 h),
4 ablation runs 5.6 h, 3 sampling runs 33.8 h (run in parallel, about 21 h on the pod).

---

## Known limitations and run provenance

### Known limitations

- **Closed models expose no verbatim reasoning trace.** Checked against provider
  documentation (September 2026): OpenAI keeps the chain of thought server-side, Google
  returns at most a thought summary, Anthropic and xAI return summaries or encrypted
  content only. The closed models are therefore analysed on their visible answer text,
  which contains far fewer checks than an open-weight thinking trace.
- **llama3.2 and glm4** have few, clustered rechecks and many repeats (see
  [Reading the results](#reading-the-results)). They are reported with their rates but
  marked indicative only and are not compared with the other five models.
- **Looping responses and forced wrap-ups inflate recheck counts** and weigh on FRR
  (repeat shares and distinct-count figures under [Reading the
  results](#reading-the-results)). Read FRR as indicative.
- **Greedy decoding.** The main runs decode the open-weight models greedily, while their
  model cards recommend sampling. The sampling re-run (one sample per problem) shows that
  loops and part of deepseek-r1's failures and FRR depend on this choice; it is a
  sensitivity check, not a replacement for the several samples per problem that
  DeepSeek-R1's own evaluation uses.
- **Judge reliability.** Agreement with the human labels is moderate (kappa 0.59 with the
  label set A, 0.51 with label set B; sets A and B agree at kappa 0.69), and
  `harmful_change` is the least stable label on a repeat call. The validation has 60
  checks plus 45 rare-label checks (hence the wide intervals), and the direction of the
  bias correction depends on the annotator. Rare labels shift with the context window
  (see *Context window* above), so FRR and HCR describe the 3-sentence setting; each side is graded on its last
  concrete claim, a rule applied by both the judge and the human. Two sampled problems
  contribute two checks each, and two items come from looping responses (T52, whose check
  repeats 78 times in its response, and T22).
- **Strict answer grading.** Answers that differ only by a degree sign or units, or that
  give just the value when the ground truth is an equation or membership (`x=5`,
  `x \in [-2,7]`), are marked wrong. `tools/lenient_accuracy.py` re-grades with a
  formatting-only normaliser (degree signs, units, percent signs, ordinal suffixes, a
  leading `x=` or `x \in`, base subscripts, a one-number sentence): 103 answers flip
  over the 7 main runs (178 over the 11 main and ablation runs), raising accuracy by
  1.8 to 4.0 points and leaving the order of the models unchanged (paper, Appendix B).
- **GPT-5.4 Nano "truncated" rows are empty responses, not length cut-offs.** The rows
  shown as truncated for GPT-5.4 Nano (2 at `low`, 1 in `high` run 1, 2 in `high` run 2)
  have an empty response or a refusal / clarification request ("I can't provide the
  required step-by-step full reasoning...") and an empty wrap-up; they count as incorrect.
  The longest visible GPT-5.4 Nano response is about 10,000 characters, far below the
  24,000-token cap, but that cap also counts hidden reasoning tokens, so hitting it cannot
  be ruled out for these rows.
- **Equal score weights.** The score is a secondary summary; other weights could change
  the order of the models, and no pairwise score difference is significant.

### Run provenance

- **Run dates and hardware.** Open-weight main runs: 22 Sep 2026 on a RunPod GPU pod.
  Closed models: GPT-5.4 Nano `none`, `low` and `high` run 1 and Gemini `minimal` on 28
  Sep 2026; GPT-5.4 Nano `high` run 2 and Gemini `high` on 29 Sep 2026. Sampling re-run:
  30 Sep to 1 Oct 2026, Ollama 0.35.0 on an A100 SXM 80 GB, flash attention on, the three
  models in parallel.
- **GPT-5.4 Nano `high` run 1 was produced under a mislabel.** The run in
  `..._effort-high-run1.csv` was produced on 28 Sep 2026 while recorded and first
  reported as `effort=minimal`. On 30 Sep 2026 the OpenAI response logs (dashboard, and
  `tools/check_logged_effort.py`, which retrieves stored responses by ID and matches their
  text to the results files) showed that its requests ran with `effort=high`; gpt-5.4-nano
  does not support `minimal` and the API rejects it with HTTP 400. The run was relabelled
  as `high` run 1, the main table uses the `effort=none` run, and the `minimal` claim is
  withdrawn. OpenAI keeps stored responses for 30 days by default, so the audit script
  works only until about 28 Oct 2026.
- **GPT-5.4 Nano output-token argument.** For the two `high` runs `max_output_tokens` was
  passed as a top-level argument, as in `run_experiment.call_openai`; for the `none` and
  `low` runs its placement (top level, or inside `text={...}` where the Responses API
  rejects it) cannot be verified from the logs.
- **GPT-5.4 Nano `none` file.** The run was written twice into one file (988 rows); the
  committed file keeps the first row per problem (500 rows). The run lock and automatic
  de-duplication in `run_experiment.py` prevent this.
- **One qwen3.5 problem was completed separately.** In the 22 Sep run,
  `test/prealgebra/465.json` (level 4, 31/11111 as a repeating decimal) was skipped: at
  temperature 0 the model falls into a repetition loop and Ollama aborts the generation
  (`token repeat limit reached`, HTTP 500). `call_ollama()` keeps the partial output of
  such an abort and treats it as a truncated response (forced wrap-up, rechecks judged as
  usual). The problem was run on 29 Sep 2026 on the same GPU type (RTX 5090) with the same
  settings; the wrap-up answer was correct. The other 499 rows are from the 22 Sep run.
- **Judge prompt revision (30 Sep 2026).** A first sample of 60 rechecks (12 per label of
  the first prompt, spread over the 7 models, seed 42) was labelled by a human blind to
  the judge's label (`docs/judge_validation_sample_labelled.xlsx`). The first prompt
  agreed on 26/60 (43%, kappa 0.29). Three causes were found: rechecks with an empty
  BEFORE or AFTER context still got a decisive label (818 of 23,558 over the main and
  ablation runs); identical inputs from looping models got different labels (84 groups,
  4,457 rechecks); and a doubt that did not change the value was often read as a
  correction or a harmful change. The prompt was revised to its current form (empty
  context inconclusive without a call, a quoted claim on each side, a doubt without a
  value is not a change), and every recheck in `results/` was re-judged with it
  (`tools/rejudge.py run --all`, no model re-run; identical inputs judged once). An early
  pilot-stage bias towards `harmful_change`/`failed_correction` on valid sub-steps was
  fixed earlier by telling the judge to accept valid intermediate values and branches.
  After that re-judge the reply parser was made stricter (final four-line block only,
  markdown ignored).
- **Judge temperature (19 Oct 2026).** Until 19 Oct 2026 the judge ran at the provider
  default temperature 1.0. Every check of all 14 runs was then re-judged with the same
  judge and prompt at temperature 0 (`tools/rejudge.py run --all`, 34,287 judge calls,
  about USD 82; no model re-run, `regrade` changes 0 rows). The published labels come
  from this re-judge, and its raw replies are kept in `results/judge_cache.jsonl`.
- **Fresh validation sample.** 60 rechecks with no (model, problem) pair from the first
  sample, judged checks only, each distinct input counted once, 12 per judge label over
  the 7 main models (judge labels at temperature 1.0), seed 2026
  (`docs/judge_validation_fresh_sample.xlsx`). Label set B on the same 60
  items is `docs/judge_validation_second_annotator_labelled.xlsx`. Both samples
  were drawn while the GPT-5.4 Nano main-table file was `high` run 1, so their 11
  GPT-5.4 Nano items (6 in the first sample, 5 in the fresh one) come from that run;
  `tools/rejudge.py validate` reads them from the ablation folder.
- **Answer grading correction (30 Sep 2026).** Re-scoring every saved answer of the 11
  main and ablation runs with `answer_check.py` changed 366 of 5,500 `is_correct` values,
  all from incorrect to correct. Causes: the stored `is_correct` values did not reflect
  the sympy step (e.g. `\boxed{C}` vs `\text{(C)}`, `0.09` vs `\frac{9}{100}`, most likely
  because sympy was missing where the runs were scored), and gaps fixed in
  `answer_check.py`: answers written as an equation (`x=3`, `p(8)=\frac{3}{56}`), a "FINAL
  ANSWER:" label inside the box (`\boxed{\text{FINAL ANSWER: }15}`, GPT-5.4 Nano only),
  LaTeX shorthand and spacing (`\frac14`, `\frac 34`, `\sqrt3`, `\,`), thousands
  separators (`10,\!080`), unordered lists (`-2,1` vs `1,-2`), a dollar sign, base
  subscripts (`4210_{5}`) and `\frac{1}{5}` vs `1/5` inside vectors. Every change was
  checked by hand and an independent audit found no answer wrongly marked correct.
  `tools/rejudge.py regrade` reproduces the correction; `regrade --dry-run` reports no
  change on any of the 14 committed results files.
- **Pilot.** A 30-problem pilot (8 Sep 2026) is kept in
  `results/pilot_30problems_8sep2026/` for reference; its history is in
  `docs/pilot_development_log.xlsx`. It is not part of any table.

---

## Deviations from the paper

| | Long et al. (2602.03485) | This pipeline |
|---|---|---|
| Datasets | AIME24, AIME25, AMC23, MATH500 (analysis); OlympiadBench added for EDS | MATH500 only, all 500 test problems |
| Recheck detection | GPT-5 annotates reflection steps offline; EDS detects rechecks with a RoBERTa classifier trained on GPT-5 labels (97% test accuracy) | regex on the visible response |
| Categories | rethink vs recheck, then corrective vs confirmatory | 5 labels (see [What is measured](#what-is-measured)) |
| Judge | GPT-5 reflection annotator; agreement with one human expert on 1,000 reflection steps: 88.7%, κ=0.81 (reflection type, not correctness) | Claude Haiku 4.5; fresh sample of 60 human-labelled rechecks: 68.3% [58.3-78.3], κ=0.59 [0.45-0.72]; 71.9% weighted (different task, reference only) |
| Metrics | raw proportions, Pass@1, reasoning length | FRR, HCR, decisiveness, 1-10 score |
| Intervention | EDS (Experience-Driven Suppression): about 9% shorter traces on average, up to 20.3% on MATH500, similar accuracy | not implemented |

---

## Layout

```
01_self_verification_eval/
├── README.md
├── requirements.txt       packages, with which step needs each
├── .env.example           template for API keys and OLLAMA_URL (copy to .env)
├── .gitignore             .env, locks, logs, smoke runs, .venv, transfer archives
├── config.py              roster, ablation and sampling runs, budgets, judge, statistics settings
├── run_all.py             single entry point: runs, summary, analyses
├── run_experiment.py      solve, wrap-up, detect, judge for one run key (resumable)
├── summarize.py           every summary file and the README results tables
├── bootstrap_ci.py        point estimates and problem-level bootstrap CIs
├── metrics.py             metric definitions and a detailed one-file report
├── answer_check.py        answer normalisation and sympy equivalence
├── tools/
│   ├── rejudge.py              validate the judge, re-judge runs, regrade answers
│   ├── judge_retest.py         judge test-retest on 500 judged inputs
│   ├── paired_tests.py         paired bootstrap tests (sections 1-7)
│   ├── paper_figures.py        the paper's figures and quoted numbers
│   ├── human_agreement.py      judge vs human label sets, human vs human
│   ├── lenient_accuracy.py     strict vs lenient accuracy
│   ├── context_window_ablation.py  judge labels with 1, 3 and 5 sentences of context
│   ├── check_logged_effort.py  GPT-5.4 Nano effort audit (OpenAI stored responses, paid API)
│   ├── repair_csv.py           legacy fix for pilot CSVs with a mixed header
│   └── reprocess_unscored.py   legacy fix for pilot rows hit by the old \boxed{} extraction bug
├── docs/
│   ├── pilot_development_log.xlsx             history of the pilot stages (Aug-Sep 2026)
│   ├── judge_validation_sample_labelled.xlsx  first 60 human-labelled rechecks (used to revise the prompt)
│   ├── judge_validation_fresh_sample.xlsx     fresh 60 rechecks, label set A (judge validation)
│   ├── judge_validation_second_annotator_labelled.xlsx  same 60 rechecks, label set B
│   ├── judge_validation_rare_labels_labelled.xlsx      45 extra rare-label rechecks (15 per rare label)
│   └── detector_audit_labelled.xlsx                    detector precision and recall audit
└── results/
    ├── math500_recheck_results_<model>.csv   main roster, one row per problem
    ├── ablation_reasoning_effort/            closed-model ablation runs (4 CSVs)
    ├── sampling_rerun/                       thinking models with model-card sampling (3 CSVs)
    ├── summary_main.csv, summary_ablation.csv, summary_sampling.csv
    ├── team_summary.csv, summary.json, summary_report.md
    ├── judge_cache.jsonl                     every distinct judged input: label, raw_reply, stop_reason
    ├── judge_validation.txt                  output of tools/rejudge.py validate
    ├── judge_retest.jsonl                    raw replies of the judge test-retest
    ├── judge_retest_summary.txt              test-retest agreement and kappa with intervals
    ├── human_agreement.txt                   output of tools/human_agreement.py
    ├── lenient_accuracy.csv, lenient_flips.txt  output of tools/lenient_accuracy.py
    ├── context_window_ablation.jsonl, .txt   replies and report of tools/context_window_ablation.py
    ├── paired_tests.txt                      output of tools/paired_tests.py
    ├── paper_figures/                        fig_labels.png, fig_levels.png, fig_frr_hcr.png, paper_numbers.txt
    └── pilot_30problems_8sep2026/            30-problem pilot (kept for reference)
```
