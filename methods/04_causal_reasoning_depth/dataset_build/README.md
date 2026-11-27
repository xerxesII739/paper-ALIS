# CausalProbe-2026 dataset build (RQ4: causal-reasoning depth)

Rebuilds CausalProbe-2024's construction pipeline on fresh articles, so the
benchmark postdates the training cutoff of every model in the roster
(safe floor: articles published **on/after 2026-06-01**, past the most
recent confirmed cutoff, Gemini 3.5 Flash-Lite / March 2026).

v3 design: matches the *actual* CausalProbe-E construction process described
in the paper (Section 6.1, Figure 14a/14d) as closely as possible, since this
dataset exists specifically to be **compared** against the paper's reported
results -- construction-method fidelity matters for that comparison, not
just final-schema fidelity. No separate causal-content filter, and no
generator-side causality self-check either (the paper's Figure 14d prompt
never asks the model to evaluate anything first, it just writes a question
every time) -- weak/fabricated causal claims are caught downstream by
Verify's Check 1 instead, which flags rather than discards, mirroring the
paper's own manual item-by-item review role.

## Setup

```
cp .env.example .env
# fill in GUARDIAN_API_KEY, ANTHROPIC_API_KEY, and OPENAI_API_KEY
pip install requests beautifulsoup4 python-dotenv statsmodels
```

(`GOOGLE_API_KEY` is no longer needed -- it was only used by the now-removed
filter ensemble.)

## Pipeline (run in order)

```
# 1. Collect fresh articles across all 8 topics (incl. Politics, Culture)
python fetch_guardian.py --from-date 2026-06-01 --out data/raw_articles/guardian_v3.jsonl
python fetch_bbc_rss.py  --from-date 2026-06-01 --out data/raw_articles/bbc_v3.jsonl

# 2. Generate: matches the paper's actual CausalProbe-E process --
#    (a) summarize each raw article, (b) generate the Q&A from that summary,
#    shown a real CausalProbe-E item as a worked style/format example.
#    No causality pre-check -- the model writes a question every time,
#    matching the paper's Figure 14d prompt exactly; weak claims get caught
#    downstream by Verify (step 3), not here.
python generate_qa_causalprobe_e.py --in data/raw_articles/guardian_v3.jsonl data/raw_articles/bbc_v3.jsonl \
    --out ../benchmarks/CausalProbe2026/CausalProbe2026-E.raw.json --per-topic-target 20

# 3. Verify (gpt-4.1, different provider from the generator):
#    Check 1 faithfulness+soundness+relevance (one call) -> FLAG on fail
#    (kept in output with verify_check1="flagged" + reason, not discarded --
#    human makes the final call in step 4 below).
#    Check 2 blind answer-key integrity (separate call, marked answer withheld,
#    only runs if Check 1 passed) -> mismatch also FLAGS (verify_check2=
#    "mismatch" + verify_check2_independent_answer), does NOT auto-correct --
#    human decides which answer is actually right during step 4.
python verify_qa.py --in ../benchmarks/CausalProbe2026/CausalProbe2026-E.raw.json \
    --out ../benchmarks/CausalProbe2026/CausalProbe2026-E.verified.json

# 4. Manual pass (no formal scoring): read through CausalProbe2026-E.verified.json
#    (start with anything where verify_check1 is "flagged"/"error", or
#    verify_check2 is "mismatch" -- for mismatches, decide whether the
#    generator's original answer or the verifier's independent pick is
#    actually correct, and fix the "answer" field by hand if needed), and
#    write the IDs of any items to drop into a plain text file, e.g.:
#      42   # bad distractor, choice_3 also arguably correct
#      17
#    Then apply it:
python apply_drops.py --in ../benchmarks/CausalProbe2026/CausalProbe2026-E.verified.json \
    --drop-ids drop_ids.txt \
    --out ../benchmarks/CausalProbe2026/CausalProbe2026-E.dropped.json

# 5. Rebalance runs LAST, after drops -- trims every topic to the same count
#    (smallest surviving topic, or pass --target N explicitly), re-applying
#    position balancing per topic after trimming. This guarantees the actual
#    delivered file is balanced no matter how many items step 4 removed.
python rebalance_topics.py --in ../benchmarks/CausalProbe2026/CausalProbe2026-E.dropped.json \
    --out ../benchmarks/CausalProbe2026/CausalProbe2026-E.json
```

## Output schema

Matches `benchmarks/CausalProbe2024/CausalProbe-E.json` exactly on the fields
`main.py` / `prompts.py` need (`id`, `context`, `question`, `choice_1..4`,
`answer`), so it drops straight into the existing evaluation pipeline:

```
CUDA_VISIBLE_DEVICES=0 python ../main.py \
    --model_name <model> \
    --input_file benchmarks/CausalProbe2026/CausalProbe2026-E.json \
    --mode vanilla --metric multiple_choice_match \
    --prompt_name prompt_mcqa_cot_causalprobe --task qa \
    --result_fp_base ./result_logs/
```

Extra provenance fields (`topic`, `source_url`, `source`, `pub_date`,
`summary`, `verify_check2`) are also written for the report's validation
section; they're harmless for evaluation since `main.py` uses
`str.format_map()`, which ignores unused keys.

## Why no filter step (and why that matters here specifically)

The original paper's CausalProbe-E process never had a standalone
causal-content filter before generation, and its Figure 14d prompt never
asks the model to evaluate anything first either -- articles go straight
into summarize-then-generate, and the model just writes a question every
time. An earlier version of this pipeline added a 3-model filter ensemble
(extra rigor), and after that was removed, generation still kept its own
inline `no_causal_claim` self-check for a while (a compromise, still not
literally what the paper's prompt does). Both are now gone: since this
dataset's purpose is a direct **comparison** against the paper's own
reported results, the construction *process* needs to match as closely as
possible -- otherwise any difference in results could be a methodology
artifact rather than a genuine freshness effect. Weak/fabricated causal
claims that would have been caught by the filter or the self-check are now
caught downstream instead, by Verify's Check 1 (flags, doesn't discard) --
which plays the same role the paper's own manual item-by-item review did
after generation. (The filter ensemble idea, and its Fleiss'-kappa
inter-rater-agreement finding, is still worth a mention in the report as a
considered-and-reverted design choice.)

## Generation prompt, mapped to the paper

- **Step (a) - summarize**: matches Figure 14a exactly (one call, plain-text
  summary output).
- **Step (b) - generate**: matches Figure 14d's *structure* (worked example
  -> generate similar Q&A) closely -- the model is just asked to write a
  question, no self-check/decision step, same as the paper's actual prompt.
  Adapted in two ways from what's literally shown in the figure: (1) the
  false-cause-effect-pairs reference in 14d's shown text is
  CausalProbe-H-specific (from H's steps b/c, which E's process skips) and
  is dropped; (2) the worked example is a real item from
  `benchmarks/CausalProbe2024/CausalProbe-E.json` (id=1) rather than a
  CausalQA example, since that's the actual target format here.
- Both steps use `claude-sonnet-5` (Anthropic) for both calls, vs. the
  paper's GPT-3.5-turbo -- deliberately, so the generator sits outside the
  evaluation roster (not GPT-5.4 Nano / Gemini 3.5 Flash-Lite). This is a
  known, disclosed deviation from full methodological fidelity.

## Notes / limitations

- No officially published training cutoff exists for several roster models
  (Llama 3.2, DeepSeek-OCR2, Gemma 4 E2B, gpt-oss-20b, GLM-4.6V-Flash) -
  flag this in the report rather than assuming safety.
- BBC has no official content API; `fetch_bbc_rss.py` scrapes RSS + article
  pages, checks `robots.txt` before each fetch, and rate-limits requests.
  Non-profit research use only, matching the original CausalProbe-2024
  license terms for BBC/Guardian content.
- The generator/verifier LLMs are tools for *building* the benchmark -
  deliberately outside the evaluation roster, to avoid any
  contamination/circularity concerns.
- Step 3 (Verify) does NOT auto-discard on a Check 1 failure - it FLAGS the
  item (`verify_check1="flagged"` + a reason) and keeps it in the output;
  you decide keep-vs-drop per flagged item during Step 4's manual
  read-through (via `drop_ids.txt` + `apply_drops.py`). Filter
  `verify_check1 == "flagged"` (or `"error"`) in the JSON to find them
  quickly. Rebalance runs LAST (Step 5, after drops are applied), so however
  many items you drop, the final delivered file still ends up balanced
  across topics - that's specifically why the order is verify -> drop ->
  rebalance, not rebalance -> drop.

## Running the evals (closed-weight and open-weight)

Roster actually run: **API** - `gpt-5.4-nano`, `gemini-3.5-flash-lite`;
**open-weight (Ollama)** - `llama3.2:3b`, `qwen3.5:4b`, `deepseek-r1:7b`,
`gemma4:e4b`, `glm4:9b`. Each is run in two modes (`--mode vanilla` and
`--mode cot`) on the 88 CausalProbe2026-E items plus 88 COPA items (176
calls per model per mode). The script is `eval_closed_weight.py` (it handles
open-weight models too, via the `ollama` provider in `llm_client.py`).

**API models** (keys in `.env`):

    python eval_closed_weight.py --model gpt-5.4-nano:openai:gpt-5.4-nano --mode cot

**Open-weight models on a RunPod pod** (any host running Ollama works):

- Pod: 1x RTX 4090 (24 GB is enough for every model here), image
  `ollama/ollama:latest`, expose port `11434/http`, 40-50 GB container disk,
  env `OLLAMA_HOST=0.0.0.0:11434`, `NVIDIA_VISIBLE_DEVICES=all`,
  `NVIDIA_DRIVER_CAPABILITIES=compute,utility`.
- Start command (entrypoint `/bin/bash -c`):
  `nvidia-smi -L; ollama serve & sleep 10; for m in llama3.2:3b qwen3.5:4b deepseek-r1:7b gemma4:e4b glm4:9b; do ollama pull $m; done; wait`
- Put the pod's proxy URL in `.env`:
  `OLLAMA_BASE_URL=https://<pod-id>-11434.proxy.runpod.net`
- **Check the GPU is really used** before a long run. The container log
  must show `inference compute ... library=CUDA ... RTX 4090`; if it says
  `library=cpu` Ollama found no GPU and everything runs ~10x slower
  (this happened once on a community-cloud pod; a secure-cloud pod worked).
- Run, one model per label (label is the output file name):

      python eval_closed_weight.py --model llama3.2-3b:ollama:llama3.2:3b --mode cot --max-tokens 4096 --workers 4

- **Delete the pod when finished** - it bills by the hour (~$0.74/h secure
  4090) even when idle.

**Supplementary runs** (always saved under a different label, never
overwriting the standard run):

- `--prompt-suffix $'\nWrite your reasoning, then finish with a last line exactly in the form: Final answer: <number>'`
  with a `...-forced` label: for models that reason but never name a choice
  under the standard CoT prompt (Gemma most of all).
- `OLLAMA_THINK=false` (env var) with `--mode vanilla` and a `...-nothink`
  label: stops thinking models (Qwen3.5) from using the token budget on
  hidden thinking when the prompt says "do not explain".

**Scoring and reporting:**

- `summarize_results.py` - original scoring, writes `results/summary.json`.
- `rescore_results.py` - stricter answer extraction on the saved outputs
  (no model calls), writes `results/summary_rescored.json`. The original
  extractor missed answers like "the correct answer is: 3" and fell back to
  the last digit anywhere (often a step number), which understated CoT
  accuracy for several models. An item with no recoverable choice counts as
  wrong ("unanswered").
- `unanswered_report.py` - writes `results/unanswered_report.md` and
  `results/unanswered_cases.csv`: every unanswered item with its reason
  (`error`, `empty` = ran out of tokens while thinking, `no_choice` = text but
  no choice picked) and the raw model output.

## Paper-style sets and the "Not enough information" test

The paper-style E and H sets (built with the paper's own steps), the restored-all sets and the 5-choice test are described in
`../PIPELINE_PaperStyle.md` (stages, added rules, scripts, folders, rules for removing an item). Results and the paper comparison are in
`../results_paperstyle/RESULTS_SUMMARY.md`; where every dataset and result lives is in `../RESULTS_INDEX.md`.

Main commands (run from this folder; every run uses its own `--out-dir`):

    python generate_paperstyle_e.py --in data/raw_articles/paperstyle_E_pool.jsonl --out <E.raw.json> --per-topic-target 20 --overlap-instruction 3
    python generate_paperstyle_h.py --in data/raw_articles/paperstyle_H_pool.jsonl --out <H.raw.json> --per-topic-target 20 --context-instruction 2
    python verify_paperstyle.py --in <raw.json> --out <verified.json>
    python finalise_paperstyle.py --in <verified.json> --drop-ids <drop_ids.txt> --out <final.json> [--target-longest-share 0.35] [--prefer-ids <ids.txt>]
    python build_nei_variant.py --in <final.json> --out <final.nei.json>             # adds the fifth choice
    python eval_nei.py --dataset <final.nei.json> --source-name <name> --mode cot --model <label>:<provider>:<model> --out-dir <dir>
    python check_answer_in_context.py "<name>=<final.json>" --out <labels.json>      # add --provider google --model gemini-3.1-pro-preview for the second judge
    python ../results_paperstyle/build_two_judge_labels.py && python ../results_paperstyle/make_summary_nei.py && python ../results_paperstyle/make_results_summary.py

Open-weight runs need `OLLAMA_BASE_URL` set to the pod address (see "Running the evals" above); the run scripts in
`../results_paperstyle/*.sh` refuse to start without it.
