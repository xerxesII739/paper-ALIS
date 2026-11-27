# Paper-style CausalProbe2026 sets (E-style and H-style): pipeline

Purpose: build two fresh (2026) sets that follow the CausalProbe-2024 paper's own construction and do NOT require
the answer to be stated in the paragraph, so they can be compared like-for-like with the paper's 2024 data
(our current E/H state the answer in the paragraph, which makes them easier; see
`results_h_rewritten/comparison_E_H_Hrewritten.md` and `results_paper2024/comparison_paper2024_vs_ours.md`).

Nothing existing is replaced: new datasets, scripts and results go in new files/folders.

## Decisions
- Two sets: E-style (summarise -> question) and H-style (summarise -> correct pairs -> false pairs -> question),
  88 items each, from disjoint article halves.
- Prompts: the paper's own steps/sentences plus format lines (JSON, four choices, short paragraph). Not carried over:
  our E's "answerable directly from the summary, not outside knowledge", our "tempting wrong choices" line, our
  "paragraph must state the answer" line. Two rules were added after testing the first versions (see "Later steps"):
  one for E (wrong choices reuse the paragraph's wording) and one for H (the paragraph must not state the answer).
- Generator: an LLM, set by `GENERATOR_PROVIDER` / `GENERATOR_MODEL` in `paperstyle_common.py`; same temperatures as the E/H builds.
- Topics: assigned by CONTENT with a classifier (gpt-4.1-mini), not by site section. The Guardian "society" section is
  fetched as an extra source (NHS, social care, ...); a society article becomes Health only if the classifier says so.
  Health may be relaxed to a minimum of 8 items; total stays 88.
- Checkers (outside the evaluation roster): GPT-4.1 and Gemini 3.6 Flash (tested first). Rule: drop an item only if BOTH
  checkers disagree with the key. No abbreviation / premise automatic rule (handled in the item review, stage 4).
- Qwen3.5 4B: thinking OFF in all new runs.

## Stages
0. Test one call to Gemini 3.6 Flash.
1. Articles: fetch BBC + Guardian (incl. society) from 2026-09-15 -> safety screen (gpt-4.1-mini) -> pool with the
   unused 2026 articles from the earlier build -> label topics by content -> split into two disjoint halves (E / H).
2. Generate (about 20 per topic, up to 160 per set).
3. Check: blind pick by GPT-4.1, blind pick by Gemini 3.6 Flash, plausibility check (GPT-4.1), shortcut report
   (overlap and length; report only, not a filter).
4. Item-by-item review of every item by an LLM (not a person), from a text export of the items. Each drop goes in
   `<set>.drop_ids.txt` (id and reason, using the rules below).
5. Finalise: apply drops, rebalance to 88 (11 per topic).
6. Evaluate 7 models, Vanilla and CoT: API models first, then a pod for the open-weight models. Rescore, summarise.
7. Compare with the paper's 2024 samples and with our earlier E / H / H rewritten.
Then the 5-choice "not enough information" test, run on the paper's samples, on the new sets and on the restored-all sets.

## Which script does what (final versions only)
| stage | script |
|---|---|
| 1 articles | `fetch_guardian.py`, `fetch_bbc_rss.py`, `check_article_safety.py`, `remove_unsafe_articles.py`, `label_split_articles.py` |
| 2 generate | `generate_paperstyle_e.py`, `generate_paperstyle_h.py` (shared code in `paperstyle_common.py`) |
| 3 check | `verify_paperstyle.py`, `dataset_stats.py` (shortcuts), `check_answer_in_context.py`, `split_outside_kind.py` |
| 5 finalise | `finalise_paperstyle.py`, `swap_in_restored.py` |
| paper samples | `build_paper_sample.py` |
| 6 evaluate | `eval_closed_weight.py` (4 choices), `eval_nei.py` (5 choices), `rescore_results.py` |
| 7 summaries | `results_paperstyle/build_two_judge_labels.py`, `make_summary_nei.py`, `make_results_summary.py` |
| 5-choice files | `build_nei_variant.py` |

Run scripts (in `results_paperstyle/`): `run_api_E.sh`, `run_api_H2.sh`, `run_restoredall_api.sh` (API models), `run_open.sh`, `run_open_nei.sh`
(open-weight models; set `OLLAMA_BASE_URL` to the pod address first), `run_label_ours_gemini.sh` (second-judge labels).
Raw article text and the article safety file are kept out of git (`dataset_build/data/`), so stage 1 cannot be repeated from the
repository alone; the final datasets, the drop lists and the results are all in the repository.

## Folders (final versions)
```
benchmarks/CausalProbe2024_sample/ and _NEI/                    the paper's 88-question samples, 4 and 5 choices
benchmarks/CausalProbe2026-PaperStyle-E2/v3full/E.json          new E   (E.drop_ids.txt = items dropped in the review)
benchmarks/CausalProbe2026-PaperStyle-H2/v2full/H.json          new H   (H.drop_ids.txt)
benchmarks/CausalProbe2026-PaperStyle-NEI/                      new E / H with the fifth choice
benchmarks/CausalProbe2026-PaperStyle-RestoredAll/              restored-all E / H, 4 and 5 choices
results_paperstyle/                                             all results, labels and summaries (RESULTS_SUMMARY.md first)
```

## IMPORTANT: results never overwrite older results
The evaluation script saves `<model>_<mode>_results.json`, so the same model label would overwrite an older run.
EVERY run must pass its own `--out-dir` (e.g. `../results_paperstyle/E`), and `rescore_results.py` /
`unanswered_report.py` must be run with `--results-dir` on that folder.

## Success test
Each set should look like the 2024 samples: accuracy about 70% to 75% and the word-overlap shortcut about 36% to 45%
(our current E/H: 66% to 67%). If it misses, adjust the prompt once and regenerate.
Outcome: not met. On the 4-choice test the new sets average about 90% and restored-all about 84%, against 70-75% for the paper's
samples (see `results_paperstyle/RESULTS_SUMMARY.md`).

## Rules for removing an item
An item is removed if any one of these holds. Each removed id and its reason is in the `*.drop_ids.txt` file next to the dataset.
1. **Guess:** the marked answer depends on a fact that is not in the paragraph and cannot be reached with general knowledge.
2. **Ambiguous:** another choice also fits, or the two checkers split on the answer.
3. **Not a cause-effect question:** it asks for a purpose, a criticism, a description or a prediction, not a cause or an effect.
4. **Circular:** the marked answer just restates the question or the event being asked about.
5. **Unsupported link:** the paragraph only shows things happening at the same time, or a correlation, not a cause.
6. **Both checkers disagree with the key:** removed automatically (`finalise_paperstyle.py`).

Kept: questions that need general knowledge to answer (for example, basic physics), as long as one choice is clearly the best.
The plausibility check only flags items for review; it does not remove them on its own.

## Later steps (added after the first build)
Every option below is off by default; running the scripts without it reproduces the earlier files exactly (checked by rerunning `finalise_paperstyle.py` on the existing sets and getting identical output).
1. **E prompt rule** (`generate_paperstyle_e.py --overlap-instruction 3`): wrong choices reuse the paragraph's wording, the correct choice keeps only its key terms. Reason: in the first E the correct choice was the closest to the paragraph in 73% of items (paper 42%). Result: 24-27%.
2. **H prompt rule** (`generate_paperstyle_h.py --context-instruction 2`): the context gives the facts but not the cause-effect link. Reason: in the first H the paragraph stated the answer in about 71-76% of items (paper 30%).
3. **H selection** (`finalise_paperstyle.py --target-longest-share 0.35`): picks the 88 items so the correct choice is the longest in about 35% of items (paper 35%).
4. **Answer-in-paragraph check** (`check_answer_in_context.py`, `split_outside_kind.py`): labels each item stated / implied / outside, and splits outside into article-only versus general knowledge. Judges: GPT-4.1 and Gemini 3.1 Pro (preview; `--provider google --model gemini-3.1-pro-preview`, about 250 calls a day on our key, so run it serially). An item is 'in paragraph' or 'outside' only when both agree; otherwise 'uncertain'. The combined files `results_paperstyle/paper_labels_two_judges.json` and `our_labels_two_judges.json` are rebuilt from the saved judge outputs by `build_two_judge_labels.py`. The Gemini output for the paper's questions was made with `check_answer_in_context.py --provider google --model gemini-3.1-pro-preview --max-tokens 4000 --workers 2` on the two samples, then the same command on the items that came back as errors (daily limit).
5. **Restored versions** (`finalise_paperstyle.py --prefer-ids`, `swap_in_restored.py`): `RestoredAll` puts back all items dropped in the item review (E 16, H 22) and swaps them in for the same number of other items in the same topic (the other questions stay identical).
6. **5-choice 'Not enough information' test** (`build_nei_variant.py`, `eval_nei.py`): a fifth choice in a balanced random slot; the prompt says to use only the paragraph. Scoring: 'Not enough information' is right for outside items, the original answer for in-paragraph items; items the two judges disagree on are left out.
7. **Summaries:** `make_summary_nei.py` (summary_nei.md / .csv) and `make_results_summary.py` (RESULTS_SUMMARY.md); both read the saved files.

## Cost (estimates)
API about $6.5 (generation about $1.5 E + $4 H, checks about $0.8, API models about $0.15); pod about $1 to $2 per set.
Actual pod cost for the paper-style runs: about $2.70 (first runs on new E and H, 3 hours) and about $7.70 (the 5-choice and restored-all runs, 8.5 hours) at $0.89/h. About 45 minutes per set for 5 models x 2 modes is optimistic for the 5-choice sets.
