# RQ4 analysis: causal reasoning depth

This document compares our experiments with the CausalProbe-2024 paper (Chi et al., *Unveiling Causal Reasoning in Large
Language Models: Reality or Mirage?*, NeurIPS 2024, arXiv 2506.21215). All numbers come from
`results_paperstyle/RESULTS_SUMMARY.md` and the result folders listed in `RESULTS_INDEX.md`.

## Summary

On the paper's own questions, our setup reproduces its difficulty. But the evidence points away from the paper's
explanation. What makes questions hard is **whether the paragraph contains the answer, and how good the wrong choices
are**, not whether the article is fresh. When the answer is in the paragraph, modern models score 86-98%. The
"Not enough information" probe separates models more clearly than accuracy does.

## 1. The paper's argument

The paper's chain of reasoning:

1. The questions come from articles published after the models' training cut-off.
2. Models score lower on them than on older benchmarks (CausalProbe-E 0.62-0.76, against COPA 0.75-0.99).
3. So the drop comes from freshness: models can only recall causal knowledge (level-1) and cannot reason about new
   cases (level-2).

**Step 3 is where it is weakest.** Old and new benchmarks differ in more than freshness: in how the questions were built,
in how much the paragraph gives away, in the generator that wrote them, and in the format. The paper itself says its
paragraphs are short background and not the source of the answer (Section 6.1). That alone can explain lower scores.

## 2. Findings

**F1. We reproduce the paper's difficulty.** Our average over 7 models and 2 modes on its samples is 74.5% (E) and
69.9% (H), inside its range. Two years of model progress add only about 5-10 points: GPT-5.4 Nano scores 82% and 80%,
against GPT-3.5's 73% and 67%. *(Strong.)*

**F2. Difficulty follows missing information, not freshness.** Across 9 datasets, the share of questions that need
facts the paragraph does not give predicts accuracy almost perfectly (rank correlation -0.98):

| datasets | needs outside facts | 4-choice accuracy |
|---|---|---|
| old E, rewritten H | 0% | 96%, 90% |
| new H, new E | 2-8% | 90% |
| restored-all H, E | 22-23% | 84-85% |
| paper E, H | 26-32% | 70-75% |

All our 2026 sets are fresh, and they still range from 84% to 98% depending on design. *(Strong as a pattern. The 9
datasets are not independent and the labels are AI-made, so this is a strong association, not proof.)*

**F3. The paper's own questions show it directly.** On the paper's samples, averaged over all runs:

| question type | E | H |
|---|---|---|
| paragraph has the answer | 86% | 88% |
| outside, general knowledge | 56% | 49% |
| outside, article-only detail | 56% | 37% |

On its well-formed questions, models do almost as well as on ours. The paper's low totals come mostly from the 25-35%
of questions the paragraph cannot answer. *(Strong.)*

**F4. Models beat chance on unanswerable questions.** They score 37-56% where chance is 25%, by picking the most typical
causal story among weak wrong choices. That fits the paper's idea of level-1 (recalling plausible causes). It also shows
the benchmark cannot tell level-1 from level-2, because a high score can come from plausibility alone. *(Moderate.)*

**F5. Weak wrong choices are a second source of easiness.** Rewriting only the wrong choices of old H (same paragraphs,
same answers) lowered the two API models' accuracy from 98.3% to 94.6% (GPT-5.4 Nano from 96.6% to 88.6-90.9%; Gemini
barely changed). The rewritten H averages 90.3% over all seven models. Old E had obvious shortcuts: the correct choice was the longest 69% of the
time and the closest to the paragraph 67%. Our paper-style sets match the paper's shortcut levels, yet stay at about
90%. *(Strong.)*

**F6. CoT does not change reasoning accuracy; its apparent cost is about output format.** CoT looks 6-12 points worse
than Vanilla on every dataset. But in CoT mode 6-13% of answers cannot be read, against under 1% in Vanilla. On
questions with a readable answer, CoT and Vanilla differ by at most 1.5 points. That matches the paper's Table 2, where
CoT barely matters. *(Strong. Report it with the formatting caveat, or CoT will look harmful when it is not.)*

**F7. The "Not enough information" probe separates models.** On the paper's questions, models correctly say "Not enough
information" on 65-81% of the outside-knowledge questions. They wrongly say it on 7-16% of the answerable ones, and
this varies widely by model. GLM-4, GPT-5.4 Nano and DeepSeek-R1 rarely refuse when the answer is there (at most 11%).
Gemini and Llama refuse often (12-33%). Accuracy alone hides these differences. *(Moderate. The groups are small.)*

**F8. A confound in our own comparison: generator quality.** The paper's questions were written by GPT-3.5. Ours were
written by a much stronger model and then reviewed, so they are likely cleaner and more answerable. Some of the gap
between the paper's 70-75% and our 84-90% may come from item quality, separate from freshness or design.
*(An interpretation; not tested.)*

## 3. Conclusion for RQ4

1. **The paper's freshness explanation is not supported by our data.** Fresh questions are easy when the paragraph
   supports the answer. The paper's drop is explained mainly by missing information and weak question design.
   *(Confidence: high.)*
2. **On well-formed causal questions, current models perform strongly** (86-98%). In this format we found no evidence
   of a causal-reasoning failure. *(High.)*
3. **This format cannot distinguish level-1 from level-2 reasoning,** because plausible-cause selection also scores
   well. That claim of the paper is neither confirmed nor refuted by accuracy alone. *(Medium.)*
4. **Telling "supported by the paragraph" apart from "plausible from knowledge" is a measurable ability, and models
   differ on it.** The 5-choice probe is the clearest contribution of this work. *(Medium.)*

**What not to claim:** that our datasets are as hard as the paper's (they are not); that models do or do not reason at
level-2; that freshness has no effect at all (old and new articles were never compared with the same construction and
generator); or anything about the paper's G²-Reasoner or its multiple-answer set (CausalProbe-M), which were not
tested.

## 4. Process and workspace

**Strengths**

- No result was overwritten; every run has its own folder.
- One strict answer extractor (`rescore_results.py`) is used throughout.
- The removal rules and every drop reason are documented (`PIPELINE_PaperStyle.md`, `*.drop_ids.txt`).
- The label files and summaries regenerate from saved files; this was checked from a clean copy of the repository.
- The work is in the team's `04_causal_reasoning_depth` folder, without changing the existing files from the
  consolidation.

**Weaknesses**

- The item-by-item review was done by an LLM from the same family as the generator, so it is not independent of it.
  Only the answer-in-paragraph labels were checked by a person (section 5), and by one labeller.
- 88 questions per set gives about ±6-9 points of noise for a single run.
- The raw article text is not in git, so the generation step cannot be repeated from the repository alone.

**Cost:** about $10.40 of RunPod time for the paper-style runs ($2.70 and $7.70), about $3.30 earlier for the paper
samples, plus small API costs.

## 5. Human check of the labels

The "outside" and "in paragraph" labels behind F2, F3 and F7 and the 5-choice scoring come from two AI judges
(GPT-4.1 and Gemini 3.1 Pro). To check them, one person labelled 50 of our 2026 questions without seeing the AI labels,
using the same stated / implied / outside definition the judges had. The 50 are all 38 questions both judges called
"outside" in restored-all E and H, plus 12 that both called answerable (3 each from new E, new H, restored-all E and
restored-all H, drawn at random with a fixed seed). The selection is done by script
(`human_audit_nei/audit_2026/build_nei_audit_sheet_2026.py`).

| judges' group | questions | the human agrees | 95% CI |
|---|---|---|---|
| needs outside facts | 38 | 35 (92%) | 79% to 97% |
| answer in the paragraph | 12 | 11 (92%) | 65% to 98% |

Cohen's kappa on the two groups is 0.79 against each judge (95% interval 0.56 to 0.95); on the three labels it is 0.71
(GPT-4.1) and 0.76 (Gemini). The 3 disagreements on outside questions are all in restored-all H, where the human judged
the answer to be in the paragraph. So if the judges err, they lean toward calling a question "outside" a little too
often, and a small share of the outside group may really be answerable. Full tables: `human_audit_nei/audit_2026/nei_audit_2026_results.md`.

*Limits.* One labeller. The sample was built on purpose (every outside question, few answerable ones), so read the
per-group rates before kappa. The answerable group is only 12 questions, hence the wide interval. The "uncertain"
questions (judges disagree) were not part of this audit.

An earlier audit on 30 of the paper's own CausalProbe-2024 questions (`human_audit_nei/`) agreed on 23 of 24 scoring
questions (96%), with kappa 0.80 (GPT-4.1) and 0.68 (Gemini). It is kept as a side result; the 2026 audit is the one that
covers the sets this document is about.

## 6. Next step

Present the 5-choice "Not enough information" probe as the main RQ4 contribution, with confidence intervals in the
tables.
