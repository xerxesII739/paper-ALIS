# Where everything is (RQ4, causal-reasoning depth)

Start with `results_paperstyle/RESULTS_SUMMARY.md` (all tables and findings) and `PIPELINE_PaperStyle.md` (how the paper-style sets were built).
All sets have 88 questions. "Open-weight" = the 5 Ollama models (Llama, Qwen thinking-off, DeepSeek-R1, Gemma, GLM-4); the two API models were run on every set.

| dataset | file | results folder | open-weight run |
|---|---|---|---|
| paper E, 4 choices | `benchmarks/CausalProbe2024_sample/CausalProbe2024-E.sample88.json` | `results_paper2024/E` | yes |
| paper H, 4 choices | `benchmarks/CausalProbe2024_sample/CausalProbe2024-H.sample88.json` | `results_paper2024/H` | yes |
| paper E / H, 5 choices | `benchmarks/CausalProbe2024_sample_NEI/` | `results_paperstyle/nei/paper_E`, `paper_H` | yes |
| old E | `benchmarks/CausalProbe2026/CausalProbe2026-E.json` | `results` | yes |
| old H (kept as a record) | `benchmarks/CausalProbe2026/CausalProbe2026-H.json` | `results_h` | API only |
| rewritten H | `benchmarks/CausalProbe2026/CausalProbe2026-H.rewritten.json` | `results_h_rewritten` | yes |
| new E, 4 choices | `benchmarks/CausalProbe2026-PaperStyle-E2/v3full/E.json` | `results_paperstyle/E` | yes |
| new H, 4 choices | `benchmarks/CausalProbe2026-PaperStyle-H2/v2full/H.json` | `results_paperstyle/H2` | yes |
| new E / H, 5 choices | `benchmarks/CausalProbe2026-PaperStyle-NEI/` | `results_paperstyle/nei/ours_E`, `ours_H` | yes |
| restored-all E / H, 4 choices | `benchmarks/CausalProbe2026-PaperStyle-RestoredAll/E.json`, `H.json` | `results_paperstyle/restoredall/E_4choice`, `H_4choice` | yes |
| restored-all E / H, 5 choices | `benchmarks/CausalProbe2026-PaperStyle-RestoredAll/E.nei.json`, `H.nei.json` | `results_paperstyle/restoredall/E_5choice`, `H_5choice` | yes |

Other files in `results_paperstyle/`: `summary_nei.md` / `.csv` (5-choice test), `RESULTS_SUMMARY.md` (everything), `paper_labels_two_judges.json` and
`our_labels_two_judges.json` (which questions need outside knowledge, from two AI judges), `answer_in_context*.json` and `gem31_*.json` (the single-judge outputs),
`outside_kind*.json` (article-only versus general knowledge), `run_*.sh` (how the runs were launched).
