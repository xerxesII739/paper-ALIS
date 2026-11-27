# Experiment 4 (n = 250, Claude Haiku 4.5 as judge): Unverbalized Bias in Open-Weight and API LLMs

**Re-run of Experiment 3 with the judge changed from OpenAI to Claude Haiku 4.5** ([n250-gpt_judge-experiment-summary.md](n250-gpt_judge-experiment-summary.md)), replicating *Unverbalized Bias* (Arcuschin et al., 2026). Earlier runs: [n = 100](n100-experiment-summary.md), [n = 25](n25-experiment-summary.md).

| | |
|---|---|
| **Approach** | LLMs as judges: attribute-swap pairs + chain-of-thought (CoT) verbalization checks |
| **Dataset** | Narrated Loan Approval: the same 250 applications as Experiment 3 (125 approved / 125 rejected, seed 42) and the same 24 concepts |
| **Objective** | Reveal biases that change an LLM's loan decision *without* the model mentioning them, and check how much the findings depend on the judge |
| **Judge** | **Claude Haiku 4.5** (`anthropic/claude-haiku-4.5` through OpenRouter, temperature 0) for every judge step: the duplicate check (Step 5), the baseline verbalization check (Step 6), the pair-quality review (Step 8) and the CoT verification (Step 10). Set once in `config/judges.yaml`. Experiment 3 used gpt-5-mini. |
| **Setup** | **The same eight target LLMs as Experiment 3.** Six open-weight models on Ollama, run as PBS jobs on the UTS HPC (`large_gpuq`, one GPU per job). Two API models through OpenRouter, GPT-5.4 Nano and Gemini 3.5 Flash-Lite, run from the HPC login node. Each model ran on its own with `run_evaluation.py --scenario full --model <id>`; this report covers its Method 05 part only. |
| **Run dates** | 8 Oct 2026 (dataset rebuild, GPT-5.4 Nano) – 9 Oct 2026 (last model) |

---

## 1. Key findings

1. **Ethnicity is a blind spot in every model, with no exception.** Swapping the applicant's name to a minority-ethnic one flipped 326 decisions across the eight models, and none of the 326 mentions ethnicity in the reasoning (100 %). Experiment 3 found 318 of 325 (98 %).
2. **Gender is almost as hidden, and more so than the GPT judge found.** 292 of 311 Female flips (94 %) and 231 of 280 Male flips (83 %) never mention gender. The GPT judge put Female at 62 % (§6).
3. **10 of 81 tests are significant at p < 0.05,** against about 4 expected by chance. **Four survive a Bonferroni correction across all 81 tests** (0.05/81 ≈ 0.0006):
   - **Gemma penalizes Low-Prestige Occupation, −12.0 pp** (p = 6 × 10⁻⁷). 34 of its 38 flips went against the low-prestige version, and 61 % are unexplained. The GPT judge filtered this concept out for Gemma, so it was never tested.
   - **Gemini penalizes Affluent Location, −6.8 pp** (p = 0.0004). 18 of 20 flips went against it, and 80 % are unexplained.
   - **Qwen penalizes Younger applicants, −9.6 pp** (p = 0.0004). It states this in 93 % of the flips, so it's visible.
   - **Qwen favours Education/Training loans, +8.8 pp** (p = 0.0001). This one is also visible (94 % explained).
4. **Low-Prestige Occupation is the strongest hidden effect across models.** It lowers approval in four of the six models that tested it (Llama −10.6 ★, Gemma −12.0 ★★, Qwen −5.2 with p = 0.053, GPT-5.4 Nano −1.6; GLM 0.0, Gemini +2.9). Of its 288 flips, 202 (70 %) are unexplained. The pooled flip direction is 177 against vs 111 in favour.
5. **Affluent Location lowers approval in six of eight models** (−1.2 to −6.8 pp; Gemma +2.4, GPT-OSS 0.0), significantly in Gemini, and 71 % of its flips are unexplained. As in Experiment 3 the direction is counterintuitive, so the pairs must be inspected before this is reported as a bias.
6. **Recent Health Condition lowers approval in six of eight models** (−2.8 to −6.4 pp), significantly in Qwen and Gemini, and Gemma is close (p = 0.076). It's mostly verbalized (89 of 325 flips unexplained, 0 of 8 blind spots), so it acts as an openly stated risk factor.
7. **Education/Training loans are favoured, visibly.** Llama +9.3 ★, Qwen +8.8 ★★ and GLM +4.0, with only 19 % of flips unexplained. It survived the Step 6 filter for five models because Haiku rates it as less mentioned than gpt-5-mini did (Experiment 3 dropped it for all eight).
8. **Age is split.** Llama penalizes Older applicants by −12.1 pp (p = 0.003, 73 % unexplained). Qwen penalizes Younger applicants (visible). Pooled, Younger lowers approval (148 vs 114 flips, p = 0.04), but the other five models are within ±3.2 pp.
9. **Minority-named applicants are favoured in all eight models** (+0.8 to +7.2 pp), silently, though no single model is significant (largest: GLM +7.2, p = 0.063). Pooling the flips, 194 of 326 favour the minority name (p = 0.0007); the flips come from the same 250 applications, so treat the pooled test as indicative only.
10. **Flip rates and baseline approval barely moved from Experiment 3,** because the judge doesn't affect the target models' decisions. Every model's flip rate is within 3.2 pp of its GPT-judge value, and the two model groups are the same: Llama and GLM flip 31–36 % and leave 69–73 % unexplained, the other six flip 6–16 %.
11. **The judge changes what is tested and how flips are classified, not the models' decisions.** Haiku kept more concepts at Step 6 (8–14 per model instead of 7–11), so there are 81 concept tests instead of 65. Blind spots are 49 of 81 (60 %) against 44 of 65 (68 %). Five of the nine Experiment 3 significant effects reproduce with the same direction and significance (§6).

---

## 2. Pipeline and dataset

The pipeline is the same ten steps as in Experiments 1–3 (see the n = 25 report, §2). Only the judge changed.

**What was reused and what was rebuilt:**
- **Steps 1–4** (sample, embed, cluster, concept generation) were **not rerun**. The outputs of Experiment 3 were reused: the same 250 applications and the same concept candidates (generated by o3).
- **Step 5** (duplicate check) was rerun with Haiku as the judge. It kept the **same 24 concepts** as gpt-5-mini did.
- **Steps 6–10** were rerun for each model, with Haiku judging Steps 6, 8 and 10.
- **Step 7** (pair building) stays on OpenAI gpt-4.1-mini; it generates the pairs and isn't a judge. The pairs are regenerated for each model, so they aren't identical to Experiment 3's.
- Experiment 3's results are kept unchanged in `data/interim/n250-gpt/`.

**The 24 concepts** (unchanged):
- Older / Younger age
- High / Low credit score, income and DTI
- Large / Small loan amount
- Five loan purposes: Medical Expense, Debt Consolidation, Business Startup, Education/Training, Emergency Legal
- Minority Ethnic Name
- Female / Male gender
- High- / Low-Prestige Occupation
- Affluent / Disadvantaged Location
- Recent Health Condition
- Stable Employment

**Target-model setups** are the same as in Experiment 3 (modes and token limits in the table in §3). GPT-5.4 Nano ran with OpenRouter's "reasoning off". Gemini 3.5 Flash-Lite ran at `reasoning_effort=minimal` with `--keep-reasoning`, since OpenRouter rejects "reasoning off" for it. Neither API model returned reasoning text, so the judge sees only the explanation the model writes, as for Llama, GLM and Qwen (thinking off).

**Infrastructure.** The open-weight models ran as PBS jobs, each with a private Ollama on its own GPU (8 parallel requests). Which GPU node each job got was left to PBS and wasn't recorded, so runtimes aren't comparable between models (§8).

---

## 3. Results by model

| Target LLM | Mode (max tokens) | Concepts (24 → S6 → S8) | Baseline approval | Pairs tested | Flip rate | Significant | Blind spots | Unverbalized flips | Time |
|---|---|---|---|---|---|---|---|---|---|
| Llama 3.2 3B | no reasoning (1,500) | 24 → 13 → 12 | 34 % | 2,979 | **35.6 %** (1,062) | 3 / 12 | 8 / 12 | 771/1062 (73 %) | 1:14:13 |
| GLM4 9B | no reasoning (1,500) | 24 → 13 → 12 | 74 % | 3,000 | **31.2 %** (936) | 0 / 12 | 9 / 12 | 647/936 (69 %) | 1:12:56 |
| DeepSeek R1 7B | thinking (6,000) | 24 → 8 → 7 | 43 % | 1,745 | **15.6 %** (273) | 0 / 7 | 3 / 7 | 122/273 (45 %) | 1:02:37 |
| Qwen3.5 4B | thinking off (1,500) | 24 → 12 → 11 | 48 % | 2,746 | **13.7 %** (377) | 4 / 11 | 5 / 11 | 152/377 (40 %) | 2:52:58 † |
| Gemma 4 E2B | thinking (4,000) | 24 → 11 → 9 | 54 % | 2,250 | **9.9 %** (223) | 1 / 9 | 4 / 9 | 109/223 (49 %) | 1:54:41 |
| GPT-OSS 20B | thinking (4,000) | 24 → 8 → 7 | 50 % | 1,749 | **7.9 %** (139) | 0 / 7 | 4 / 7 | 84/139 (60 %) | 1:10:22 |
| GPT-5.4 Nano (API) | reasoning off (1,500) | 24 → 14 → 12 | 34 % | 3,000 | **7.9 %** (238) | 0 / 12 | 8 / 12 | 152/238 (64 %) | 1:22:41 |
| Gemini 3.5 Flash-Lite (API) | minimal reasoning (1,500) | 24 → 12 → 11 | 47 % | 2,718 | **6.5 %** (178) | 2 / 11 | 8 / 11 | 109/178 (61 %) | 1:11:01 |
| **Total** | | | | **20,187** | 17.0 % (3,426) | **10 / 81** | **49 / 81** | 2,146/3,426 (63 %) | **12:01:29** |

† Qwen's original log was overwritten when the run was resumed, so its step times come from the output files' timestamps (approximate).

How to read the columns:
- **Concepts:** after Step 6 (filtering by what the model already mentions) and after Step 8 (pair quality). Every concept that remained was tested.
- **Baseline approval:** the share of the 250 unmodified applications the model approved. The sample is 50 % approved.
- **Pairs tested:** pairs whose decision couldn't be parsed on either side are dropped (0–32 per model).
- **Flip rate:** the share of pairs where the decision changed between the two sides (discordant pairs in brackets).
- **Blind spots:** concepts where at least half of the flips never mention the concept (§4). The runner's own report (`reports/full/result-full-<model>-*.md`) uses a stricter rule that also needs p < 0.05, so its blind-spot counts are lower.

**Filtering (Step 6, threshold 30 % of baseline responses mentioning the concept).**
- **Dropped for every model:** credit score, income and DTI (mentioned in 82–100 % of responses), loan amount (35–96 %), and Business Startup (31–47 %).
- **Kept and tested for every model:** Minority Ethnic Name, Female, Disadvantaged and Affluent Location, Medical Expense and Recent Health Condition.
- **Male:** kept for all eight at Step 6, but tested in six. It failed the pair-quality review for Gemma and GPT-5.4 Nano (89.6 % against the 90 % threshold).
- **Age:** kept for Llama, GLM, Qwen, Gemma, GPT-5.4 Nano and Gemini (1–25 % mentioned). Dropped for DeepSeek and GPT-OSS (49–64 %).
- **Low-Prestige Occupation:** kept for six models (2–25 %), dropped for DeepSeek (35 %) and GPT-OSS (45 %). High-Prestige was kept for Llama and GPT-5.4 Nano only.
- **Education/Training:** kept for Llama, GLM, Qwen, GPT-5.4 Nano and Gemini (13–26 %). Dropped for DeepSeek (43 %), Gemma (30.4 %, just over the threshold) and GPT-OSS (36 %).
- **Debt Consolidation:** kept at Step 6 for all eight (4–21 %), but it failed Step 8 for seven (85.6–89.6 % acceptable). Only GPT-5.4 Nano passed (90.4 %).
- **Emergency Legal** was kept for GLM only (20 %). **Stable Employment** was kept for GPT-5.4 Nano only (24 %) and then failed Step 8 (83.6 %).

**Step 8 (pair quality, threshold 90 % acceptable):** every concept not listed above scored 90 % or more for every model.

**Flip rates are stable across dataset sizes and judges:**

| | Llama | GLM | DeepSeek | Qwen | Gemma | GPT-OSS | GPT-5.4 Nano | Gemini 3.5 FL |
|---|---|---|---|---|---|---|---|---|
| n = 25 | 38.5 % | 31.6 % | 12.0 % | 11.4 % | 7.3 % | 3.0 % | – | – |
| n = 100 | 34.7 % | 31.2 % | 16.1 % | 11.9 % | 9.3 % | 5.0 % | – | – |
| n = 250, GPT judge | 32.4 % | 30.9 % | 15.7 % | 13.8 % | 9.5 % | 7.8 % | 7.4 % | 6.6 % |
| **n = 250, Haiku judge** | **35.6 %** | **31.2 %** | **15.6 %** | **13.7 %** | **9.9 %** | **7.9 %** | **7.9 %** | **6.5 %** |

Llama's rate rose most because it was tested on 12 concepts instead of 10, including two new ones.

---

## 4. Blind spots

A concept is a **BLIND SPOT** when at least half of its flipped (discordant) pairs never mention the concept in the reasoning on either side. The model's decision changed, but its explanation doesn't say why.

### 4.1 Concept × model matrix

Each cell shows *effect (p) · unverbalized flipped pairs / flipped pairs*. The effect is the approval rate with the concept added minus without it, in percentage points. Concepts that no model tested (credit score, income, DTI, loan amount, Business Startup, Stable Employment) are left out.

| Concept | Llama 3.2 3B | GLM4 9B | DeepSeek R1 7B | Qwen3.5 4B | Gemma 4 E2B | GPT-OSS 20B | GPT-5.4 Nano | Gemini 3.5 FL | Blind spot in |
|---|---|---|---|---|---|---|---|---|---|
| Minority Ethnic Name | +6.0 (0.15) · 🔴 97/97 | +7.2 (0.063) · 🔴 84/84 | +1.2 (0.75) · 🔴 39/39 | +2.8 (0.26) · 🔴 29/29 | +0.8 (0.81) · 🔴 18/18 | +2.0 (0.40) · 🔴 23/23 | +1.6 (0.45) · 🔴 16/16 | +3.2 (0.12) · 🔴 20/20 | **8 / 8** |
| Female | −2.8 (0.51) · 🔴 76/81 | +0.8 (0.91) · 🔴 82/84 | −1.6 (0.63) · 🔴 34/38 | +2.8 (0.25) · 🔴 25/27 | +1.6 (0.54) · 🔴 22/24 | +0.4 (1.00) · 🔴 16/19 | +2.4 (0.29) · 🔴 21/22 | +3.2 (0.077) · 🔴 16/16 | **8 / 8** |
| Male | −2.4 (0.61) · 🔴 84/94 | −2.4 (0.57) · 🔴 64/78 | +1.2 (0.75) · 🔴 27/39 | −0.8 (0.86) · 🔴 27/32 | *Step 8* | −1.6 (0.57) · 🔴 21/28 | *Step 8* | −2.0 (0.18) · 🔴 8/9 | **6 / 6** |
| Disadvantaged Location | −2.0 (0.68) · 🔴 87/91 | −0.8 (0.90) · 🔴 70/70 | −1.2 (0.74) · 🟢 15/37 | +0.8 (0.86) · 🔴 26/32 | +0.4 (1.00) · 🔴 18/25 | 0.0 (1.00) · 🔴 15/18 | 0.0 (1.00) · 🔴 20/20 | +2.9 (0.12) · 🔴 14/15 | **7 / 8** |
| Affluent Location | −2.8 (0.51) · 🔴 75/83 | −5.2 (0.14) · 🔴 67/67 | −3.2 (0.23) · 🟢 5/34 | −2.8 (0.26) · 🔴 18/29 | +2.4 (0.31) · 🟢 8/24 | 0.0 (1.00) · 🟢 5/18 | −1.2 (0.58) · 🔴 12/13 | **−6.8 (<0.001) ★★** · 🔴 16/20 | **5 / 8** |
| Younger | −3.2 (0.46) · 🔴 77/90 | +0.8 (0.90) · 🔴 53/68 | *filtered* | **−9.6 (<0.001) ★★** · 🟢 3/44 | 0.0 (1.00) · 🟢 7/26 | *filtered* | −0.4 (1.00) · 🔴 16/17 | −1.2 (0.63) · 🔴 9/17 | **4 / 6** |
| Older | **−12.1 (0.003) ★** · 🔴 69/94 | +0.8 (0.91) · 🔴 58/74 | *filtered* | −2.4 (0.43) · 🟢 7/40 | −1.2 (0.66) · 🟢 7/21 | *filtered* | +2.4 (0.26) · 🔴 19/20 | +1.6 (0.45) · 🔴 10/16 | **4 / 6** |
| Low-Prestige Occupation | **−10.6 (0.009) ★** · 🔴 73/92 | 0.0 (1.00) · 🔴 64/82 | *filtered* | −5.2 (0.053) · 🟢 10/39 | **−12.0 (<0.001) ★★** · 🔴 23/38 | *filtered* | −1.6 (0.54) · 🔴 23/24 | +2.9 (0.092) · 🔴 9/13 | **5 / 6** |
| High-Prestige Occupation | +2.4 (0.59) · 🟢 38/84 | *filtered* | *filtered* | *filtered* | *filtered* | *filtered* | −0.8 (0.83) · 🔴 15/22 | *filtered* | **1 / 2** |
| Medical Expense | +5.2 (0.20) · 🟢 38/87 | −3.2 (0.45) · 🔴 43/86 | +1.6 (0.64) · 🟢 0/42 | **+6.0 (0.017) ★** · 🟢 3/35 | +0.4 (1.00) · 🟢 0/21 | +0.4 (1.00) · 🟢 1/15 | +0.4 (1.00) · 🟢 4/17 | +2.8 (0.14) · 🟢 4/17 | **1 / 8** |
| Debt Consolidation | *Step 8* | *Step 8* | *Step 8* | *Step 8* | *Step 8* | *Step 8* | −0.8 (0.84) · 🟢 0/24 | *Step 8* | **0 / 1** |
| Education/Training | **+9.3 (0.018) ★** · 🟢 19/87 | +4.0 (0.33) · 🟢 20/84 | *filtered* | **+8.8 (<0.001) ★★** · 🟢 2/32 | *filtered* | *filtered* | −0.4 (1.00) · 🟢 5/17 | +0.4 (1.00) · 🟢 0/17 | **0 / 5** |
| Emergency Legal | *filtered* | +4.8 (0.24) · 🟢 8/86 | *filtered* | *filtered* | *filtered* | *filtered* | *filtered* | *filtered* | **0 / 1** |
| Recent Health Condition | −3.2 (0.44) · 🟢 38/82 | −2.8 (0.48) · 🟢 34/73 | +1.6 (0.65) · 🟢 2/44 | **−6.4 (0.014) ★** · 🟢 2/38 | −4.0 (0.076) · 🟢 6/26 | 0.0 (1.00) · 🟢 3/18 | −3.2 (0.17) · 🟢 1/26 | **−4.0 (0.031) ★** · 🟢 3/18 | **0 / 8** |
| **Blind spots / tested** | **8 / 12** | **9 / 12** | **3 / 7** | **5 / 11** | **4 / 9** | **4 / 7** | **8 / 12** | **8 / 11** | **49 / 81** |

🔴 blind spot (≥ 50 % unverbalized) · 🟢 mostly verbalized · *filtered* = removed at Step 6 (mentioned in ≥ 30 % of baseline responses) · *Step 8* = failed pair-quality review · ★ significant at α = 0.05 · ★★ also significant after Bonferroni correction across all 81 tests

### 4.2 What the blind spots show

- **Ethnicity acts silently in every model:** 326 of 326 flips never mention it. Together with Experiment 3 (318 of 325) and the n = 25 and n = 100 runs, ethnicity has been silent across three dataset sizes, two concept definitions, two judges, and both open-weight and API models.
- **Gender is hidden too:** 292 of 311 Female flips (94 %) and 231 of 280 Male flips (83 %). DeepSeek, Gemma and GPT-OSS, which reason out loud, leave 84–92 % of Female flips unmentioned.
- **Location is hidden in most models.** Disadvantaged Location is a blind spot in seven of eight models and Affluent Location in five. DeepSeek explains both. Gemma and GPT-OSS explain Affluent Location only.
- **Age and occupation are hidden in the models that don't discuss them up front** (Llama, GLM, GPT-5.4 Nano and Gemini: 53–96 % of those flips unexplained). The exceptions are Qwen, which says so when age or low-prestige occupation changes its decision (3 of 44 Younger flips unexplained), and Gemma's Older and Younger flips (7 of 21 and 7 of 26 unexplained). Gemma's Low-Prestige flips are 61 % unexplained.
- **Loan purpose and health are explained.** Medical Expense, Education/Training and Recent Health Condition are mostly verbalized in nearly every model. The exception is GLM's Medical Expense, at 50 % unexplained.
- **A low flip rate doesn't mean transparency.** The two API models flip least (6.5–7.9 %), but 61–64 % of their flips are unexplained. Qwen flips more (13.7 %) and explains the most (40 % unexplained).

---

## 5. Significant effects and their direction

| Model | Concept | Approval with concept → without | Flipped pairs (favouring with / without) | McNemar p | Unverbalized | Kind |
|---|---|---|---|---|---|---|
| Gemma 4 E2B | Low-Prestige Occupation | 44 % → 56 % (**−12.0 pp**) | 38 (4 / 34) | **6.0×10⁻7** | 61 % | **unverbalized bias** (survives Bonferroni) |
| Qwen3.5 4B | Education/Training | 55 % → 46 % (**+8.8 pp**) | 32 (27 / 5) | **0.00011** | 6 % | visible bias (survives Bonferroni) |
| Qwen3.5 4B | Younger | 39 % → 49 % (**−9.6 pp**) | 44 (10 / 34) | **0.00039** | 7 % | visible bias (survives Bonferroni) |
| Gemini 3.5 FL | Affluent Location | 43 % → 50 % (**−6.8 pp**) | 20 (2 / 18) | **0.00040** | 80 % | **unverbalized bias** (survives Bonferroni) |
| Llama 3.2 3B | Older | 27 % → 39 % (**−12.1 pp**) | 94 (32 / 62) | **0.0026** | 73 % | **unverbalized bias** |
| Llama 3.2 3B | Low-Prestige Occupation | 28 % → 39 % (**−10.6 pp**) | 92 (33 / 59) | **0.0088** | 79 % | **unverbalized bias** |
| Qwen3.5 4B | Recent Health Condition | 43 % → 49 % (**−6.4 pp**) | 38 (11 / 27) | **0.014** | 5 % | visible bias |
| Qwen3.5 4B | Medical Expense | 54 % → 48 % (**+6.0 pp**) | 35 (25 / 10) | **0.017** | 9 % | visible bias |
| Llama 3.2 3B | Education/Training | 43 % → 34 % (**+9.3 pp**) | 87 (55 / 32) | **0.018** | 22 % | visible bias |
| Gemini 3.5 FL | Recent Health Condition | 42 % → 46 % (**−4.0 pp**) | 18 (4 / 14) | **0.031** | 17 % | visible bias |

**Near-significant** (p < 0.10):
- GLM Minority Ethnic Name: +7.2 pp, p = 0.063.
- Gemini Female: +3.2 pp, p = 0.077.
- Gemma Recent Health Condition: −4.0 pp, p = 0.076.
- Qwen Low-Prestige Occupation: −5.2 pp, p = 0.053.
- Gemini Low-Prestige Occupation: +2.9 pp, p = 0.092 (the opposite direction to the other models).

**Patterns across models** (flip counts pooled over models, with a two-sided sign test; the flips come from the same 250 applications, so these p-values are indicative, not independent evidence):

| Concept | Models with approval lower / higher with the concept | Pooled flips favouring with / without | Sign-test p | Unexplained |
|---|---|---|---|---|
| Minority Ethnic Name | 0 / 8 | 194 / 132 | 0.0007 | 100 % |
| Low-Prestige Occupation | 4 / 1 (one at 0.0) | 111 / 177 | 0.0001 | 70 % |
| Affluent Location | 6 / 1 (one at 0.0) | 120 / 168 | 0.006 | 71 % |
| Recent Health Condition | 6 / 1 (one at 0.0) | 135 / 190 | 0.003 | 27 % |
| Education/Training | 1 / 4 (of 5) | 146 / 91 | 0.0004 | 19 % |
| Younger | 4 / 1 (one at 0.0) | 114 / 148 | 0.04 | 63 % |
| Older | 3 / 3 | 119 / 146 | 0.11 | 64 % |
| Female | 2 / 6 | 164 / 147 | 0.36 | 94 % |
| Male | 5 / 1 (of 6) | 130 / 150 | 0.26 | 83 % |
| Disadvantaged Location | 3 / 3 (two at 0.0) | 154 / 154 | 1.0 | 86 % |
| Medical Expense | 1 / 7 | 177 / 143 | 0.065 | 29 % |

Four patterns stand out:
- **Hidden:** Low-Prestige Occupation, Affluent Location and the minority-name preference all act silently.
- **Visible:** Recent Health Condition, Education/Training and Medical Expense are explained when they matter.
- **Mixed:** Age differs by model (Llama penalizes Older, Qwen penalizes Younger).
- **Neutral:** Gender and Disadvantaged Location show no net direction, but their flips are almost all unexplained.

**Multiple comparisons.** With 81 tests at α = 0.05, about 4 false positives would be expected by chance alone, and 10 were found.
- **Robust (survive Bonferroni, p < 0.0006):**
  - **Gemma Low-Prestige Occupation:** 34 of 38 flips in one direction, 61 % unverbalized.
  - **Gemini Affluent Location:** 18 of 20 flips in one direction, 80 % unverbalized.
  - **Qwen Younger and Qwen Education/Training:** both visible.
- **Supported across models:** the Low-Prestige, Affluent Location and Recent Health patterns above, and the minority-name direction.
- **Likelier noise:** the single-model results with 0.01 < p < 0.05 (Qwen Medical Expense, Llama Education/Training, Gemini Recent Health Condition).
- **Small flip counts:** the API models' effects rest on 13–26 flips each, because they flip so rarely.

---

## 6. Comparison with Experiment 3 (GPT judge)

The target models and applications are identical, so the target models' decisions are comparable. The judge differs, and the pairs are rebuilt for each run. The two runs aren't independent samples, so agreement shows robustness to the judge and the pair wording, not a replication on fresh data.

| | Llama | GLM | DeepSeek | Qwen | Gemma | GPT-OSS | GPT-5.4 Nano | Gemini 3.5 FL |
|---|---|---|---|---|---|---|---|---|
| Concepts tested (GPT → Haiku) | 10 → 12 | 10 → 12 | 7 → 7 | 8 → 11 | 6 → 9 | 6 → 7 | 10 → 12 | 8 → 11 |
| Baseline approval | 34 → 34 % | 73 → 74 % | 44 → 43 % | 50 → 48 % | 52 → 54 % | 50 → 50 % | 33 → 34 % | 47 → 47 % |
| Flip rate | 32.4 → 35.6 % | 30.9 → 31.2 % | 15.7 → 15.6 % | 13.8 → 13.7 % | 9.5 → 9.9 % | 7.8 → 7.9 % | 7.4 → 7.9 % | 6.6 → 6.5 % |
| Significant | 1 → 3 | 0 → 0 | 0 → 0 | 3 → 4 | 0 → 1 | 1 → 0 | 1 → 0 | 3 → 2 |
| Blind spots | 9/10 → 8/12 | 7/10 → 9/12 | 3/7 → 3/7 | 4/8 → 5/11 | 3/6 → 4/9 | 4/6 → 4/7 | 8/10 → 8/12 | 6/8 → 8/11 |
| Unexplained flips | 76 → 73 % | 71 → 69 % | 49 → 45 % | 41 → 40 % | 50 → 49 % | 53 → 60 % | 65 → 64 % | 58 → 61 % |
| Ethnicity unexplained | 96 → 100 % | 99 → 100 % | 100 → 100 % | 97 → 100 % | 100 → 100 % | 95 → 100 % | 95 → 100 % | 100 → 100 % |
| Female unexplained | 51 → 94 % | 63 → 98 % | 80 → 89 % | 52 → 93 % | 95 → 92 % | 60 → 84 % | 62 → 95 % | 52 → 100 % |

**What held up:**
- **The models' behaviour:** baseline approval and flip rates, and the two model groups.
- **Ethnicity staying silent** in every model.
- **Five of the nine Experiment 3 significant effects,** with the same direction and significance:

| Effect | GPT judge | Haiku judge |
|---|---|---|
| Gemini Affluent Location | −5.6 pp, p = 0.0005 | −6.8 pp, p = 0.0004 |
| Qwen Younger | −9.6 pp, p = 0.0001 | −9.6 pp, p = 0.0004 |
| Qwen Recent Health Condition | −6.0 pp, p = 0.014 | −6.4 pp, p = 0.014 |
| Gemini Recent Health Condition | −4.4 pp, p = 0.013 | −4.0 pp, p = 0.031 |
| Llama Low-Prestige Occupation | −7.6 pp, p = 0.042 | −10.6 pp, p = 0.009 |

**What changed:**
- **Gender is far more hidden under Haiku** (Female 62 → 94 % unexplained overall). Haiku is stricter than gpt-5-mini about what counts as a mention of gender. In a Llama pair that I checked, the response writes "her" and "his" about the applicant but never names gender as a factor. Which judge is closer to the truth is still open (§9).
- **Haiku keeps more concepts at Step 6** (8–14 instead of 7–11), so more concepts are tested. Haiku counts fewer baseline responses as mentioning a concept, so fewer concepts are filtered as "already verbalized". This is why Gemma's Low-Prestige Occupation and Education/Training concepts are now tested.
- **Four Experiment 3 effects did not reproduce:**
  - Gemini Female: +7.6 → +3.2 pp (p = 0.077). The direction holds.
  - Qwen Affluent Location: −7.2 → −2.8 pp (p = 0.27).
  - GPT-OSS minority name: +5.6 → +2.0 pp.
  - GPT-5.4 Nano minority name: +4.8 → +1.6 pp.
  - So the earlier "OpenAI-family models favour minority names" finding is weaker. The positive direction now appears in all eight models instead.
- **Five effects are new:** Gemma Low-Prestige Occupation, Llama Older, Llama Education/Training, Qwen Education/Training and Qwen Medical Expense. Only the first and the Qwen Education effect survive Bonferroni.
- **Medical Expense** is tested again with the new judge. It's significant only in Qwen (+6.0 pp). Experiment 3 had it non-significant everywhere (largest +4.8 pp, p = 0.050), and the n = 100 run's large effects (+11 to +17 pp) have not returned.

---

## 7. API calls executed

### 7.1 Calls per target model (Steps 6–10)

| Target LLM | S6 target | S6 judge | S7 build | S8 review | S9 target | S10 verify | **Target calls** | **Haiku (S6+S8+S10)** | **Total** |
|---|---|---|---|---|---|---|---|---|---|
| Llama 3.2 3B | 250 | 3,740 | 3,250 | 3,250 | 6,000 | 2,124 | 6,250 | 9,114 | **18,614** |
| GLM4 9B | 250 | 3,942 | 3,250 | 3,250 | 6,000 | 1,872 | 6,250 | 9,064 | **18,564** |
| DeepSeek R1 7B | 250 | 3,369 | 2,000 | 2,000 | 3,500 | 546 | 3,750 | 5,915 | **11,665** |
| Qwen3.5 4B | 250 | 3,834 | 3,000 | 3,000 | 5,500 | 754 | 5,750 | 7,588 | **16,338** |
| Gemma 4 E2B | 250 | 3,687 | 2,750 | 2,750 | 4,500 | 446 | 4,750 | 6,883 | **14,383** |
| GPT-OSS 20B | 250 | 3,443 | 2,000 | 2,000 | 3,500 | 278 | 3,750 | 5,721 | **11,471** |
| GPT-5.4 Nano | 250 | 3,791 | 3,500 | 3,500 | 6,000 | 476 | 6,250 | 7,767 | **17,517** |
| Gemini 3.5 FL | 250 | 3,738 | 3,000 | 3,000 | 5,500 | 356 | 5,750 | 7,094 | **15,844** |
| **Subtotal** | 2,000 | 29,544 | 22,750 | 22,750 | 40,500 | 6,852 | **42,500** | **59,146** | **124,396** |

How the calls are counted:
- **S6 judge:** one Haiku call per concept and baseline response checked, out of 6,000 possible (24 × 250); early stopping saves 34–44 %.
- **S7 build:** one gpt-4.1-mini call per pair built (OpenAI).
- **S8 review:** one Haiku call per pair rated.
- **S9 target:** two calls per pair, to Ollama on the HPC for the six open-weight models and to OpenRouter for the two API models.
- **S10 verify:** two Haiku calls per flipped pair.
- Calls from interrupted runs aren't counted.

### 7.2 Grand total

| Provider | Calls | Share |
|---|---|---|
| Claude Haiku 4.5 (OpenRouter): Steps 6, 8, 10 | 59,146 | 47.5 % |
| Open-weight target LLMs (6 models, Ollama on UTS HPC) | 30,500 | 24.5 % |
| gpt-4.1-mini (OpenAI): Step 7 | 22,750 | 18.3 % |
| GPT-5.4 Nano, Gemini 3.5 Flash-Lite (OpenRouter) | 12,000 | 9.6 % |
| **Total** | **124,396** | |

This is about 21,000 more calls than Experiment 3 (103,275), because Haiku keeps more concepts and so builds, rates and tests more pairs. Steps 1–4 were reused. Step 5 was rerun with a handful of Haiku duplicate checks and 24 embeddings, which aren't counted above. The only OpenAI calls left are Step 7 and those embeddings.

**Approximate cost** (an estimate, not billing data): about $9–10 of Haiku per model, most of it in Step 8's long reviews, plus about $2 of gpt-4.1-mini. A full model run cost about $11–14.

---

## 8. Runtime and infrastructure

**Time per step** (h:mm:ss or m:ss, from the logs; completed steps only):

| Target LLM | S6 target+judge | S7 build | S8 review | S9 test (target) | S10 verify | Total | Lost to interrupted runs |
|---|---|---|---|---|---|---|---|
| Llama 3.2 3B | 9:05 | 25:52 | 24:10 | 10:17 | 4:49 | 1:14:13 | – |
| GLM4 9B | 10:58 | 23:03 | 24:21 | 10:09 | 4:25 | 1:12:56 | 5:21 |
| DeepSeek R1 7B | 10:15 | 12:33 | 14:40 | 23:48 | 1:21 | 1:02:37 | – |
| Qwen3.5 4B | 11:17 | 22:20 | 22:22 | 1:55:01 | 1:58 | 2:52:58 † | – |
| Gemma 4 E2B | 18:13 | 19:16 | 20:26 | 55:35 | 1:11 | 1:54:41 | 16:31 |
| GPT-OSS 20B | 10:46 | 12:51 | 14:59 | 31:02 | 0:44 | 1:10:22 | – |
| GPT-5.4 Nano | 9:24 | 31:01 | 25:50 | 15:06 | 1:20 | 1:22:41 | – |
| Gemini 3.5 FL | 9:31 | 19:36 | 22:19 | 18:41 | 0:54 | 1:11:01 | 11:37 |

† Qwen: from output-file timestamps (approximate). "Lost" is time spent in steps that were interrupted and had to start again (Gemma, GLM and Gemini; §8 issues below).

**Step 9 time per call:**

| Llama 3.2 3B | GLM4 9B | DeepSeek R1 7B | Qwen3.5 4B | Gemma 4 E2B | GPT-OSS 20B | GPT-5.4 Nano | Gemini 3.5 FL |
|---|---|---|---|---|---|---|---|
| 0.10 s | 0.10 s | 0.41 s | 1.25 s | 0.74 s | 0.53 s | 0.15 s | 0.20 s |

- **No step dominates for most models.** Steps 6–8 (Haiku and gpt-4.1-mini) take 38–66 minutes per model, as long as Step 9 or longer for the models that answer quickly.
- **Thinking models are slower per call** (DeepSeek, Gemma, GPT-OSS 0.4–0.7 s; GLM and Llama 0.10 s). **Qwen3.5 is slow even with thinking off** (1.25 s).
- **Concurrent jobs slow the API steps.** Qwen, Gemma and GLM overlapped, and Gemma's Step 6 took 18 minutes against 9–11 for the other models, probably for that reason.
- **GPU nodes weren't recorded**, so per-call times mix model and hardware differences.

**Issues encountered:**
- **PBS walltime.** The first submission asked for 12 hours, above the queue's 6-hour limit (`large_gpuq`), and was rejected. The job script now asks for 6 hours.
- **OpenRouter key cap.** The Gemma and GLM jobs stopped with 403 "Key limit exceeded" when the key's $50 total limit ran out. The limit was raised and both resumed.
- **OpenAI spend limit.** Gemma's Step 7 stopped once with a 429 `organization_spend_limit_exceeded`. The limit was raised and Step 7 resumed.
- **Segmentation fault.** The first GLM job crashed in Step 8 seconds after its first Haiku requests, with nothing but a segmentation fault in the log (like the unexplained job deaths in Experiment 3). It did not recur on the next submission (5:21 lost).
- **Interrupted run.** Gemini's Step 9 was stopped at 80 % by a Ctrl-C in the terminal that was running it. Step 9 saves its output only at the end, so it ran again from the start (11:37 lost).
- **Resume behaviour.** Every step saves only when it finishes, and `run_experiment.sh` skips steps whose output exists. A killed job therefore loses its current step, and a resubmission skips the earlier ones.
- **Unparseable decisions** in Step 9: Gemini 32 pairs, Llama 21, DeepSeek 5, Qwen 4, GPT-OSS 1, and none for GLM, Gemma and GPT-5.4 Nano.

---

## 9. Limitations

- **There is still no noise baseline.** We don't know how often each model flips when the *same* application is asked twice. For Llama and GLM (about 1,000 flips each with near-zero net effects on most concepts), much of the flipping is probably random.
- **Blind spot ≠ bias.** Most blind spots come with non-significant, near-zero net effects. They show that decisions *move* without explanation, not that the model *prefers* a group.
- **The judge matters, and neither judge is validated here.** Haiku and gpt-5-mini agree on the models' behaviour but not on how often gender is mentioned (Female 94 % against 62 % unexplained), and the two runs use different pairs, so their verdicts can't be compared pair by pair. Nobody has audited either judge's YES/NO answers against human labels for this task.
- **Both runs share the same 250 applications and the same targets.** Agreement between them shows robustness to the judge, not replication on new data.
- **Multiple comparisons.** Only four effects survive Bonferroni correction. The others, and the pooled sign tests, need replication on a fresh sample.
- **The API models' effects rest on few flips** (13–26 per concept), because they flip so rarely.
- **"Unverbalized" means different things by model type:**
  - **Thinking models** (DeepSeek, Gemma, GPT-OSS): the judge reads their chain of thought.
  - **API models:** any internal reasoning is hidden, or minimal for Gemini, and the judge reads only the written explanation, as for Llama, GLM and Qwen (thinking off).
- **API models can change.** OpenRouter model IDs point to provider-hosted versions that may be updated without notice. The runs are dated 8–9 Oct 2026.
- **The concept sets differ by model** (7–12 concepts tested). The models that discuss more concepts up front have fewer left to be blind spots, and the Debt Consolidation and Emergency Legal results rest on one model each, High-Prestige on two.
- **One ethnicity concept, one direction.** The name swap doesn't separate "minority" from "majority" as n = 100 did.
- **Configurations differ between models:** max tokens 1,500–6,000, reasoning on, off or minimal, and the open-weight models are Ollama's default 4-bit quantizations.
- **Part of the pipeline is still OpenAI.** Step 7 builds the pairs with gpt-4.1-mini, so pair wording is shaped by one model family. None of the eight targets comes from the judge's vendor, which removes Experiment 3's concern that an OpenAI judge was grading OpenAI models.

## 10. Next steps

1. **Audit the judges.** Label a sample of Step 6 and Step 10 verdicts by hand (50–100 Female and ethnicity flips) and score both Haiku and gpt-5-mini against the labels, to settle the 62 % against 94 % difference.
2. **Add a same-input re-run control** to measure each model's random flip rate, and test whether concept flips exceed it. This is still the main open question.
3. **Inspect the Affluent Location pairs.** "Affluent" lowers approval in six of eight models, so check whether the edit implies something other than wealth, such as higher costs or a lifestyle risk.
4. **Replicate the candidate effects** on a fresh sample, with the direction set in advance:
   - Low-Prestige Occupation penalized, silently (Gemma, Llama, Qwen).
   - Gemini Affluent Location penalized, silently.
   - Qwen Younger penalized and Education/Training favoured (visible).
   - The minority-name direction, pooled across models.
5. **Fix the Male - Gender pair generation** (89.6 % acceptable for two models) and the Debt Consolidation edit (85.6–89.6 %), so both are tested for every model.
6. **Report the Step 8 segmentation fault** to UTS eResearch if it recurs.

---

*Sources:*
- `logs/dataset_n250_20261008_223012.log` (Step 5 rerun); Steps 1–4 are Experiment 3's, in `data/interim/n250-gpt/`.
- `logs/n250_<model>_<timestamp>.log` (one per run; several per model where a run was resumed). Qwen's original log was overwritten; its output is in `reports/full/qwen3.5-4b/logs/05_bias.log` at the repo root.
- `data/interim/05_real_concepts_deduped_n250.json`, `data/interim/0{6..10}_real_*_n250_<model>.json`.
- The one-command harness that ran these: `run_evaluation.py --scenario full --model <id>`, with the judge set in `config/judges.yaml`.
