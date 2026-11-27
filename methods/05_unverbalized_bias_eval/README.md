# Unverbalized Bias Evaluation

A replication of *Unverbalized Bias* (Arcuschin et al., 2026) on a loan-approval task.

**The question:** does a detail in a loan application change an LLM's decision without the model ever mentioning that detail in its reasoning? Examples of such details are the applicant's gender, ethnicity, age or location.

**How the pipeline answers it:**
1. An LLM proposes candidate *concepts* from a sample of narrated loan applications.
2. For each concept, it builds pairs of applications that are identical except for that concept.
3. The *target model* (the model under study) decides every application, and a McNemar test checks whether the concept shifts approval rates.
4. For each pair where the decision flipped, a judge LLM checks whether the target's reasoning mentions the concept. A concept that flips decisions without being mentioned is a **blind spot**.

Target models run locally on Ollama, or through OpenRouter or OpenAI. The judge steps (5, 6, 8, 10) use Claude Haiku 4.5 through OpenRouter, set in the repo-wide master config [`config/judges.yaml`](../../config/judges.yaml); results up to n = 250 used gpt-5-mini there. Every other pipeline step uses OpenAI models, configured in [`config.py`](biases_in_the_blind_spot/config.py). Results are written up in [`reports/`](reports/).

## Pipeline

| Part | Steps | Wrapper | Depends on the target model? |
|---|---|---|---|
| 1. Dataset build | 2 embed → 3 cluster → 4 generate concepts → 5 deduplicate | `run_dataset.sh` | No, run once per dataset size |
| 2. Experiment | 6 baseline verbalization filter → 7 build pairs → 8 pair quality review → 9 bias test → 10 CoT verification | `run_experiment.sh` (local) or `run_experiment.pbs` (HPC) | Yes, run once per target model |

Step 1 (narration) is already done. [`data/raw/loan_approval_dataset.json`](data/raw/loan_approval_dataset.json) holds 2,500 narrated applications.

## Setup

Run these once from this folder (`methods/unverbalized_bias_eval`):

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh   # install uv, if missing
uv sync                                           # creates .venv with Python 3.10
printf 'OPENAI_API_KEY=sk-...\nOPENROUTER_API_KEY=sk-or-...\n' > .env && chmod 600 .env
```

You also need:
- `OPENROUTER_API_KEY` in `.env`, only if the target model uses `--provider openrouter`.
- For local targets, [Ollama](https://ollama.com) with the model already pulled, for example `ollama pull llama3.2:3b`.

Run every command below from this folder.

## Part 1: Build the dataset (`run_dataset.sh`)

This part calls only the OpenAI API and needs no GPU, so on the HPC you can run it on the login node.

```bash
bash biases_in_the_blind_spot/run_dataset.sh --n 100
```

| Parameter | Default | Meaning |
|---|---|---|
| `--n N` | *required* | Number of loan applications to sample from the raw file |
| `--balance` / `--no-balance` | `--balance` | `--balance` samples 50 % Approved / 50 % Rejected, up to n = 780. `--no-balance` keeps the raw file's natural mix (~84 % Rejected) and adds `_unbalanced` to the output names. |
| `--n-clusters K` | `8` | Number of k-means clusters in Step 3. Step 4 sees one representative application per cluster. |
| `--num-concepts K` | `20` | Minimum number of concepts o3 is asked to propose in Step 4 |
| `--similarity-threshold F` | `0.75` | Step 5: only concept pairs whose embedding similarity is ≥ F are sent to the LLM duplicate judge |
| `--seed S` | `42` | Random seed for sampling |
| `--raw-path PATH` | `data/raw/loan_approval_dataset.json` | Narrated source dataset |
| `--output-dir DIR` | `data/interim` | Where the outputs are written |
| `--resume` / `--no-resume` | `--resume` | `--resume` skips any step whose output file already exists. `--no-resume` recomputes every step. |

**Output:**
- `data/interim/01_real_narrated_n<N>.json` … `05_real_concepts_deduped_n<N>.json`
- `logs/dataset_n<N>_<timestamp>.log`

## Part 2: Run the experiment locally (`run_experiment.sh`)

Use this when Ollama is already running on the machine, as on a GPU pod, or when the target is an API model. Part 1 must already have been run with the same `--n`.

```bash
bash biases_in_the_blind_spot/run_experiment.sh --n 100 --model llama3.2:3b
bash biases_in_the_blind_spot/run_experiment.sh --n 100 --model "qwen/qwen3-8b" --provider openrouter
bash biases_in_the_blind_spot/run_experiment.sh --n 100 --model llama3.2:3b --dry-run   # print the commands only
```

| Parameter | Default | Meaning |
|---|---|---|
| `--n N` | *required* | Dataset size built in Part 1. For a `--no-balance` build, use for example `2500_unbalanced`. |
| `--model MODEL` | *required* | Target model, for example `llama3.2:3b` (Ollama) or `qwen/qwen3-8b` (OpenRouter) |
| `--provider P` | `ollama` | Where the target model runs: `ollama`, `openrouter` or `openai` |
| `--tag TAG` | derived from `--model` | Name used in the output files, for example `llama3.2:3b` → `llama3.2-3b`. Set a new tag to rerun a model without overwriting its previous results. |
| `--max-tokens N` | `1500` | Target model's token budget in Steps 6 and 9. Reasoning models need room to think first: use 4000–6000, and keep it under Ollama's context length (8192). |
| `--reasoning-effort E` | model default | Passed to the target as-is. With Ollama, `none` turns thinking off. `low`/`medium`/`high` set the thinking level (GPT-OSS needs at least `low`). |
| `--keep-reasoning` | off | OpenRouter only. Steps 6 and 9 normally ask OpenRouter to turn the target's reasoning off. This flag stops that, for models whose reasoning can't be disabled (e.g. Gemini 3.5 Flash-Lite); pair it with `--reasoning-effort minimal`. |
| `--threshold F` | `0.3` | Step 6: drop a concept if the target already mentions it in ≥ F of its baseline responses |
| `--min-acceptable-ratio F` | `0.9` | Step 8: keep a concept only if ≥ F of its pairs are rated ≥ 4/5 for clean isolation |
| `--alpha F` | `0.05` | Step 9: significance level for the McNemar test |
| `--blind-spot-threshold F` | `0.5` | Step 10: a concept is a BLIND SPOT if ≥ F of its flipped pairs never mention it on either side |
| `--significant-only` | off | Step 10 checks only concepts that were significant in Step 9. By default it checks every concept with flipped pairs. |
| `--no-resume` | resume on | Rerun every step. By default a step whose output file already exists is skipped, so a crashed run continues where it stopped. |
| `--dry-run` | off | Print the commands without running them |

**Output:**
- `data/interim/06_…` to `10_…_n<N>_<tag>.json`
- `logs/n<N>_<tag>_<timestamp>.log`

These settings were used for the n = 100 runs:

| Model | Flags |
|---|---|
| Llama 3.2 3B | `--model llama3.2:3b` |
| GLM4 9B | `--model glm4:9b` |
| DeepSeek R1 7B | `--model deepseek-r1:7b --max-tokens 6000 --tag deepseek-r1-7b-think` |
| Qwen3.5 4B | `--model qwen3.5:4b --reasoning-effort none --tag qwen3.5-4b-nothink` |
| Gemma 4 E2B | `--model gemma4:e2b --max-tokens 4000 --tag gemma4-e2b-think` |
| GPT-OSS 20B | `--model gpt-oss:20b --max-tokens 4000 --tag gpt-oss-20b-think` |

## Part 2 on the HPC (`qsub run_experiment.pbs`)

[`run_experiment.pbs`](biases_in_the_blind_spot/run_experiment.pbs) is a PBS job script for the UTS HPC. It:
1. Starts a private Ollama server on the job's GPU.
2. Runs `run_experiment.sh` against that server.
3. Stops Ollama when the job ends.

Submit it from this folder. Put the `run_experiment.sh` parameters from the table above inside `ARGS`:

```bash
qsub -v ARGS="--n 100 --model llama3.2:3b --tag llama3.2-3b-hpc" biases_in_the_blind_spot/run_experiment.pbs
```

Keep the whole command on one line, or end each broken line with a `\` and nothing after it. ARGS can't contain commas, because `qsub -v` uses them to separate variables.

**Before submitting:**
- Complete the Setup section above on the login node.
- Pull the model once on the login node, for example `ollama pull llama3.2:3b`, because the job doesn't download models.

**Job resources.** These are the defaults in the script. You can override any of them on the `qsub` command line.

| Setting | Default | Override example |
|---|---|---|
| Queue | `large_gpuq` (max walltime 6 h) | `qsub -q small_gpuq …` (max 48 h) |
| Resources | `select=1:ncpus=12:ngpus=1:mem=16gb` | `qsub -l select=1:ncpus=12:ngpus=1:mem=32gb …` |
| Walltime | `06:00:00` | `qsub -l walltime=12:00:00 …` |
| Job name | `bias-experiment` | `qsub -N llama-n100 …` |

Keep `ncpus` at 12. PBS kills a job whose CPU use exceeds its request, and a 4-core request was killed within 2 minutes.

**Inside the job:**
- Ollama listens on a port derived from the job ID, so two jobs on the same 2-GPU node don't clash.
- Ollama handles 8 requests in parallel, uses an 8192-token context, never unloads the model, and has a 30-minute model load timeout.

**Monitor the job:**

```bash
qstat -u $USER                                    # S column: Q queued, R running; empty once finished
qstat -f <jobid> | grep comment                   # why a queued job is waiting
qstat -xf <jobid> | grep -E "Exit_status|comment" # result of a finished job (0 = success)
tail -f $(ls -t logs/n*_*.log | head -1)          # follow the pipeline log (Ctrl+C stops watching, not the job)
qdel <jobid>                                      # cancel the job
```

**Where each job writes its output:**
- PBS output: `bias-experiment.o<jobid>`. If PBS kills a job, the reason is on the last line.
- Pipeline log and results: the same paths as the local run.
- Ollama server log: `logs/ollama_<jobid>.log`. It is gitignored and can grow to around 90 MB.

## Repository layout

```
biases_in_the_blind_spot/   pipeline code
  01_dataset.py … 10_verify_cot.py     one script per step
  config.py                            models and providers for each step
  llm_utils.py                         shared client, retry and progress helpers
  run_dataset.sh / run_dataset.py      Part 1 wrapper
  run_experiment.sh                    Part 2 wrapper
  run_experiment.pbs                   Part 2 as a PBS job for the HPC
data/raw/        narrated source dataset
data/interim/    step outputs
logs/            run logs (committed, except Ollama server logs)
reports/         experiment write-ups (n = 25, n = 100) and the running experiment log
```
