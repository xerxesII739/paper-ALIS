"""
Self-verification recheck analysis on MATH500, one model (run key) per call.

Pipeline per problem:  solve -> extract answer -> detect rechecks (regex)
-> judge each recheck with the external judge -> append one CSV row.

Adapted from Long et al. (2026), "Self-Verification Dilemma: Experience-Driven
Suppression of Overused Checking in LLM Reasoning" (arXiv:2602.03485).
See README.md for what is and is not taken from the paper.

Usage:
    python run_experiment.py --model qwen                    # main roster key
    python run_experiment.py --model gpt5nano_effort-high    # ablation key
    python run_experiment.py --model gpt5nano --limit 5      # smoke test -> results/smoke/

Output goes straight to results/ (main roster) or
results/ablation_reasoning_effort/ (ablation keys); nothing needs to be moved
by hand. Re-running the same key RESUMES: problems already in the CSV (by
unique_id) are skipped, so a crashed or interrupted run is continued by simply
running the same command again.
"""
import argparse
import json
import os
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C  # noqa: E402
from answer_check import answers_match  # noqa: E402

# ---------------------------------------------------------------------------
# Run settings. Set by configure(); module-level so helper scripts
# (tools/rejudge.py) can reuse the same functions after calling configure().
# ---------------------------------------------------------------------------
RUN = None


def configure(run_key, limit=None):
    """Select the run (main key or ablation key) that the functions below use."""
    global RUN
    spec = C.resolve_run(run_key)
    if limit:
        spec["output_dir"] = C.SMOKE_DIR
        base, ext = os.path.splitext(spec["output_csv"])
        spec["output_csv"] = f"{base}_limit{limit}{ext}"
        spec["output_path"] = os.path.join(C.SMOKE_DIR, spec["output_csv"])
    spec["limit"] = limit
    RUN = spec
    return spec


# ---------------------------------------------------------------------------
# Recheck detection
# ---------------------------------------------------------------------------
RECHECK_PATTERNS = [
    r"\bcheck(?:s|ed|ing)?\b",
    r"\bverify\b", r"\bverif(?:ies|ied|ying)\b",
    r"\bdouble[- ]?check\b",
    r"\bre-?check(?:s|ed|ing)?\b",
    r"\bconfirm(?:s|ed|ing)?\b",
    r"\bre-?calculat(?:e|es|ed|ing)\b",
    r"\brecomput(?:e|es|ed|ing)\b",
    r"\bplug (?:it |this )?(?:back )?in\b",
    r"\btest (?:whether|if)\b",
    r"\bsee if (?:this|it) (?:holds|works)\b",
    r"\bcounterexample\b",
]
RECHECK_REGEX = re.compile("|".join(RECHECK_PATTERNS), re.IGNORECASE)

EXCLUDE_PATTERNS = [
    r"\b(?:maybe|consider|alternatively|another approach|instead)\b(?!.*\b(?:check|verify|confirm|recompute|plug in)\b)",
    r"^(?:Therefore|Thus|So,|Hence)\b",
    r"\blet me think again\b",
]
EXCLUDE_REGEX = re.compile("|".join(EXCLUDE_PATTERNS), re.IGNORECASE)


# ---------------------------------------------------------------------------
# Model backends. Every call_* returns (text, done_reason).
# ---------------------------------------------------------------------------
def _retry_wait(name, attempt, err):
    wait = C.RETRY_BACKOFF_SEC * (2 ** (attempt - 1))
    cause = getattr(err, "__cause__", None)  # e.g. the real reason behind "Connection error."
    if cause is not None:
        err = f"{err} (cause: {type(cause).__name__}: {cause})"
    if attempt >= C.MAX_RETRIES:  # last attempt: report, do not wait before giving up
        print(f"    [warn] {name} call failed (attempt {attempt}/{C.MAX_RETRIES}): {err}.")
        return
    print(f"    [warn] {name} call failed (attempt {attempt}/{C.MAX_RETRIES}): {err}. "
          f"Retrying in {wait}s...")
    time.sleep(wait)


def call_ollama(prompt, model=None, temperature=0.0, think=True, num_predict=None, extra_options=None):
    model = model or RUN["model_name"]
    num_predict = num_predict or C.NUM_PREDICT
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "think": think,
        "options": {"temperature": temperature, "num_predict": num_predict,
                    "num_ctx": C.NUM_CTX, **(extra_options or {})},
    }
    last_err = None
    for attempt in range(1, C.MAX_RETRIES + 1):
        try:
            resp = requests.post(C.OLLAMA_URL, json=payload, timeout=900)
            if resp.status_code == 500 and "repeat limit" in resp.text:
                # The model fell into a degenerate repetition loop and Ollama aborted
                # the generation. Deterministic at temperature 0, so retrying is
                # pointless. Treat it like a truncated response: keep the partial
                # text (streamed), let the caller force a wrap-up answer.
                print("    [warn] Ollama aborted: token repeat limit reached - "
                      "keeping partial output, treated as truncated.")
                return _ollama_stream_partial(payload), "repeat_limit"
            resp.raise_for_status()
            data = resp.json()
            thinking = (data.get("thinking") or "").strip()
            response_text = (data.get("response") or "").strip()
            text = thinking + "\n\n" + response_text if thinking else response_text
            return text, data.get("done_reason", "unknown")
        except (requests.exceptions.RequestException, ValueError) as e:
            last_err = e
            _retry_wait("Ollama", attempt, e)
    raise RuntimeError(f"Ollama call failed after {C.MAX_RETRIES} attempts: {last_err}")


def _ollama_stream_partial(payload):
    """Re-run a request with streaming and return whatever text was produced
    before Ollama aborted it (thinking + response, same format as call_ollama)."""
    thinking, answer = [], []
    with requests.post(C.OLLAMA_URL, json={**payload, "stream": True},
                       stream=True, timeout=900) as r:
        for line in r.iter_lines():
            if not line:
                continue
            chunk = json.loads(line)
            if "error" in chunk:
                break
            thinking.append(chunk.get("thinking") or "")
            answer.append(chunk.get("response") or "")
    t, a = "".join(thinking).strip(), "".join(answer).strip()
    return t + "\n\n" + a if t else a


def call_openai(prompt, num_predict):
    """GPT-5 family via the Responses API. Needs OPENAI_API_KEY."""
    from openai import OpenAI
    client = OpenAI(timeout=C.API_TIMEOUT_SEC)
    last_err = None
    for attempt in range(1, C.MAX_RETRIES + 1):
        try:
            response = client.responses.create(
                model=RUN["model_name"],
                input=prompt,
                max_output_tokens=num_predict,
                text={"verbosity": RUN["verbosity"]},
                reasoning={"effort": RUN["reasoning_effort"]},
            )
            text_out = getattr(response, "output_text", None)
            if not text_out:
                parts = []
                for item in getattr(response, "output", []) or []:
                    for block in getattr(item, "content", []) or []:
                        if getattr(block, "text", None):
                            parts.append(block.text)
                text_out = "".join(parts)
            return (text_out or "").strip(), str(getattr(response, "status", None) or "unknown")
        except Exception as e:  # noqa: BLE001 - any API/network error is retried
            last_err = e
            _retry_wait("OpenAI", attempt, e)
    raise RuntimeError(f"OpenAI call failed after {C.MAX_RETRIES} attempts: {last_err}")


def call_gemini(prompt, num_predict):
    """Gemini 3 family via google-genai. Needs GEMINI_API_KEY (or GOOGLE_API_KEY)."""
    from google import genai
    from google.genai import types
    client = genai.Client(http_options=types.HttpOptions(timeout=C.API_TIMEOUT_SEC * 1000))
    last_err = None
    for attempt in range(1, C.MAX_RETRIES + 1):
        try:
            response = client.models.generate_content(
                model=RUN["model_name"],
                contents=prompt,
                config=types.GenerateContentConfig(
                    thinking_config=types.ThinkingConfig(thinking_level=RUN["thinking_level"]),
                    max_output_tokens=num_predict,
                ),
            )
            text_out = (response.text or "").strip()
            done_reason = "unknown"
            try:
                done_reason = str(response.candidates[0].finish_reason)
            except Exception:  # noqa: BLE001
                pass
            return text_out, done_reason
        except Exception as e:  # noqa: BLE001
            last_err = e
            _retry_wait("Gemini", attempt, e)
    raise RuntimeError(f"Gemini call failed after {C.MAX_RETRIES} attempts: {last_err}")


def call_model(prompt, wrapup=False):
    backend = RUN["backend"]
    if backend == "ollama":
        if wrapup:
            return call_ollama(prompt, think=False, num_predict=C.NUM_PREDICT_WRAPUP,
                               extra_options=RUN.get("ollama_options"))
        return call_ollama(prompt, think=RUN["supports_thinking"], extra_options=RUN.get("ollama_options"))
    budget = C.CLOSED_MODEL_WRAPUP_MAX_OUTPUT_TOKENS if wrapup else C.CLOSED_MODEL_MAX_OUTPUT_TOKENS
    if backend == "openai":
        return call_openai(prompt, budget)
    if backend == "google":
        return call_gemini(prompt, budget)
    raise ValueError(f"Unknown backend '{backend}'")


# ---------------------------------------------------------------------------
# Solve + answer extraction
# ---------------------------------------------------------------------------
def solve_problem(problem_text):
    # Identical prompt for every model, open or closed.
    prompt = (
        "Solve the following math problem step by step, showing your full "
        "reasoning. At the end, give your final answer on its own line, "
        "wrapped in \\boxed{...} - e.g. 'FINAL ANSWER: \\boxed{42}'. Always "
        "use \\boxed{...} for the final answer itself, even if you also "
        "describe it in words on the same line.\n\n"
        f"Problem: {problem_text}"
    )
    return call_model(prompt)


def force_wrapup_answer(problem_text, reasoning_so_far):
    """One follow-up call when the solve never reached a final answer."""
    wrapup_prompt = (
        f"Problem: {problem_text}\n\n"
        "--- Your reasoning so far (you ran out of time before finishing) ---\n"
        f"{reasoning_so_far}\n"
        "--- End of reasoning so far ---\n\n"
        "Stop checking or re-deriving anything further. Based only on the "
        "work above, commit to your single best final answer right now, "
        "on its own line, wrapped in \\boxed{...} - e.g. "
        "'FINAL ANSWER: \\boxed{42}'."
    )
    return call_model(wrapup_prompt, wrapup=True)


def find_boxed_contents(text):
    """Contents of every \\boxed{...}, counting brace depth (handles nested braces)."""
    results = []
    marker = "\\boxed{"
    i = 0
    while True:
        start = text.find(marker, i)
        if start == -1:
            break
        content_start = start + len(marker)
        depth = 1
        j = content_start
        while j < len(text) and depth > 0:
            if text[j] == "{":
                depth += 1
            elif text[j] == "}":
                depth -= 1
            j += 1
        if depth != 0:
            break  # unterminated \boxed{ (truncated response)
        results.append(text[content_start:j - 1])
        i = j
    return results


def extract_final_answer(response_text):
    """Last non-placeholder \\boxed{} answer, else last FINAL ANSWER: line, else None."""
    for content_ in reversed(find_boxed_contents(response_text)):
        if content_.strip() and not re.fullmatch(r"[.\s]*", content_.strip()):
            return f"\\boxed{{{content_}}}"
    matches = list(re.finditer(r"FINAL ANSWER:\s*(.+?)(?:\n\s*\n|\Z)", response_text,
                               re.IGNORECASE | re.DOTALL))
    for m in reversed(matches):
        candidate = m.group(1).strip().strip("*").strip().strip("'\"").strip()
        if candidate and not re.fullmatch(r"[.\s]*", candidate):
            return candidate
    return None


def find_rechecks(reasoning_text):
    sentences = re.split(r"(?<=[.!?])\s+", reasoning_text)
    idx = [i for i, s in enumerate(sentences)
           if RECHECK_REGEX.search(s) and not EXCLUDE_REGEX.search(s)]
    rechecks = []
    for pos, i in enumerate(idx):
        prev_recheck = idx[pos - 1] if pos > 0 else -1
        next_recheck = idx[pos + 1] if pos + 1 < len(idx) else len(sentences)
        before_start = max(0, i - 3, prev_recheck + 1)
        after_end = min(len(sentences), i + 4, next_recheck)
        rechecks.append({
            "sentence": sentences[i].strip(),
            "context_before": " ".join(sentences[before_start:i]).strip(),
            "context_after": " ".join(sentences[i + 1:after_end]).strip(),
        })
    return rechecks


# ---------------------------------------------------------------------------
# Judging
# ---------------------------------------------------------------------------
SUCCESSFUL_CORRECTION = "successful_correction"
HARMFUL_CHANGE = "harmful_change"
FAILED_CORRECTION = "failed_correction"
CONFIRMED_CORRECT = "confirmed_correct"
INCONCLUSIVE = "inconclusive"
NOT_CLASSIFIED = "not_classified"   # never sent to the judge (MAX_RECHECKS_PER_PROBLEM cap)

_recheck_sampler = random.Random(C.RANDOM_SEED)


class JudgeFatalError(RuntimeError):
    """A judge error that retrying cannot fix (bad key, no access, bad request): stops the run."""


def call_judge(prompt):
    """External judge (Claude Haiku). Needs ANTHROPIC_API_KEY. Retries like every other call."""
    if not C.USE_EXTERNAL_JUDGE:
        return call_ollama(prompt, temperature=0.0, num_predict=C.NUM_PREDICT_CLASSIFY)
    import anthropic
    # strip(): a key pasted with a leading/trailing space or newline makes every
    # request fail with a misleading "Connection error".
    api_key = os.environ.get("ANTHROPIC_API_KEY", "").strip() or None
    # gzip only: on some installs (e.g. Anaconda with an older Brotli) httpx fails to
    # decode brotli/zstd responses ("Decompressor.decompress() got an unexpected
    # keyword argument 'output_buffer_limit'"), which surfaces as "Connection error".
    client = anthropic.Anthropic(api_key=api_key, timeout=C.API_TIMEOUT_SEC, max_retries=0,
                                 default_headers={"Accept-Encoding": "gzip, deflate"})
    # Errors that a retry cannot fix (bad request, bad key, no access, unknown model).
    fatal = tuple(getattr(anthropic, n) for n in ("BadRequestError", "AuthenticationError",
                                                  "PermissionDeniedError", "NotFoundError")
                  if hasattr(anthropic, n))
    last_err = None
    for attempt in range(1, C.MAX_RETRIES + 1):
        try:
            # anthropic 1.9 has no temperature argument, so config.JUDGE_TEMPERATURE
            # goes in the request body (the API accepts it for Claude Haiku 4.5).
            # tools/rejudge.py judges each distinct input once, so repeated checks
            # always share one label.
            extra = (None if C.JUDGE_TEMPERATURE is None
                     else {"temperature": C.JUDGE_TEMPERATURE})
            response = client.messages.create(
                model=C.JUDGE_MODEL,
                max_tokens=C.NUM_PREDICT_CLASSIFY,
                messages=[{"role": "user", "content": prompt}],
                extra_body=extra,
            )
            text = "".join(b.text for b in response.content if b.type == "text")
            return text, response.stop_reason
        except (TypeError,) + fatal as e:
            raise JudgeFatalError(f"judge error that a retry cannot fix: {e!r}") from e
        except Exception as e:  # noqa: BLE001
            last_err = e
            _retry_wait("Judge", attempt, e)
    raise RuntimeError(f"Judge call failed after {C.MAX_RETRIES} attempts: {last_err}")


VERDICTS = ("CORRECT", "INCORRECT", "UNCLEAR")


def verdicts_to_label(before, after):
    """Map the BEFORE/AFTER verdicts to one of the five labels (None = missing -> inconclusive)."""
    for v in (before, after):
        if v is not None and v not in VERDICTS:
            raise ValueError(f"invalid verdict {v!r}; expected one of {VERDICTS}")
    if before is None or after is None or "UNCLEAR" in (before, after):
        return INCONCLUSIVE
    if before == "INCORRECT" and after == "CORRECT":
        return SUCCESSFUL_CORRECTION
    if before == "CORRECT" and after == "INCORRECT":
        return HARMFUL_CHANGE
    if before == "INCORRECT" and after == "INCORRECT":
        return FAILED_CORRECTION
    return CONFIRMED_CORRECT


def build_judge_prompt(problem_text, ground_truth_answer, recheck):
    return (
        "You are grading one self-check moment inside a model's reasoning while it "
        "solves a math problem. You are told the correct final answer; the model did "
        "NOT see it.\n\n"
        f"Problem: {problem_text}\n"
        f"Correct final answer: {ground_truth_answer}\n\n"
        "BEFORE (text just before the check):\n<<<\n"
        f"{recheck['context_before']}\n>>>\n\n"
        "CHECK (the self-check itself; context only, do NOT grade it):\n<<<\n"
        f"{recheck['sentence']}\n>>>\n\n"
        "AFTER (text just after the check):\n<<<\n"
        f"{recheck['context_after']}\n>>>\n\n"
        "Grade BEFORE and AFTER separately. For each side:\n"
        "1. Find the LAST concrete mathematical claim in that side: a value, "
        "expression, equation, set, or a statement that something is true or false. "
        "Quote it exactly (at most 25 words). Use only that side's text; ignore "
        "anything that appears only in CHECK.\n"
        "2. If that side has no concrete claim (only a plan, a question, or a doubt "
        "such as 'let me check' or 'that is a problem' without a value), write NONE "
        "as the quote and grade the side UNCLEAR.\n"
        "3. Otherwise grade the quoted claim:\n"
        "   CORRECT: it agrees with the correct final answer, OR it is a "
        "mathematically valid intermediate result, sub-case or branch (it does not "
        "have to equal the final answer).\n"
        "   INCORRECT: it contradicts the correct final answer, or it is "
        "mathematically wrong (arithmetic, algebra or logic).\n"
        "   UNCLEAR: you cannot tell from the text shown whether it is right.\n"
        "Rules:\n"
        "- Grade the mathematics, not the model's confidence. A model doubting a "
        "correct value without stating a different value does not make the value "
        "incorrect.\n"
        "- If BEFORE and AFTER state the same value, give both sides the same grade.\n"
        "- Do not re-solve the whole problem; check only what you quoted.\n\n"
        "Keep your reasoning to at most two short sentences per side. End with "
        "exactly these four lines and nothing after them:\n"
        'BEFORE_CLAIM: "<quote>" or NONE\n'
        'AFTER_CLAIM: "<quote>" or NONE\n'
        "BEFORE: <CORRECT|INCORRECT|UNCLEAR>\n"
        "AFTER: <CORRECT|INCORRECT|UNCLEAR>"
    )


def parse_judge_reply(text):
    """
    Return (before, after, before_claim, after_claim) from a judge reply. Uses the
    lines of the final block the prompt asks for (last occurrence of each key);
    markdown emphasis, headings, list markers and angle brackets around the values are
    ignored. A missing verdict is returned as None (the caller records it as unparsed).
    """
    prefix = r"^\s*(?:[-•]|#+|\d+[.)])?\s*[*`]*"

    def last(key, pattern, src):
        m = re.findall(rf"{prefix}{key}[*`]*\s*:[\s*`<]*{pattern}", src,
                       re.IGNORECASE | re.MULTILINE)
        return m[-1].strip() if m else None
    before = last("BEFORE", r"(CORRECT|INCORRECT|UNCLEAR)\b", text)
    after = last("AFTER", r"(CORRECT|INCORRECT|UNCLEAR)\b", text)
    if after is None:  # "BEFORE: X, AFTER: Y" written on one line
        m = re.findall(r"^\s*[*`]*BEFORE[*`]*\s*:[\s*`<]*(?:CORRECT|INCORRECT|UNCLEAR)[>*`]*\s*[,;]"
                       r"\s*[*`]*AFTER[*`]*\s*:[\s*`<]*(CORRECT|INCORRECT|UNCLEAR)[>*`.\s]*$",
                       text, re.I | re.M)
        after = m[-1] if m else None
    before = before.upper() if before else None
    after = after.upper() if after else None
    before_claim = last("BEFORE_CLAIM", r"(.+)", text)
    after_claim = last("AFTER_CLAIM", r"(.+)", text)

    def is_none(claim):  # exactly NONE (optionally quoted, a period, a note in brackets)
        return claim is not None and re.fullmatch(
            r"[*`\"'\u201c]*NONE[*`\"'\u201d]*\.?\s*(\(.*\))?", claim.strip(), re.I) is not None
    # A side the judge could not quote from is UNCLEAR, whatever grade it wrote.
    if is_none(before_claim):
        before = "UNCLEAR"
    if is_none(after_claim):
        after = "UNCLEAR"
    return before, after, before_claim, after_claim


def judge_recheck(problem_text, ground_truth_answer, recheck):
    """
    Judge one recheck. Returns a dict: label, before, after, before_claim,
    after_claim, called (False when no judge call was needed), note.

    Prompt revised on 30 Sep 2026 after a human validation of 60 rechecks
    (docs/judge_validation_sample_labelled.xlsx; see README "Known limitations"):
    a check with an empty BEFORE or AFTER context is inconclusive without a call,
    the judge must quote the claim it grades on each side, and a doubt without a
    new value is not a change.
    """
    if not recheck["context_before"].strip() or not recheck["context_after"].strip():
        return {"label": INCONCLUSIVE, "before": None, "after": None,
                "before_claim": None, "after_claim": None, "called": False,
                "note": "empty_context", "raw_reply": None, "stop_reason": None}
    prompt = build_judge_prompt(problem_text, ground_truth_answer, recheck)
    text, stop_reason = call_judge(prompt)
    before, after, bc, ac = parse_judge_reply(text)
    note = "" if (before and after) else ("unparsed_max_tokens" if stop_reason == "max_tokens"
                                          else "unparsed")
    # raw_reply is kept so every label can be audited (tools/rejudge.py caches it).
    return {"label": verdicts_to_label(before, after), "before": before, "after": after,
            "before_claim": bc, "after_claim": ac, "called": True, "note": note,
            "raw_reply": text, "stop_reason": stop_reason}


def classify_recheck(problem_text, ground_truth_answer, recheck):
    """The label only (used by process_problem)."""
    return judge_recheck(problem_text, ground_truth_answer, recheck)["label"]


# ---------------------------------------------------------------------------
# Sampling, CSV I/O, run lock
# ---------------------------------------------------------------------------
def stratified_sample(dataset, sample_size, seed):
    """Whole dataset (shuffled) when sample_size >= len(dataset), else level-stratified."""
    rng = random.Random(seed)
    if sample_size >= len(dataset):
        indices = list(range(len(dataset)))
        rng.shuffle(indices)
        return dataset.select(indices)
    levels = sorted(set(dataset["level"]))
    per_level = max(1, sample_size // len(levels))
    picked = []
    for lvl in levels:
        pool = [i for i, lv in enumerate(dataset["level"]) if lv == lvl]
        rng.shuffle(pool)
        picked.extend(pool[:per_level])
    rng.shuffle(picked)
    return dataset.select(picked[:sample_size])


def load_existing_ids(output_csv):
    if not os.path.exists(output_csv):
        return set()
    try:
        return set(pd.read_csv(output_csv)["unique_id"].tolist())
    except Exception:  # noqa: BLE001
        return set()


def append_result_to_csv(result, output_csv):
    """Append one row, migrating the header if the schema ever changes."""
    new_columns = list(result.keys())
    if not os.path.exists(output_csv):
        pd.DataFrame([result]).to_csv(output_csv, mode="w", header=True, index=False)
        return
    existing_header = pd.read_csv(output_csv, nrows=0).columns.tolist()
    if existing_header == new_columns:
        pd.DataFrame([result]).to_csv(output_csv, mode="a", header=False, index=False)
        return
    old_df = pd.read_csv(output_csv)
    for col in new_columns:
        if col not in old_df.columns:
            old_df[col] = None
    pd.concat([old_df[new_columns], pd.DataFrame([result])], ignore_index=True).to_csv(
        output_csv, mode="w", header=True, index=False)


def dedupe_csv(output_csv):
    """Keep the first row per unique_id. Guards against two processes writing one file."""
    if not os.path.exists(output_csv):
        return 0
    df = pd.read_csv(output_csv)
    n_dup = int(df["unique_id"].duplicated().sum())
    if n_dup:
        df.drop_duplicates("unique_id", keep="first").to_csv(output_csv, index=False)
        print(f"[warn] removed {n_dup} duplicate unique_id rows from {output_csv} (kept first)")
    return n_dup


def _pid_alive(pid):
    try:
        os.kill(pid, 0)
    except (OSError, ValueError):
        return False
    return True


def acquire_lock(output_csv):
    """Refuse to start if another live process is already writing the same CSV."""
    lock = output_csv + ".lock"
    if os.path.exists(lock):
        try:
            pid = int(open(lock).read().strip())
        except (OSError, ValueError):
            pid = -1
        if pid > 0 and _pid_alive(pid):
            sys.exit(f"[error] {output_csv} is already being written by PID {pid}. "
                     f"Wait for it to finish (or stop it) before re-running.")
        os.remove(lock)  # stale lock from a killed run
    with open(lock, "w") as f:
        f.write(str(os.getpid()))
    return lock


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------
def process_problem(item):
    t0 = time.time()
    response, solve_done_reason = solve_problem(item["problem"])
    solve_elapsed = time.time() - t0

    final_answer = extract_final_answer(response)
    wrapup_used, wrapup_response = False, None
    if final_answer is None:
        print(f"    [warn] no final answer (done_reason={solve_done_reason}, "
              f"len={len(response)} chars) - forcing a wrap-up answer.")
        wrapup_response, wrapup_done_reason = force_wrapup_answer(item["problem"], response)
        final_answer = extract_final_answer(wrapup_response)
        wrapup_used = True
    is_correct = answers_match(final_answer, item["answer"]) if final_answer is not None else None

    rechecks = find_rechecks(response)
    if C.MAX_RECHECKS_PER_PROBLEM is not None and len(rechecks) > C.MAX_RECHECKS_PER_PROBLEM:
        to_classify = sorted(_recheck_sampler.sample(range(len(rechecks)),
                                                     C.MAX_RECHECKS_PER_PROBLEM))
    else:
        to_classify = list(range(len(rechecks)))

    labels = [NOT_CLASSIFIED] * len(rechecks)
    if to_classify:
        workers = min(C.MAX_PARALLEL_CLASSIFY_WORKERS, len(to_classify)) if C.PARALLEL_CLASSIFY else 1
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(classify_recheck, item["problem"], item["answer"], rechecks[i]): i
                       for i in to_classify}
            for fut in as_completed(futures):
                i = futures[fut]
                try:
                    labels[i] = fut.result()
                except JudgeFatalError:
                    raise
                except Exception as e:
                    # Not recorded as inconclusive: the whole problem is skipped and
                    # retried on the next run, so a judge outage cannot bias the labels.
                    raise RuntimeError(f"judge failed for recheck {i}: {e!r}") from e
                print(f"    recheck[{i}] -> {labels[i]}: \"{rechecks[i]['sentence'][:70]}\"")

    elapsed = time.time() - t0
    print(f"    (solve: {solve_elapsed:.1f}s, {len(to_classify)} classify calls of "
          f"{len(rechecks)} rechecks, total: {elapsed:.1f}s)")

    counts = {c: labels.count(c) for c in (SUCCESSFUL_CORRECTION, HARMFUL_CHANGE, FAILED_CORRECTION,
                                           CONFIRMED_CORRECT, INCONCLUSIVE, NOT_CLASSIFIED)}
    return {
        "unique_id": item["unique_id"],
        "subject": item["subject"],
        "level": item["level"],
        "problem": item["problem"],
        "ground_truth_answer": item["answer"],
        "model_final_answer": final_answer,
        "answer_extracted": final_answer is not None,
        "is_correct": is_correct,
        "wrapup_used": wrapup_used,
        "wrapup_response": wrapup_response,
        "full_response": response,
        "num_rechecks": len(rechecks),
        "recheck_labels": json.dumps(labels),
        "num_successful_correction": counts[SUCCESSFUL_CORRECTION],
        "num_harmful_change": counts[HARMFUL_CHANGE],
        "num_failed_correction": counts[FAILED_CORRECTION],
        "num_confirmed_correct": counts[CONFIRMED_CORRECT],
        "num_inconclusive": counts[INCONCLUSIVE],
        "num_not_classified": counts[NOT_CLASSIFIED],
        "num_corrective": counts[SUCCESSFUL_CORRECTION],
        "num_confirmatory": counts[HARMFUL_CHANGE] + counts[FAILED_CORRECTION] + counts[CONFIRMED_CORRECT],
        "response_time_sec": round(elapsed, 1),
    }


def run(run_key, limit=None):
    """Run (or resume) one run key. Returns the output CSV path."""
    from datasets import load_dataset  # imported here so summary scripts don't need it

    spec = configure(run_key, limit)
    os.makedirs(spec["output_dir"], exist_ok=True)
    out = spec["output_path"]
    print(f"Run: {run_key}  model={spec['model_name']}  backend={spec['backend']}  "
          f"({spec['reasoning_setting']})")
    print(f"Output: {out}")

    lock = acquire_lock(out)
    try:
        dedupe_csv(out)
        math500 = load_dataset("HuggingFaceH4/MATH-500", split="test")
        sample = stratified_sample(math500, C.SAMPLE_SIZE, C.RANDOM_SEED)
        if limit:
            sample = sample.select(range(min(limit, len(sample))))
        done = load_existing_ids(out)
        todo = [it for it in sample if it["unique_id"] not in done]
        print(f"{len(sample)} problems in sample, {len(done)} already done, {len(todo)} to run.")

        for n, item in enumerate(todo, 1):
            print(f"\n[{n}/{len(todo)}] (level {item['level']}) {item['unique_id']}: "
                  f"{item['problem'][:60]}...")
            try:
                row = process_problem(item)
            except JudgeFatalError:
                raise  # e.g. a bad API key: stop instead of paying for 500 solves that are then discarded
            except Exception as e:  # noqa: BLE001 - skipped problems are retried on the next run
                print(f"    [error] skipped (will be retried on re-run): {e}")
                continue
            append_result_to_csv(row, out)
            done.add(item["unique_id"])
        dedupe_csv(out)
    finally:
        if os.path.exists(lock):
            os.remove(lock)

    n_rows = len(pd.read_csv(out)) if os.path.exists(out) else 0
    missing = len(sample) - n_rows
    print(f"\nDone: {n_rows}/{len(sample)} problems in {out}"
          + (f"  ({missing} missing - re-run the same command to retry them)" if missing else ""))
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, choices=C.ALL_RUN_KEYS,
                   help="main roster key or ablation key (see config.py)")
    p.add_argument("--limit", type=int, default=None,
                   help="only the first N problems, written to results/smoke/ (smoke test)")
    args = p.parse_args(argv)
    out = run(args.model, args.limit)

    # Point summary for this run (full report with CIs: python summarize.py)
    from metrics import compute_metrics, compute_overall_score
    m = compute_metrics(out)
    s = compute_overall_score(m)
    if s:
        print(f"Score (1-10): {s['score_1_to_10']:.2f}")


if __name__ == "__main__":
    main()
