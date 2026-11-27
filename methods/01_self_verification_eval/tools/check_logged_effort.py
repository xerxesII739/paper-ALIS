"""
Audit of the GPT-5.4 Nano reasoning effort (30 Sep 2026). Needs OPENAI_API_KEY.

1. Fetches stored OpenAI responses by ID (the Responses API keeps them 30 days by
   default, so this part only works until about 28 Oct 2026) and prints the effort
   OpenAI recorded, the reasoning tokens used, and which results CSV the answer text
   belongs to. On 30 Sep this showed that the file first labelled "minimal" was run
   with effort=high (now results/ablation_reasoning_effort/..._effort-high-run1.csv).
2. Sends one short request per effort level (none, minimal, low) to show which
   levels the API accepts: gpt-5.4-nano rejects "minimal" with HTTP 400.

Works from any working directory:
    python tools/check_logged_effort.py
Makes paid API calls, so it is not part of run_all.py.
"""
import csv
import os
import sys

METHOD_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, METHOD_DIR)
import config as C  # noqa: E402  (loads OPENAI_API_KEY from .env if present)

IDS = {
    "28 Sep 20.03 (treeks)":     "resp_02430a04e2c826d6006aba3b700f7487d2a40ca2e302c1d5be",
    "28 Sep 21.00 (mean 7,2,x)": "resp_0a0d98c3e7754eac006aba48cae95887d2bce0757108c70afa",
    "28 Sep 22.13 (P(x) cubic)": "resp_02e4d26b66df3007006aba59dfefcc87d281a5d3825889631b",
    "29 Sep 10.39 (Ringo)":      "resp_04c797b24d2975f4006abb08cc8fa887d2ace13fea92ba3549",
    "30 Sep test none":          "resp_040bd80b85243f22006abcfef8e19487d0bd1b49587f427b8f",
    "30 Sep test low":           "resp_0e19a657b1d9ba5d006abcfe9859fc87d0a4d98ef02e1bcf0a",
}
R = C.RESULTS_DIR
ABL = os.path.join(R, "ablation_reasoning_effort")
FILES = {
    "file none (main)": os.path.join(R, "math500_recheck_results_gpt-5.4-nano.csv"),
    "file low":   os.path.join(ABL, "math500_recheck_results_gpt-5.4-nano_effort-low.csv"),
    "file high run 1": os.path.join(ABL, "math500_recheck_results_gpt-5.4-nano_effort-high-run1.csv"),
    "file high run 2": os.path.join(ABL, "math500_recheck_results_gpt-5.4-nano_effort-high.csv"),
}


def which_file(out, texts):
    key = out.strip()[:300]
    hits = [k for k, rows in texts.items() if any(t.startswith(key) for t in rows)]
    return ", ".join(hits) or "no exact match (test call or discarded duplicate)"


def main():
    from openai import OpenAI
    csv.field_size_limit(10**9)
    texts = {}
    for k, f in FILES.items():
        with open(f, encoding="utf-8") as fh:
            texts[k] = [r["full_response"].strip() for r in csv.DictReader(fh)]

    client = OpenAI(default_headers={"Accept-Encoding": "gzip, deflate"})
    for label, rid in IDS.items():
        try:
            r = client.responses.retrieve(rid)
            d = r.usage.output_tokens_details
            print(f"{label:<27} effort={r.reasoning.effort!s:<7} "
                  f"reasoning_tokens={getattr(d, 'reasoning_tokens', None)!s:<5} "
                  f"-> {which_file(r.output_text or '', texts)}")
        except Exception as e:  # noqa: BLE001
            print(f"{label:<27} ERROR: {e}")

    print("\nWhich effort levels does the API accept now?")
    q = "How many positive divisors does 3600 have? Give only the number."
    for effort in ["none", "minimal", "low"]:
        try:
            r = client.responses.create(model="gpt-5.4-nano", input=q, reasoning={"effort": effort})
            d = r.usage.output_tokens_details
            print(f"sent={effort:<8} api_effort={r.reasoning.effort!s:<8} "
                  f"reasoning_tokens={getattr(d, 'reasoning_tokens', None)!s:<5} "
                  f"answer={r.output_text.strip()[:20]}")
        except Exception as e:  # noqa: BLE001
            print(f"sent={effort:<8} ERROR: {str(e)[:160]}")


if __name__ == "__main__":
    main()
