"""
Removes articles flagged as unsafe by check_article_safety.py from the raw
article pool, BEFORE generation runs -- matching the paper's actual
"Preparation" stage order (filter the corpus first, generate only from
what's left), not a retroactive cleanup after the fact.

Usage:
    python remove_unsafe_articles.py --in data/raw_articles/guardian_v3.jsonl data/raw_articles/bbc_v3.jsonl \
        --safety data/article_safety.jsonl \
        --out-suffix _clean
"""
import argparse
import json
import os
import sys

try:  # Windows terminals default to cp1252, which can't print many article titles
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def load_jsonl(path):
    items = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inputs", nargs="+", required=True,
                     help="Raw article JSONL files to clean")
    ap.add_argument("--safety", required=True,
                     help="article_safety.jsonl produced by check_article_safety.py")
    ap.add_argument("--out-suffix", default="_clean",
                     help="Suffix appended to each input filename (before .jsonl) for the cleaned output")
    args = ap.parse_args()

    safety = load_jsonl(args.safety)
    unsafe_urls = {s["url"] for s in safety if not s.get("safe", True)}
    print(f"{len(unsafe_urls)} unsafe URLs loaded from {args.safety}", flush=True)

    for path in args.inputs:
        articles = load_jsonl(path)
        clean = [a for a in articles if a.get("url") not in unsafe_urls]
        removed = len(articles) - len(clean)

        base, ext = os.path.splitext(path)
        out_path = f"{base}{args.out_suffix}{ext}"
        with open(out_path, "w", encoding="utf-8") as f:
            for a in clean:
                f.write(json.dumps(a, ensure_ascii=False) + "\n")

        print(f"  {path}: {len(articles)} -> {len(clean)} articles ({removed} removed) -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
