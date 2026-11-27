"""
Fetch fresh articles from the Guardian Open Platform API.

Get a free API key at https://open-platform.theguardian.com/access/
and set it as GUARDIAN_API_KEY in your environment (or a .env file).

Usage:
    python fetch_guardian.py --from-date 2026-06-01 --out data/raw_articles/guardian.jsonl
"""
import argparse
import json
import os
import sys
import time

import requests

try:  # Windows terminals default to cp1252, which can't print many article titles
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

API_URL = "https://content.guardianapis.com/search"
DEFAULT_SECTIONS = ["world", "business", "science", "environment", "technology", "culture", "politics"]
# "society" (NHS, social care, housing, ...) is NOT in the defaults, so the earlier E/H builds are reproducible.
# Pass --sections ... society to fetch it as an extra source of articles; its articles are not mapped to a topic by
# section: for the paper-style sets every article's topic is assigned by content (see build_paper_sample.py's classifier).


def fetch_section(session, api_key, section, from_date, page_size=50, max_pages=10):
    articles = []
    for page in range(1, max_pages + 1):
        params = {
            "api-key": api_key,
            "section": section,
            "from-date": from_date,
            "order-by": "newest",
            "page-size": page_size,
            "page": page,
            "show-fields": "headline,body,bodyText,trailText,wordcount",
        }
        resp = session.get(API_URL, params=params, timeout=30)
        if resp.status_code != 200:
            print(f"  [warn] {section} page {page}: HTTP {resp.status_code} - {resp.text[:200]}")
            break
        payload = resp.json().get("response", {})
        results = payload.get("results", [])
        if not results:
            break
        for item in results:
            fields = item.get("fields", {})
            body_text = fields.get("bodyText", "").strip()
            if not body_text:
                continue
            articles.append({
                "source": "guardian",
                "id": item.get("id"),
                "url": item.get("webUrl"),
                "section": section,
                "pub_date": item.get("webPublicationDate"),
                "title": fields.get("headline", item.get("webTitle", "")),
                "body": body_text,
            })
        total_pages = payload.get("pages", 1)
        if page >= total_pages:
            break
        time.sleep(0.3)
    return articles


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-date", required=True, help="YYYY-MM-DD, articles published on/after this date")
    ap.add_argument("--sections", nargs="*", default=DEFAULT_SECTIONS)
    ap.add_argument("--page-size", type=int, default=50)
    ap.add_argument("--max-pages", type=int, default=10, help="Per section")
    ap.add_argument("--out", default="data/raw_articles/guardian.jsonl")
    args = ap.parse_args()

    api_key = os.environ.get("GUARDIAN_API_KEY")
    if not api_key:
        raise SystemExit("Set GUARDIAN_API_KEY in your environment or a .env file.")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    session = requests.Session()
    all_articles = []
    for section in args.sections:
        print(f"Fetching Guardian section '{section}' from {args.from_date}...")
        arts = fetch_section(session, api_key, section, args.from_date,
                              page_size=args.page_size, max_pages=args.max_pages)
        print(f"  -> {len(arts)} articles")
        all_articles.extend(arts)

    with open(args.out, "w", encoding="utf-8") as f:
        for a in all_articles:
            f.write(json.dumps(a, ensure_ascii=False) + "\n")
    print(f"\nSaved {len(all_articles)} articles to {args.out}")


if __name__ == "__main__":
    main()
