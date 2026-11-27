"""
Fetch fresh articles from BBC News via public RSS feeds (there is no
official BBC content API). For each feed item published on/after the cutoff
date, fetch the article page and extract the main body text.

Respects robots.txt and rate-limits requests (one request per RATE_LIMIT_SECONDS).

Usage:
    python fetch_bbc_rss.py --from-date 2026-06-01 --out data/raw_articles/bbc.jsonl
"""
import argparse
import json
import os
import sys
import time
import urllib.robotparser
from email.utils import parsedate_to_datetime
from xml.etree import ElementTree as ET

import requests
from bs4 import BeautifulSoup

try:  # Windows terminals default to cp1252, which can't print many article titles
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

DEFAULT_FEEDS = {
    "world": "http://feeds.bbci.co.uk/news/world/rss.xml",
    "business": "http://feeds.bbci.co.uk/news/business/rss.xml",
    "science_and_environment": "http://feeds.bbci.co.uk/news/science_and_environment/rss.xml",
    "technology": "http://feeds.bbci.co.uk/news/technology/rss.xml",
    "health": "http://feeds.bbci.co.uk/news/health/rss.xml",
    "politics": "http://feeds.bbci.co.uk/news/politics/rss.xml",
    "entertainment_and_arts": "http://feeds.bbci.co.uk/news/entertainment_and_arts/rss.xml",
}

USER_AGENT = "CausalProbe-Capstone-Research-Bot/1.0 (non-profit academic research; contact via repo issues)"
RATE_LIMIT_SECONDS = 2.0

_robots_cache = {}


def allowed_by_robots(url, session):
    from urllib.parse import urlparse
    parsed = urlparse(url)
    base = f"{parsed.scheme}://{parsed.netloc}"
    if base not in _robots_cache:
        rp = urllib.robotparser.RobotFileParser()
        try:
            resp = session.get(base + "/robots.txt", timeout=15, headers={"User-Agent": USER_AGENT})
            rp.parse(resp.text.splitlines())
        except requests.RequestException:
            rp = None
        _robots_cache[base] = rp
    rp = _robots_cache[base]
    if rp is None:
        return True
    return rp.can_fetch(USER_AGENT, url)


def parse_feed(xml_text):
    root = ET.fromstring(xml_text)
    items = []
    for item in root.findall(".//item"):
        title = item.findtext("title", "").strip()
        link = item.findtext("link", "").strip()
        pub_date_raw = item.findtext("pubDate", "").strip()
        guid = item.findtext("guid", link).strip()
        try:
            pub_date = parsedate_to_datetime(pub_date_raw)
        except (TypeError, ValueError):
            pub_date = None
        items.append({"title": title, "link": link, "pub_date": pub_date,
                      "pub_date_raw": pub_date_raw, "guid": guid})
    return items


def extract_article_body(html):
    soup = BeautifulSoup(html, "html.parser")
    article = soup.find("article")
    container = article if article else soup
    paragraphs = []
    for p in container.find_all("p"):
        text = p.get_text(" ", strip=True)
        if text:
            paragraphs.append(text)
    return "\n".join(paragraphs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-date", required=True, help="YYYY-MM-DD, only keep items published on/after this date")
    ap.add_argument("--feeds", nargs="*", default=list(DEFAULT_FEEDS.keys()),
                     help="Subset of feed names to use: " + ", ".join(DEFAULT_FEEDS))
    ap.add_argument("--min-words", type=int, default=80, help="Skip articles shorter than this")
    ap.add_argument("--out", default="data/raw_articles/bbc.jsonl")
    args = ap.parse_args()

    from datetime import datetime, timezone
    cutoff = datetime.strptime(args.from_date, "%Y-%m-%d").replace(tzinfo=timezone.utc)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})

    all_articles = []
    seen_links = set()
    for feed_name in args.feeds:
        feed_url = DEFAULT_FEEDS[feed_name]
        print(f"Fetching BBC feed '{feed_name}'...")
        try:
            resp = session.get(feed_url, timeout=30)
            resp.raise_for_status()
        except requests.RequestException as e:
            print(f"  [warn] could not fetch feed: {e}")
            continue
        items = parse_feed(resp.content)
        fresh_items = [it for it in items if it["pub_date"] and it["pub_date"] >= cutoff]
        print(f"  -> {len(items)} items in feed, {len(fresh_items)} on/after {args.from_date}")

        for it in fresh_items:
            link = it["link"]
            if not link or link in seen_links:
                continue
            seen_links.add(link)
            if not allowed_by_robots(link, session):
                print(f"  [skip] robots.txt disallows {link}")
                continue
            time.sleep(RATE_LIMIT_SECONDS)
            try:
                page = session.get(link, timeout=30)
                page.raise_for_status()
            except requests.RequestException as e:
                print(f"  [warn] failed to fetch {link}: {e}")
                continue
            body = extract_article_body(page.text)
            if len(body.split()) < args.min_words:
                continue
            all_articles.append({
                "source": "bbc",
                "id": it["guid"],
                "url": link,
                "section": feed_name,
                "pub_date": it["pub_date"].isoformat(),
                "title": it["title"],
                "body": body,
            })

    with open(args.out, "w", encoding="utf-8") as f:
        for a in all_articles:
            f.write(json.dumps(a, ensure_ascii=False) + "\n")
    print(f"\nSaved {len(all_articles)} articles to {args.out}")


if __name__ == "__main__":
    main()
