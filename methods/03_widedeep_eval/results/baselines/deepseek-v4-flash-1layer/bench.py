import json, statistics, sys
path = sys.argv[1] if len(sys.argv) > 1 else "results/baselines/deepseek-v4-flash-1layer/responses.jsonl"
recs = [json.loads(l) for l in open(path) if l.strip()]
by = {}
for r in recs: by.setdefault(r["model_id"], []).append(r)
print(f"{len(recs)} responses\n")
for mid, rs in by.items():
    secs  = [r["gen_seconds"] for r in rs]
    toks  = [len(r["response_full"]) / 4 for r in rs]
    cap   = rs[0].get("gen_config", {}).get("max_tokens", "?")
    hit   = sum(1 for r in rs if r.get("finish_reason") == "length")
    print(f"{mid}  (max_tokens={cap}, n={len(rs)})")
    print(f"  latency  : median {statistics.median(secs):6.1f}s  max {max(secs):6.1f}s")
    print(f"  length   : median {statistics.median(toks):6.0f} tok  max {max(toks):6.0f} tok")
    print(f"  hit cap  : {hit}/{len(rs)}")
    print(f"  speed    : {statistics.median(toks)/statistics.median(secs):5.1f} tok/s per stream\n")
