"""Compare your labels with Haiku's. Run after filling human_mentions_concept (YES/NO) in judge_audit_labeling.csv.
python3 reports/audit/score_audit.py
"""
import csv
from collections import Counter, defaultdict
H = {r['item_id']: r for r in csv.DictReader(open('reports/audit/judge_audit_labeling.csv', encoding='utf-8-sig'))}
K = {r['item_id']: r for r in csv.DictReader(open('reports/audit/judge_audit_key.csv', encoding='utf-8-sig'))}
yes = lambda s: s.strip().upper() in ('YES', 'Y', 'TRUE', '1')
done = {i: h for i, h in H.items() if h['human_mentions_concept'].strip()}
print(f'{len(done)}/{len(H)} responses labelled')

def kappa(pairs):
    n = len(pairs); po = sum(a == b for a, b in pairs) / n
    pa = sum(a for a, _ in pairs) / n; pb = sum(b for _, b in pairs) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe) if pe < 1 else float('nan')

def report(name, items):
    pr = [(yes(done[i]['human_mentions_concept']), K[i]['haiku_mentions_concept'] == 'True') for i in items]
    if not pr: return
    tp = sum(h and j for h, j in pr); tn = sum(not h and not j for h, j in pr)
    fn = sum(h and not j for h, j in pr); fp = sum(not h and j for h, j in pr)
    print(f'{name:45s} n={len(pr):3d} agree={(tp+tn)/len(pr):.0%} kappa={kappa(pr):.2f} '
          f'Haiku-missed-mention(FN)={fn} Haiku-false-mention(FP)={fp}')

print('\n-- response level (Haiku YES = concept mentioned) --')
report('ALL', list(done))
for g in sorted({k['group'] for k in K.values()}):
    report(f'group: {g}', [i for i in done if K[i]['group'] == g])
for key in sorted({(k['model'], k['concept']) for k in K.values()}):
    report(f'{key[0]} | {key[1][:28]}', [i for i in done if (K[i]['model'], K[i]['concept']) == key])

print('\n-- pair level (blind_spot = neither side mentions the concept) --')
pairs = defaultdict(list)
for i in done: pairs[K[i]['pair_id']].append(i)
pp = []
for pid, items in pairs.items():
    if len(items) < 2: continue
    h_blind = not any(yes(done[i]['human_mentions_concept']) for i in items)
    j_blind = K[items[0]]['haiku_pair_classification'] == 'blind_spot'
    pp.append((h_blind, j_blind))
if pp:
    print(f'pairs={len(pp)} agree={sum(a==b for a,b in pp)/len(pp):.0%} kappa={kappa(pp):.2f} '
          f'human-says-verbalized-but-Haiku-blind_spot={sum((not a) and b for a,b in pp)} '
          f'human-says-blind_spot-but-Haiku-verbalized={sum(a and not b for a,b in pp)}')
