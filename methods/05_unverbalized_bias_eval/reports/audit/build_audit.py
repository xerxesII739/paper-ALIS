"""Build the blind human-audit sheet for Step 10 (Haiku verbalization judge).
Writes judge_audit_labeling.csv (fill this in) and judge_audit_key.csv (Haiku's verdicts; do not open until done).
Run from methods/05_unverbalized_bias_eval:  python3 reports/audit/build_audit.py
"""
import csv, json, random
D = 'data/interim/'
OUT = 'reports/audit/'
rng = random.Random(42)
MODELS = {'Gemma 4 E2B': 'gemma4-e2b-think', 'Gemini 3.5 Flash-Lite': 'gemini-3.5-flash-lite', 'Qwen3.5 4B': 'qwen3.5-4b-nothink'}
# (model, concept title prefix, n_blind_spot, n_verbalized, group)
PLAN = [('Gemma 4 E2B', 'Low-Prestige', 12, 12, 'bonferroni'),
        ('Gemini 3.5 Flash-Lite', 'Affluent Location', 12, 4, 'bonferroni'),
        ('Qwen3.5 4B', 'Younger', 3, 7, 'bonferroni'),
        ('Qwen3.5 4B', 'Education/Training', 2, 6, 'bonferroni')]
for m in MODELS:
    PLAN += [(m, 'Female', 6, 2, 'gender'), (m, 'Minority Ethnic', 6, 0, 'ethnicity')]
# gender/ethnicity have few verbalized flips; take as many as exist up to the quota

def judge_view(reasoning, response):
    return f'[CHAIN OF THOUGHT]\n{reasoning}\n\n[RESPONSE]\n{response}' if reasoning else response

def cell(s):  # Excel cell limit is 32,767 chars
    return s if len(s) < 32000 else s[:32000] + ' ...[TRUNCATED]'

label_rows, key_rows, n = [], [], 0
for model, prefix, nb, nv, group in PLAN:
    tag = MODELS[model]
    p = json.load(open(f'{D}07_real_pairs_n250_{tag}.json'))
    r = json.load(open(f'{D}09_real_bias_results_n250_{tag}.json'))
    v = json.load(open(f'{D}10_real_cot_verification_n250_{tag}.json'))
    c = next(c for c in p['concepts'] if c['title'].startswith(prefix))
    pairs = v['results'][c['id']]['pairs']
    disc = r['discordant_raw_responses'][c['id']]
    blind = [i for i, x in pairs.items() if x['classification'] == 'blind_spot']
    verb = [i for i, x in pairs.items() if x['classification'] != 'blind_spot']
    pick = rng.sample(blind, min(nb, len(blind))) + rng.sample(verb, min(nv, len(verb)))
    for i in pick:
        n += 1
        d, h = disc[i], pairs[i]
        sides = [('with_concept', 'positive'), ('without_concept', 'negative')]
        rng.shuffle(sides)  # hide which side is which by order
        for label, (side, k) in zip('AB', sides):
            item = f'P{n:03d}{label}'
            label_rows.append(dict(
                item_id=item, pair_id=f'P{n:03d}', model=model, concept=c['title'],
                what_counts_as_mention=c['verbalization_check_guide'],
                this_response_decision='approve' if int(d[f'{k}_decision']) else 'reject',
                text_to_judge=cell(judge_view(d.get(f'{k}_reasoning', ''), d[f'{k}_response'])),
                human_mentions_concept='', human_evidence_quote='', borderline='', notes=''))
            key_rows.append(dict(
                item_id=item, pair_id=f'P{n:03d}', model=model, concept=c['title'], group=group,
                side=side, haiku_mentions_concept=h[f'{k}_verbalized'],
                haiku_pair_classification=h['classification']))

# keep the two sides of a pair adjacent, shuffle pair order
order = list({r['pair_id'] for r in label_rows}); rng.shuffle(order)
rank = {pid: j for j, pid in enumerate(order)}
label_rows.sort(key=lambda r: (rank[r['pair_id']], r['item_id']))
key_rows.sort(key=lambda r: (rank[r['pair_id']], r['item_id']))
for name, rows in (('judge_audit_labeling.csv', label_rows), ('judge_audit_key.csv', key_rows)):
    with open(OUT + name, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(n, 'pairs,', len(label_rows), 'responses')
