"""D81: which chain position each subject picks on nhopmc. Usage: python scripts/nhop_chain_pos.py 2 base loop_L08-15_b1.0 ...
Columns: accuracy, share picking the hop-1 person, mean P(gold), mean P(hop-1), mean log P(gold)/P(hop-1).
Questions where the hop-1 person is also the gold answer (mentor 2-cycles) are left out."""
import json, re, math, sys
import os
BENCH = os.environ.get('BENCH', 'nhopmc')
Q = {}
for l in open('data/reason_mc.jsonl'):
    q = json.loads(l)
    if not q['id'].startswith(BENCH + '_'): continue
    facts = dict(re.findall(r"^(\w+)'s mentor is (\w+)\.$", q['question'], re.M))
    start = re.search(r"of (\w+)\?\s*$", q['question']).group(1)
    hops = int(q['id'].split('_')[1])
    chain = [start]
    for _ in range(hops + 1): chain.append(facts[chain[-1]])
    Q[q['id']] = (hops, q['options'], chain)
HS = [int(x) for x in sys.argv[1].split(',')]; whos = sys.argv[2:]
print("who | acc | pick hop-1 | mean P(gold) | mean P(hop-1) | mean log P(gold)/P(hop-1)")
for w in whos:
    rows = [json.loads(l) for l in open(f'runs/bench/{BENCH}/{w}_direct.jsonl')]
    n = 0; hop1 = 0; gold = 0; pg = 0; p1 = 0; lr = 0
    for r in rows:
        h, opts, chain = Q[r['id']]
        if h not in HS or chain[1] == chain[h]: continue
        n += 1
        i1 = opts.index(chain[1]); ig = r['answer']
        assert opts[ig] == chain[h]
        if r['pred'] == i1: hop1 += 1
        if r['pred'] == ig: gold += 1
        pg += r['probs'][ig]; p1 += r['probs'][i1]
        lr += math.log(max(r['probs'][ig],1e-6)) - math.log(max(r['probs'][i1],1e-6))
    print(f"{w} n={n} | {100*gold/n:.1f} | {100*hop1/n:.1f} | {pg/n:.3f} | {p1/n:.3f} | {lr/n:+.2f}")
