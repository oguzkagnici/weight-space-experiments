# Hypothesis: E1 (L17 copy-continue units) raises holdout accuracy on rhold, mostly on nhop sizes 4-6 where h-1 stops dominate; knk unchanged.
import json, sys, math, collections
rows = {}
for k in (8, 9):
    for side in ("original", "edited"):
        for r in map(json.loads, open(f"work/fwd_0{k}/gen_{k}_{side}.jsonl")):
            rows.setdefault(r["id"], {})[side] = r
ids = sorted(rows)
d = [int(rows[i]["edited"]["correct"]) - int(rows[i]["original"]["correct"]) for i in ids]
n = len(d); m = sum(d) / n; sd = math.sqrt(sum((x - m) ** 2 for x in d) / (n - 1))
print(f"n {n} acc orig {100*sum(rows[i]['original']['correct'] for i in ids)/n:.2f} edit {100*sum(rows[i]['edited']['correct'] for i in ids)/n:.2f}"
      f" diff {100*m:+.2f} SE {100*sd/math.sqrt(n):.2f} +{d.count(1)}/-{d.count(-1)}")
for side in ("original", "edited"):
    c = sum(bool(rows[i][side]["cut"]) for i in ids); t = sum(rows[i][side]["tokens"] for i in ids) / n
    print(side, f"cut {c}/{n} ({100*c/n:.1f}%) mean tokens {t:.0f}")
g = collections.defaultdict(lambda: [0, 0, 0])
for i in ids:
    key = ":".join(i.split(":")[1:3]); g[key][0] += 1
    g[key][1] += rows[i]["original"]["correct"]; g[key][2] += rows[i]["edited"]["correct"]
for k in sorted(g): print(k, "n %d orig %d edit %d" % tuple(g[k]))
