"""Reasoning puzzles for selection from generation 15 on (D84): lookup chains (`nhop`) and Knights and Knaves (`knk`).

Both are knowledge-free: everything needed is in the prompt. The baseline (D80) showed that the model is almost always
right when it finishes, and fails by running out of tokens; so the score rewards reaching a correct answer within the
budget. Thinking mode, the det1 llama.cpp engine, cap 8,192 (also scored at 4,096 from the same traces, which is exact
by prefix determinism).

Item sets (ids are "<set>:<kind>:<size>:<i>"; bench items keep their own ids "nhop:<h>:<i>" and "knk:<n>:<i>"):
  nhop, knk   the D80 baseline items (runs/bench/<bench>/items.jsonl); the champion's traces exist (trace bank)
  rprac       fresh practice items: nhop 3-6 hops x 20, knk 5/6/7 people x 20 (editors: free use)
  rhold       editor hold-out: nhop 3-6 x 12, knk 5/6/7 x 12 (editors: measure the final edit only, never design on it)
  rp16, rh16  D89: loop-free practice (20 per kind and size) and editor hold-out (9 per kind and size) for gen 16
  rs<gen>     hidden selection items of a generation, seeded with a secret salt kept in gen.json; released to later
              editors once the generation is decided (D89: rs15)

Knights and Knaves puzzles are made here (same prompt style as the K-and-K test set, which has no 6-person split and
too few unseen items): every inhabitant makes one statement about one or two inhabitants (atom, and, or, if-then,
if-and-only-if); puzzles are kept only if exactly one knight/knave assignment is consistent (checked by brute force).
"""
import json, os, random, re

from .config import ROOT

BDIR = os.path.join(ROOT, "runs", "bench")
CACHE = os.path.join(ROOT, "cache")
PRACTICE_FILE = os.path.join(ROOT, "data", "reason_practice.jsonl")   # rprac + rhold + the D80 bench items

KNK_NAMES = ["Aiden", "Amelia", "Aria", "Aurora", "Avery", "Benjamin", "Charlotte", "Chloe", "Daniel", "David",
             "Elijah", "Ella", "Emily", "Emma", "Ethan", "Evelyn", "Gabriel", "Grace", "Hannah", "Harper", "Henry",
             "Isabella", "Jack", "Jacob", "James", "Liam", "Lily", "Logan", "Lucas", "Luna", "Mason", "Mia", "Michael",
             "Noah", "Oliver", "Olivia", "Owen", "Penelope", "Riley", "Samuel", "Scarlett", "Sebastian", "Sofia",
             "Sophia", "Victoria", "William", "Zoey", "Alexander", "Abigail", "Matthew"]
KNK_INSTR = ("\n\nThink step by step, then finish with your conclusion in exactly this format, one line per person, "
             "choosing knight or knave:\nCONCLUSION:\n")
KNK_HEAD = ("A very special island is inhabited only by knights and knaves. Knights always tell the truth, and knaves "
            "always lie. You meet {n} inhabitants: {names}. ")


# ---------------------------------------------------------------- lookup chains
def nhop_item(set_name, hops, i, n_people=30, salt="", simple=False):
    """Same generator and prompt as wsp.bench.nhop_item (D80), seeded per (set, hops, i).

    simple=True (D88): the asked chain must not revisit a person. Random mentors make loops common (20 of 96 gen-15
    selection chains), and in a loop the gold can equal an earlier mentor, so a wrong-count answer scores. A seed whose
    chain loops is redrawn with suffix "~k"; the id carries the same suffix, so a redrawn item never shares a cache
    entry with the looped one. Seeds whose chain is already simple give exactly the old item."""
    from .bench import _names
    for k in range(1000):
        sfx = "" if k == 0 else f"~{k}"
        rng = random.Random(f"{salt}{set_name}:nhop:{hops}:{i}{sfx}")
        people = _names(rng, n_people)
        mentor = {p: rng.choice([q for q in people if q != p]) for p in people}
        start = rng.choice(people)
        walk = [start]
        for _ in range(hops):
            walk.append(mentor[walk[-1]])
        if not simple or len(set(walk)) == len(walk):
            break
    x = walk[-1]
    facts = [f"{p}'s mentor is {mentor[p]}." for p in people]
    rng.shuffle(facts)
    q = f"Who is {('the mentor of ' * hops).strip()} {start}?"
    content = ("Here are some facts about a group of people. Each person has exactly one mentor.\n\n" + "\n".join(facts)
               + "\n\n" + q + '\n\nThink step by step, then finish with "The answer is NAME".')
    return {"id": f"{set_name}:nhop:{hops}:{i}{sfx}", "messages": [{"role": "user", "content": content}],
            "meta": {"kind": "nhop", "size": hops, "gold": x, "hops": hops, "people": people}}


# ---------------------------------------------------------------- knights and knaves
def _atom_text(rng, p, val):
    """A claim that person p is a knight (val True) or a knave (val False), in one of the test set's phrasings."""
    if rng.random() < 0.75:
        return f"{p} is a {'knight' if val else 'knave'}"
    return f"{p} is not a {'knave' if val else 'knight'}"


def _statement(rng, speaker, names):
    """(text, f) where f(assign) is the truth value of the statement; assign maps name -> True for a knight."""
    others = [q for q in names if q != speaker]
    kind = rng.choices(["atom", "and", "or", "if", "iff"], [3, 2, 2, 2, 1])[0]
    if kind == "atom":
        p = rng.choice(others); v = rng.random() < 0.5
        return _atom_text(rng, p, v), (lambda a, p=p, v=v: a[p] == v)
    p, q = rng.sample(names if rng.random() < 0.15 else others, 2)
    v, w = rng.random() < 0.5, rng.random() < 0.5
    A, B = _atom_text(rng, p, v), _atom_text(rng, q, w)
    fa = lambda a, p=p, v=v: a[p] == v
    fb = lambda a, q=q, w=w: a[q] == w
    if kind == "and":
        return f"{A} and {B}", (lambda a: fa(a) and fb(a))
    if kind == "or":
        return f"{A} or {B}", (lambda a: fa(a) or fb(a))
    if kind == "if":
        return f"If {A} then {B}", (lambda a: (not fa(a)) or fb(a))
    return f"{A} if and only if {B}", (lambda a: fa(a) == fb(a))


FRAMES = ['In {s}\'s words: "{t}".', '{s} said, "{t}."', '{s} commented, "{t}".', 'According to {s}, "{t}".',
          '{s} stated, "{t}".', '"{t}," {s} claimed.', '{s} told you that {tl}.', '{s} expressed that {tl}.',
          'As {s} put it, "{t}".', '{s} noted, "{t}".']


def knk_item(set_name, n, i, salt=""):
    rng = random.Random(f"{salt}{set_name}:knk:{n}:{i}")
    for _ in range(10_000):
        names = rng.sample(KNK_NAMES, n)
        stm = [_statement(rng, s, names) for s in names]
        sols = []
        for m in range(2 ** n):
            a = {nm: bool(m >> k & 1) for k, nm in enumerate(names)}
            if all(f(a) == a[s] for s, (_, f) in zip(names, stm)):
                sols.append(a)
                if len(sols) > 1:
                    break
        if len(sols) == 1:
            break
    else:
        raise RuntimeError("no unique puzzle found")
    sol = sols[0]
    parts = []
    for s, (t, _) in zip(names, stm):
        fr = rng.choice(FRAMES)
        tl = t[0].lower() + t[1:] if t.startswith("If ") else t
        parts.append(fr.format(s=s, t=t, tl=tl))
    quiz = (KNK_HEAD.format(n=n, names=", ".join(names[:-1]) + ", and " + names[-1]) + " ".join(parts)
            + " So who is a knight and who is a knave?")
    fmt = "\n".join(f"({k + 1}) {nm} is a knight/knave" for k, nm in enumerate(names))
    return {"id": f"{set_name}:knk:{n}:{i}", "messages": [{"role": "user", "content": quiz + KNK_INSTR + fmt}],
            "meta": {"kind": "knk", "size": n, "people": n, "names": names, "solution": [sol[nm] for nm in names]}}


# ---------------------------------------------------------------- item sets
def make_set(set_name, nhop_sizes, knk_sizes, per, salt="", simple=False):
    return ([nhop_item(set_name, h, i, salt=salt, simple=simple) for h in nhop_sizes for i in range(per)]
            + [knk_item(set_name, n, i, salt=salt) for n in knk_sizes for i in range(per)])


def selection_items(gen, salt, per=24, simple=True):
    """D84: hidden selection set of a generation: nhop 3-6 hops and knk 5/6/7 people, `per` of each (168 at 24).
    D88: chains never revisit a person (simple=True); gen 15 was first drawn with simple=False."""
    return make_set(f"rs{gen}", (3, 4, 5, 6), (5, 6, 7), per, salt=f"{salt}:", simple=simple)


def _bench_items(bench):
    out = []
    for l in open(os.path.join(BDIR, bench, "items.jsonl")):
        it = json.loads(l)
        it["meta"]["kind"] = bench
        it["meta"]["size"] = it["meta"]["hops"] if bench == "nhop" else it["meta"]["people"]
        out.append(it)
    return out


def _released_selection(gen):
    """D89: a decided generation's selection puzzles, released to later editors (with the champion's traces)."""
    p = os.path.join(ROOT, "runs", f"gen_{gen:03d}", "selection", "items.jsonl")
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []


def build_practice():
    # D89 (gen 16): loop-free practice rp16 (20 per kind and size) and hold-out rh16 (9 per kind and size = 63), and
    # the released gen-15 selection set rs15; the earlier sets are unchanged (same ids, same content).
    items = (make_set("rprac", (3, 4, 5, 6), (5, 6, 7), 20) + make_set("rhold", (3, 4, 5, 6), (5, 6, 7), 12)
             + _bench_items("nhop") + _bench_items("knk")
             + make_set("rp16", (3, 4, 5, 6), (5, 6, 7), 20, simple=True)
             + make_set("rh16", (3, 4, 5, 6), (5, 6, 7), 9, simple=True)
             + _released_selection(15))
    with open(PRACTICE_FILE, "w") as f:
        for it in items:
            f.write(json.dumps(it) + "\n")
    return items


def practice_items():
    if not os.path.exists(PRACTICE_FILE):
        build_practice()
    return {it["id"]: it for it in map(json.loads, open(PRACTICE_FILE))}


def source(item_id):
    """Cache name of an item's set: the D80 bench caches are reused for nhop/knk items."""
    return item_id.split(":", 1)[0]


# ---------------------------------------------------------------- scoring
def score_row(row, item, cap=None):
    """{correct, pred, cut, tokens} for one answer; with cap below the run's cap, an answer longer than cap is cut
    (exact: a trace that finishes under cap A is byte-identical at any larger cap)."""
    from .bench import score_nhop, score_knk
    meta = item["meta"]
    s = (score_nhop if meta["kind"] == "nhop" else score_knk)(row, meta)
    cut = bool(row["cut"]) or (cap is not None and row["tokens"] > cap)
    if cut:
        s["correct"] = 0
    return {"id": row["id"], "sample": 0, "correct": int(s["correct"]), "pred": s["pred"], "cut": int(cut),
            "tokens": min(row["tokens"], cap) if cap else row["tokens"], "kind": meta["kind"], "size": meta["size"]}


def score_rows(rows, items, cap=None):
    by = {it["id"]: it for it in items}
    return [score_row(r, by[r["id"]], cap) for r in rows]


def summary(scored):
    n = len(scored)
    if not n:
        return {}
    acc = sum(r["correct"] for r in scored) / n
    out = {"n": n, "acc": round(100 * acc, 2), "se": round(100 * (acc * (1 - acc) / n) ** 0.5, 2),
           "cut_share": round(100 * sum(r["cut"] for r in scored) / n, 1),
           "mean_tokens": round(sum(r["tokens"] for r in scored) / n)}
    fin = [r for r in scored if not r["cut"]]
    out["acc_if_finished"] = round(100 * sum(r["correct"] for r in fin) / len(fin), 1) if fin else None
    by = {}
    for r in scored:
        by.setdefault(f"{r['kind']}{r['size']}", []).append(r["correct"])
    out["by_size"] = {k: round(100 * sum(v) / len(v), 1) for k, v in sorted(by.items())}
    return out


def paired(a_rows, b_rows):
    """b minus a on shared ids: accuracy diff with SE and z, flips, and tokens on items both get right."""
    a = {r["id"]: r for r in a_rows}; b = {r["id"]: r for r in b_rows}
    ids = sorted(set(a) & set(b)); n = len(ids)
    d = [b[i]["correct"] - a[i]["correct"] for i in ids]
    m = sum(d) / n if n else 0.0
    se = (sum((x - m) ** 2 for x in d) / (n - 1) / n) ** 0.5 if n > 1 else 0.0
    both = [i for i in ids if a[i]["correct"] and b[i]["correct"]]
    dt = [b[i]["tokens"] - a[i]["tokens"] for i in both]
    return {"n": n, "acc_diff": round(100 * m, 2), "acc_diff_se": round(100 * se, 2), "z": round(m / se, 2) if se else 0.0,
            "wrong_to_right": sum(x > 0 for x in d), "right_to_wrong": sum(x < 0 for x in d),
            "both_right": len(both), "tokens_diff_both_right": round(sum(dt) / len(dt), 1) if dt else None}


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["build-practice"]:
        its = build_practice(); print(len(its), "practice items ->", PRACTICE_FILE)
