"""Generalisation benchmarks beyond MMLU-Pro / GPQA (D62).

  python -m wsp.bench prep  <bench>                       build runs/bench/<bench>/items.jsonl (fixed subsample)
  python -m wsp.bench queue <bench> <base|champion|name> [--cap 8192] [--priority 2]
  python -m wsp.bench grade <bench> [--who base,champion]  score both runs, paired comparison

Generation is the thinking-mode protocol of D30/D40 (det1 llama.cpp, Q8_0, temperature 0.6 / top-p 0.95 / top-k 20, a
fixed seed per item shared by every model), run as queue job type "bench". Scoring is offline, with each benchmark's
own checker. A trace cut at the cap scores 0 (no answer), as everywhere else in this project.
"""
import argparse, json, math, os, random, re, sys, time

from .config import ROOT, QUEUE

BDIR = os.path.join(ROOT, "runs", "bench")
LET = "ABCDEFGHIJ"
MC_INSTR = 'Think step by step, then finish with "The answer is (X)" where X is the letter of the correct option.'
NUM_INSTR = 'Think step by step, then finish with "The answer is N" where N is the final number.'
BOX_INSTR = "Think step by step, then put your final answer within \\boxed{}."
IFEVAL_SRC = "/home/user/bench_src/gr"          # google-research checkout with instruction_following_eval/
IFBENCH_SRC = "/home/user/bench_src/ifbench"    # allenai/IFBench checkout (commit 4889186), D78

# bench -> (description, sample size or None for all)
BENCHES = {
    "ifeval": ("IFEval, all 541 prompts; official Google checker, strict and loose", None),
    "gsm8k": ("GSM8K test, 250 sampled; last 'answer is N' (else last number) vs gold", 250),
    "medqa": ("MedQA-USMLE 4-option test, 256 sampled; same MC protocol as MMLU-Pro", 256),
    "math500": ("MATH-500, 200 sampled; last \\boxed{} vs gold with math-verify", 200),
    # H62a: the same 250 GSM8K questions with the \\boxed{} instruction instead of "The answer is N"
    "gsm8k_boxed": ("GSM8K, same 250 as gsm8k, \\boxed{} instruction; math-verify vs gold (H62a)", 250),
    # D78: from the GLM-5.4 loop ablation (GPQA-Diamond runs through `ga heldout --set gpqa --cap 8192`)
    "aime25": ("AIME 2025, all 30 problems (math-ai/aime25); last \\boxed{} vs integer gold with math-verify", None),
    "ifbench": ("IFBench test, all 300 prompts; official AllenAI checker, strict and loose", None),
    # D80: reasoning suite (knowledge-light, multi-hop), after the Inkling 2 Mini post
    "graphwalks": ("GraphWalks (openai/graphwalks), 80 bfs + 80 parents with prompts <= 9,000 tokens; official set F1", 160),
    "mrcr8": ("OpenAI MRCR 8-needle, shortest prompts (<= 28,000 tokens); non-thinking; SequenceMatcher with hash check", None),
    "nhop": ("synthetic lookup chains (30 people, one 'mentor' each), 2-16 hops, 30 per hop; thinking; exact name", None),
    # nhop_direct (free answer, thinking off) was dropped after its base run: the model writes reasoning into the
    # 16-token answer instead of a name (2.8%), which measures format, not reasoning. nhopmc replaces it.
    "nhopmc": ("synthetic lookup chains (16 people), 1-8 hops, 40 per hop, 10 options; direct answer (letter "
               "distribution after 'The answer is (', the MMLU-Pro screen protocol, PyTorch engine)", None),
    # D81: confirmation set for the 2-hop loop effect seen on nhopmc (found after looking, so it needs fresh items)
    "nhop2c": ("fresh 2-hop lookup chains, same generator as nhopmc (items 100-259, unseen); direct answer", None),
    "knk": ("Knights and Knaves (K-and-K) test, 40 each of 3/5/7 people; thinking; every role right", None),
}

MC_BENCHES = ("nhopmc", "nhop2c")

# D80: generation settings per benchmark (cap, prompt room, slots); long prompts get fewer slots (KV memory)
RUN = {"graphwalks": (8192, 10240, 16), "mrcr8": (2048, 28672, 8), "nhop": (8192, 1024, 16),
       "knk": (8192, 1024, 16)}
DL = "/home/user/data_dl"   # downloaded parquet/jsonl files (graphwalks, mrcr, knk), outside the repo
NAME_ON = ["b", "d", "f", "g", "k", "l", "m", "n", "p", "r", "s", "t", "v", "z", "br", "dr", "gr", "kl", "st", "tr"]
NAME_V = ["a", "e", "i", "o", "u", "ai", "ou"]
NAME_CODA = ["", "n", "r", "l", "s", "m", "th", "x"]


def _names(rng, k):
    """k distinct made-up names (two or three syllables), so no fact can be recalled from pretraining."""
    out = set()
    while len(out) < k:
        n = "".join(rng.choice(NAME_ON) + rng.choice(NAME_V) for _ in range(rng.choice([2, 2, 3]))) + rng.choice(NAME_CODA)
        out.add(n.capitalize())
    return sorted(out)


def nhopmc_question(i, hops, n_people=16, tag="nhopmc"):
    """MC form of a lookup chain for the direct-answer engine. Distractors put the chain's own people first (the
    intermediate hops, the hop after the answer, the start), then random others: the tempting wrong answers."""
    rng = random.Random(f"nhopmc:{hops}:{i}")
    people = _names(rng, n_people)
    mentor = {p: rng.choice([q for q in people if q != p]) for p in people}
    start = rng.choice(people)
    chain = [start]
    for _ in range(hops + 1):
        chain.append(mentor[chain[-1]])
    gold = chain[hops]
    opts = [gold]
    for c in chain[1:hops] + [chain[hops + 1], start] + rng.sample(people, len(people)):
        if c not in opts and len(opts) < 10:
            opts.append(c)
    rng.shuffle(opts)
    facts = [f"{p}'s mentor is {mentor[p]}." for p in people]
    rng.shuffle(facts)
    q = ("Here are some facts about a group of people. Each person has exactly one mentor.\n\n" + "\n".join(facts)
         + f"\n\nWho is {('the mentor of ' * hops).strip()} {start}?")
    return {"id": f"{tag}_{hops}_{i:03d}", "category": f"nhop:{hops}", "src": "synthetic", "question": q,
            "options": opts, "answer": "ABCDEFGHIJ"[opts.index(gold)], "answer_index": opts.index(gold)}


def nhop_item(tag, i, n_people, hops, direct):
    """One lookup-chain question: every person has exactly one mentor (a random other person); ask for the h-th mentor."""
    rng = random.Random(f"{tag}:{i}")
    people = _names(rng, n_people)
    mentor = {p: rng.choice([q for q in people if q != p]) for p in people}
    start = rng.choice(people)
    x = start
    for _ in range(hops):
        x = mentor[x]
    facts = [f"{p}'s mentor is {mentor[p]}." for p in people]
    rng.shuffle(facts)
    chain = "the mentor of " * hops
    q = f"Who is {chain.strip()} {start}?"
    head = "Here are some facts about a group of people. Each person has exactly one mentor.\n\n" + "\n".join(facts) + "\n\n"
    if direct:
        content = head + q + "\nReply with the name only."
    else:
        content = head + q + '\n\nThink step by step, then finish with "The answer is NAME".'
    return {"id": f"{tag}:{hops}:{i}", "messages": [{"role": "user", "content": content}], "think": not direct,
            "meta": {"gold": x, "hops": hops, "people": people}}


def _token():
    p = "/home/user/.hf_token"
    return open(p).read().strip() if os.path.exists(p) else None


def _sample(rows, n, bench):
    idx = list(range(len(rows)))
    if n and n < len(rows):
        idx = sorted(random.Random(f"bench:{bench}").sample(idx, n))
    return [(i, rows[i]) for i in idx]


def prep(bench):
    from datasets import load_dataset
    tok = _token(); n = BENCHES[bench][1]; items = []
    if bench == "ifeval":
        d = load_dataset("google/IFEval", split="train", token=tok)
        for i, r in _sample(d, n, bench):
            items.append({"id": f"ifeval:{r['key']}", "messages": [{"role": "user", "content": r["prompt"]}],
                          "meta": {"key": r["key"], "instruction_id_list": r["instruction_id_list"],
                                   "kwargs": [{k: v for k, v in kw.items() if v is not None} for kw in r["kwargs"]]}})
    elif bench == "gsm8k":
        d = load_dataset("openai/gsm8k", "main", split="test", token=tok)
        for i, r in _sample(d, n, bench):
            gold = r["answer"].split("####")[-1].strip().replace(",", "")
            items.append({"id": f"gsm8k:{i}", "messages": [{"role": "user", "content": f"{r['question']}\n\n{NUM_INSTR}"}],
                          "meta": {"gold": gold}})
    elif bench == "gsm8k_boxed":
        d = load_dataset("openai/gsm8k", "main", split="test", token=tok)
        for i, r in _sample(d, n, "gsm8k"):                       # same sample as gsm8k
            gold = r["answer"].split("####")[-1].strip().replace(",", "")
            items.append({"id": f"gsm8k:{i}", "messages": [{"role": "user", "content": f"{r['question']}\n\n{BOX_INSTR}"}],
                          "meta": {"gold": gold}})
    elif bench == "medqa":
        d = load_dataset("GBaker/MedQA-USMLE-4-options", split="test", token=tok)
        for i, r in _sample(d, n, bench):
            opts = "\n".join(f"({k}) {v}" for k, v in sorted(r["options"].items()))
            items.append({"id": f"medqa:{i}", "messages": [{"role": "user", "content": f"{r['question']}\n\n{opts}\n\n{MC_INSTR}"}],
                          "meta": {"gold": r["answer_idx"], "step": r["meta_info"]}})
    elif bench == "math500":
        d = load_dataset("HuggingFaceH4/MATH-500", split="test", token=tok)
        for i, r in _sample(d, n, bench):
            items.append({"id": f"math500:{r['unique_id']}", "messages": [{"role": "user", "content": f"{r['problem']}\n\n{BOX_INSTR}"}],
                          "meta": {"gold": r["answer"], "subject": r["subject"], "level": r["level"]}})
    elif bench == "aime25":
        for r in map(json.loads, open(os.path.join(ROOT, "data", "aime25.jsonl"))):
            items.append({"id": r["id"], "messages": [{"role": "user", "content": f"{r['problem']}\n\n{BOX_INSTR}"}],
                          "meta": {"gold": r["answer"]}})
    elif bench == "ifbench":
        for r in map(json.loads, open(os.path.join(IFBENCH_SRC, "data", "IFBench_test.jsonl"))):
            items.append({"id": f"ifbench:{r['key']}", "messages": [{"role": "user", "content": r["prompt"]}],
                          "meta": {"key": r["key"], "instruction_id_list": r["instruction_id_list"], "kwargs": r["kwargs"]}})
    elif bench == "graphwalks":
        import pandas as pd
        from transformers import AutoTokenizer
        tk = AutoTokenizer.from_pretrained("/home/user/models/LFM3-1.7B")
        g = pd.read_parquet(os.path.join(DL, "graphwalks", "graphwalks_128k_and_shorter.parquet"))
        g = g[g.prompt_chars < 20000].reset_index()
        g["ntok"] = [len(tk(x).input_ids) for x in g.prompt]
        g = g[g.ntok <= 9000]
        for typ in ("bfs", "parents"):
            sub = g[g.problem_type == typ].sort_values("index")
            rows = [r for _, r in sub.iterrows()]
            for _, r in _sample(rows, 80, f"graphwalks:{typ}"):
                items.append({"id": f"graphwalks:{r['index']}", "messages": [{"role": "user", "content": r.prompt}],
                              "meta": {"gold": list(r.answer_nodes), "type": typ, "ntok": int(r.ntok)}})
    elif bench == "mrcr8":
        import pandas as pd
        from transformers import AutoTokenizer
        tk = AutoTokenizer.from_pretrained("/home/user/models/LFM3-1.7B")
        m = pd.read_parquet(os.path.join(DL, "mrcr", "8needle", "8needle_0.parquet"))
        m = m[m.n_chars < 128000].reset_index()
        for _, r in m.iterrows():
            msgs = json.loads(r.prompt)
            ntok = sum(len(tk(x["content"]).input_ids) + 4 for x in msgs)
            if ntok <= 28000:
                items.append({"id": f"mrcr8:{r['index']}", "messages": msgs, "think": False,
                              "meta": {"gold": r.answer, "hash": r.random_string_to_prepend, "ntok": ntok,
                                       "desired_msg_index": int(r.desired_msg_index), "total_messages": int(r.total_messages)}})
    elif bench == "nhop":
        for h in (2, 4, 8, 12, 16):
            for i in range(30):
                items.append(nhop_item("nhop", i, 30, h, direct=False))
    elif bench in MC_BENCHES:
        from .data import REASON_FILE
        if bench == "nhopmc":
            qs = [nhopmc_question(i, h) for h in range(1, 9) for i in range(40)]
        else:
            qs = [nhopmc_question(i, 2, tag=bench) for i in range(100, 260)]
        keep = [l for l in open(REASON_FILE)] if os.path.exists(REASON_FILE) else []
        keep = [l for l in keep if not json.loads(l)["id"].startswith(bench + "_")]
        with open(REASON_FILE, "w") as f:
            for l in keep: f.write(l)
            for q in qs: f.write(json.dumps(q) + "\n")
        items = [{"id": q["id"], "meta": {"hops": int(q["category"].split(":")[1])}} for q in qs]
    elif bench == "knk":
        for n in (3, 5, 7):
            rows = [json.loads(l) for l in open(os.path.join(DL, "knk", "test", f"people{n}_num100.jsonl"))]
            for i, r in _sample(rows, 40, f"knk:{n}"):
                fmt = "\n".join(f"({k + 1}) {nm} is a knight/knave" for k, nm in enumerate(r["names"]))
                content = (r["quiz"] + "\n\nThink step by step, then finish with your conclusion in exactly this format, "
                           "one line per person, choosing knight or knave:\nCONCLUSION:\n" + fmt)
                items.append({"id": f"knk:{n}:{i}", "messages": [{"role": "user", "content": content}],
                              "meta": {"names": r["names"], "solution": r["solution"], "people": n}})
    else:
        sys.exit(f"unknown bench {bench}")
    os.makedirs(os.path.join(BDIR, bench), exist_ok=True)
    p = os.path.join(BDIR, bench, "items.jsonl")
    with open(p, "w") as f:
        for it in items: f.write(json.dumps(it) + "\n")
    print(f"{bench}: {len(items)} items -> {p}")


def _who(who):
    """base | champion | <champion name> | loop:<config> (D80: champion + runs/loop/configs/<config>/loop.json)."""
    if who.startswith("loop:"):
        champ = json.load(open(os.path.join(ROOT, "runs", "ga_state.json")))["champion"]
        name = who.split(":", 1)[1]
        return f"loop_{name}", [os.path.join(ROOT, "runs", "champions", champ, "weights"),
                                os.path.join(ROOT, "runs", "loop", "configs", name)]
    if who == "champion":
        who = json.load(open(os.path.join(ROOT, "runs", "ga_state.json")))["champion"]
    w = [] if who == "base" else [os.path.join(ROOT, "runs", "champions", who, "weights")]
    return who, w


def out_path(bench, who, cap):
    return os.path.join(BDIR, bench, f"{who}_cap{cap}.jsonl")


def queue(bench, who, cap=None, priority=2, room=None, parallel=None):
    who, weights = _who(who)
    dc, dr, dp = RUN.get(bench, (8192, 1024, 16))
    cap = cap or dc; room = room or dr; parallel = parallel or dp
    items_file = os.path.join(BDIR, bench, "items.jsonl")
    if not os.path.exists(items_file):
        prep(bench)
    if bench in MC_BENCHES:   # direct-answer engine job (type "eval"), like the MMLU-Pro screen
        from .ga import enqueue_eval
        out = os.path.join(BDIR, bench, f"{who}_direct.jsonl")
        if os.path.exists(out):
            print("exists:", out); return
        ids = [json.loads(l)["id"] for l in open(items_file)]
        enqueue_eval(f"bench_{bench}_{who}", weights, ids, out, priority); print("queued", f"bench_{bench}_{who}")
        return
    out = out_path(bench, who, cap)
    if os.path.exists(out):
        print("exists:", out); return
    jid = f"bench_{bench}_{who}_cap{cap}"
    job = {"id": jid, "type": "bench", "bench": bench, "priority": priority, "created": time.time(),
           "weights": weights, "items_file": items_file, "cap": cap, "room": room, "parallel": parallel, "out": out}
    p = os.path.join(QUEUE, "pending", jid + ".json")
    json.dump(job, open(p + ".tmp", "w")); os.replace(p + ".tmp", p)
    print("queued", jid)


# ---------------------------------------------------------------- scoring
def _num(s):
    try:
        return float(s.replace(",", "").rstrip("."))
    except ValueError:
        return None


def score_gsm8k(row, meta):
    c = row["content"]
    m = re.findall(r"answer is[:\s]*\**\s*\$?\\?\(?\s*(-?[\d,]*\.?\d+)", c)
    pred = m[-1] if m else (re.findall(r"-?[\d,]*\.?\d+", c) or [None])[-1]
    v = _num(pred) if pred else None
    return {"pred": pred, "correct": int(v is not None and abs(v - float(meta["gold"])) < 1e-6)}


def score_mc(row, meta):
    m = re.findall(r"answer is \(?\*?\*?([A-J])\)?", row["content"])
    pred = m[-1] if m else None
    return {"pred": pred, "correct": int(pred == meta["gold"])}


def score_math(row, meta):
    from math_verify import parse, verify
    c = row["content"]
    if "\\boxed" not in c:
        return {"pred": None, "correct": 0}
    try:
        g = parse(f"${meta['gold']}$"); p = parse(c)
        ok = bool(p) and verify(g, p)
    except Exception:
        p, ok = None, False
    return {"pred": str(p[-1]) if p else None, "correct": int(ok)}


def score_ifeval(rows, items):
    os.environ.setdefault("NLTK_DATA", "/home/user/nltk_data")   # punkt_tab fetched by hand (D62)
    sys.path.insert(0, IFEVAL_SRC)
    from instruction_following_eval import evaluation_lib as ev
    from langdetect import DetectorFactory
    out = {}
    for it in items:
        r = rows[it["id"]]; m = it["meta"]
        inp = ev.InputExample(key=int(m["key"]), instruction_id_list=m["instruction_id_list"],
                              prompt=it["messages"][0]["content"], kwargs=m["kwargs"])
        resp = "" if r["cut"] else r["content"].strip()
        p2r = {inp.prompt: resp}
        # The official checker draws random letters (letter_frequency with a non-letter target such as '#') and
        # langdetect is unseeded: seed both per prompt so grading is reproducible and order-independent (D62).
        random.seed(f"ifeval:{m['key']}"); DetectorFactory.seed = 0
        s = ev.test_instruction_following_strict(inp, p2r)
        random.seed(f"ifeval:{m['key']}"); DetectorFactory.seed = 0
        l = ev.test_instruction_following_loose(inp, p2r)
        out[it["id"]] = {"correct": int(s.follow_all_instructions), "loose": int(l.follow_all_instructions),
                         "inst_strict": s.follow_instruction_list, "inst_loose": l.follow_instruction_list}
    return out


def score_ifbench(rows, items):
    """D78: AllenAI's checker (its own evaluation_lib); seeded per prompt like IFEval."""
    os.environ.setdefault("NLTK_DATA", "/home/user/nltk_data")   # punkt_tab, stopwords, tagger fetched by hand
    sys.path.insert(0, IFBENCH_SRC)
    import evaluation_lib as ev
    from langdetect import DetectorFactory
    out = {}
    for it in items:
        r = rows[it["id"]]; m = it["meta"]
        kw = lambda: [{k: v for k, v in d.items() if v is not None} for d in m["kwargs"]]
        inp = ev.InputExample(key=m["key"], instruction_id_list=m["instruction_id_list"],
                              prompt=it["messages"][0]["content"], kwargs=kw())
        resp = "" if r["cut"] else r["content"].strip()
        random.seed(f"ifbench:{m['key']}"); DetectorFactory.seed = 0
        s = ev.test_instruction_following_strict(inp, {inp.prompt: resp})
        inp.kwargs = kw()
        random.seed(f"ifbench:{m['key']}"); DetectorFactory.seed = 0
        l = ev.test_instruction_following_loose(inp, {inp.prompt: resp})
        out[it["id"]] = {"correct": int(s.follow_all_instructions), "loose": int(l.follow_all_instructions),
                         "inst_strict": s.follow_instruction_list, "inst_loose": l.follow_instruction_list}
    return out


def score_graphwalks(row, meta):
    """Official GraphWalks extraction (last line of the response must hold 'Final Answer: [...]') and set F1."""
    line = (row["content"] or "").strip().split("\n")[-1]
    truth = set(meta["gold"])
    m = re.search(r"\[.*\]", line) if "Final Answer:" in line else None
    if not m:
        return {"correct": 0, "f1": 0.0, "parsed": 0}
    got = {x.strip() for x in m.group(0).strip("[]").split(",") if x.strip()}
    if not got and not truth:
        return {"correct": 1, "f1": 1.0, "parsed": 1}
    ov = len(got & truth); rec = ov / len(truth) if truth else 0; pre = ov / len(got) if got else 0
    f1 = 2 * rec * pre / (rec + pre) if rec + pre else 0.0
    return {"correct": int(got == truth), "f1": f1, "parsed": 1}


def score_mrcr(row, meta):
    """OpenAI MRCR: 0 unless the reply starts with the hash; else SequenceMatcher ratio of the rest to the gold."""
    from difflib import SequenceMatcher
    resp = re.sub(r"^\s*<think>\s*</think>\s*", "", row["content"] or ""); h = meta["hash"]   # non-thinking replies open with an empty think block (D85)
    if not resp.startswith(h):
        return {"correct": 0, "f1": 0.0, "parsed": 0}
    r = SequenceMatcher(None, resp.removeprefix(h), meta["gold"].removeprefix(h)).ratio()
    return {"correct": int(r >= 0.99), "f1": r, "parsed": 1}


def score_nhop(row, meta):
    txt = (row["content"] or "").strip()
    m = re.findall(r"answer is\W*([A-Z][a-z]+)", txt)
    if m:
        pred = m[-1]
    else:   # direct mode: the reply is the name; take the first known name in it
        found = [w for w in re.findall(r"[A-Z][a-z]+", txt) if w in meta["people"]]
        pred = found[0] if found else None
    return {"correct": int(pred == meta["gold"]), "pred": pred}


def score_knk(row, meta):
    txt = row["content"] or ""
    if "CONCLUSION" in txt.upper():
        txt = txt[txt.upper().rfind("CONCLUSION"):]
    ok = 1; got = []
    for nm, knight in zip(meta["names"], meta["solution"]):
        m = re.findall(rf"\b{re.escape(nm)}\b[^\n]*?\b(knight|knave)", txt, re.I)
        g = m[-1].lower() if m else None
        got.append(g); ok &= int(g == ("knight" if knight else "knave"))
    return {"correct": ok, "pred": got}


def score(bench, rows, items):
    if bench == "ifeval":
        return score_ifeval(rows, items)
    if bench == "ifbench":
        return score_ifbench(rows, items)
    f = {"gsm8k": score_gsm8k, "medqa": score_mc, "math500": score_math, "gsm8k_boxed": score_math,
         "aime25": score_math, "graphwalks": score_graphwalks, "mrcr8": score_mrcr, "nhop": score_nhop,
         "knk": score_knk}[bench]
    res = {}
    for it in items:
        r = rows[it["id"]]
        s = f(r, it["meta"])
        if r["cut"]:
            s["correct"] = 0
        res[it["id"]] = s
    return res


def _paired(a, b, key="correct"):
    ids = sorted(set(a) & set(b)); n = len(ids)
    d = [b[i][key] - a[i][key] for i in ids]; m = sum(d) / n
    se = math.sqrt(sum((x - m) ** 2 for x in d) / (n - 1) / n) if n > 1 else float("nan")
    return {"n": n, "diff": round(100 * m, 2), "se": round(100 * se, 2), "z": round(m / se, 2) if se else None,
            "plus": sum(x > 0 for x in d), "minus": sum(x < 0 for x in d)}


def grade_mc(bench, whos):
    """nhopmc: accuracy (argmax letter) and mean log P(gold letter), per hop count; later subjects paired with the first."""
    items = [json.loads(l) for l in open(os.path.join(BDIR, bench, "items.jsonl"))]
    hop = {it["id"]: it["meta"]["hops"] for it in items}
    res = {}
    for w in whos:
        name, _ = _who(w); p = os.path.join(BDIR, bench, f"{name}_direct.jsonl")
        if not os.path.exists(p):
            print(f"{w}: not run yet ({p})"); continue
        rows = {r["id"]: r for r in map(json.loads, open(p))}
        n = len(rows); acc = sum(r["correct"] for r in rows.values()) / n
        by = {}
        for i, r in rows.items():
            by.setdefault(hop[i], []).append(r["correct"])
        summ = {"n": n, "acc": round(100 * acc, 2), "se": round(100 * math.sqrt(acc * (1 - acc) / n), 2),
                "logp_gold": round(sum(r["logp_correct"] for r in rows.values()) / n, 3),
                "letter_mass": round(sum(r["letter_mass"] for r in rows.values()) / n, 3),
                "by_hops": {str(k): round(100 * sum(v) / len(v), 1) for k, v in sorted(by.items())}}
        res[w] = (summ, rows); print(f"{w} ({name}): {json.dumps(summ)}")
    names = list(res)
    for w in names[1:]:
        a, b = res[names[0]][1], res[w][1]
        print(f"{w} vs {names[0]} (paired): acc", json.dumps(_paired(a, b)), "logp", json.dumps(_paired(a, b, "logp_correct")))
    return res


def grade(bench, whos=("base", "champion"), cap=8192, write=True):
    if bench in MC_BENCHES:
        return grade_mc(bench, whos)
    items = [json.loads(l) for l in open(os.path.join(BDIR, bench, "items.jsonl"))]
    res = {}
    for w in whos:
        name, _ = _who(w); p = out_path(bench, name, cap)
        if not os.path.exists(p):
            print(f"{w}: not run yet ({p})"); continue
        rows = {r["id"]: r for r in map(json.loads, open(p))}
        sc = score(bench, rows, items)
        n = len(items); acc = sum(s["correct"] for s in sc.values()) / n
        summ = {"n": n, "acc": round(100 * acc, 2), "se": round(100 * math.sqrt(acc * (1 - acc) / n), 2),
                "cut": round(100 * sum(rows[i]["cut"] for i in rows) / n, 1),
                "mean_tokens": round(sum(rows[i]["tokens"] for i in rows) / n)}
        if bench in ("ifeval", "ifbench"):
            summ["prompt_loose"] = round(100 * sum(s["loose"] for s in sc.values()) / n, 2)
            inst = [x for s in sc.values() for x in s["inst_strict"]]; il = [x for s in sc.values() for x in s["inst_loose"]]
            summ["inst_strict"] = round(100 * sum(inst) / len(inst), 2); summ["inst_loose"] = round(100 * sum(il) / len(il), 2)
        if bench in ("graphwalks", "mrcr8"):
            summ["mean_score"] = round(100 * sum(s["f1"] for s in sc.values()) / n, 2)
        if bench in ("nhop", "knk", "graphwalks"):
            key = {"nhop": "hops", "knk": "people", "graphwalks": "type"}[bench]
            by = {}
            for it in items:
                by.setdefault(it["meta"][key], []).append(sc[it["id"]]["correct"])
            summ["by_" + key] = {str(k): round(100 * sum(v) / len(v), 1) for k, v in sorted(by.items())}
        for i in sc:
            sc[i]["cut"] = rows[i]["cut"]; sc[i]["tokens"] = rows[i]["tokens"]
        res[w] = (summ, sc)
        print(f"{w} ({name}): {json.dumps(summ)}")
    if "base" in res and "champion" in res:
        pr = _paired(res["base"][1], res["champion"][1])
        print("champion vs base (paired):", json.dumps(pr))
        if bench in ("ifeval", "ifbench"):
            print("  loose:", json.dumps(_paired(res["base"][1], res["champion"][1], "loose")))
        if bench in ("graphwalks", "mrcr8"):
            print("  score (F1 / ratio):", json.dumps(_paired(res["base"][1], res["champion"][1], "f1")))
        if write:
            json.dump({"bench": bench, "cap": cap, "summary": {w: v[0] for w, v in res.items()}, "paired": pr,
                       "scores": {w: v[1] for w, v in res.items()}},
                      open(os.path.join(BDIR, bench, f"graded_cap{cap}.json"), "w"), indent=1)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prep", "queue", "grade"]); ap.add_argument("bench", choices=list(BENCHES))
    ap.add_argument("who", nargs="?", default="base,champion"); ap.add_argument("--cap", type=int, default=None)
    ap.add_argument("--priority", type=int, default=2); ap.add_argument("--room", type=int, default=None)
    ap.add_argument("--parallel", type=int, default=None)
    a = ap.parse_args()
    if a.cmd == "prep":
        prep(a.bench)
    elif a.cmd == "queue":
        for w in a.who.split(","):
            queue(a.bench, w, a.cap, a.priority, a.room, a.parallel)
    else:
        grade(a.bench, a.who.split(","), a.cap or RUN.get(a.bench, (8192,))[0])
