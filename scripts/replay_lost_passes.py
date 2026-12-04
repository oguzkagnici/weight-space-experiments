"""D87: re-run an editor's finished ORIGINAL-model passes after a container loss (outputs in work/ are gitignored).

Builds the same job as wsp.fwd.submit from the logged request, with the same pass number and out_dir, but without a
state_file, so the server does not charge the editor's budget. "both" generate passes are replayed as "original" only
(the edited weights at that time are not recoverable). The engines are deterministic, so the outputs are reproduced.
  python scripts/replay_lost_passes.py <gen> <editor> [--priority 4]
"""
import json, os, sys, time
sys.path.insert(0, "/home/user/weight-space-experiments")
from wsp.config import ROOT
from wsp import data

g, ed = int(sys.argv[1]), sys.argv[2]
prio = int(sys.argv[sys.argv.index("--priority") + 1]) if "--priority" in sys.argv else 4
edir = os.path.join(ROOT, "runs", f"gen_{g:03d}", "editors", ed)
meta = json.load(open(os.path.join(edir, "meta.json")))
st = json.load(open(os.path.join(edir, "state.json")))
done = {p["id"] for p in st.get("passes", [])}
QUEUE = os.path.join(ROOT, "queue")
for line in open(os.path.join(edir, "requests.jsonl")):
    r = json.loads(line); req = r["request"]; k = r["k"]
    if r["id"] not in done or req.get("model") not in ("original", "both"):
        continue
    if req.get("type") == "generate" and req.get("model") == "both":
        req = dict(req, model="original")
    jid = f"{meta['gen_name']}_{ed}_replay_p{k:02d}"
    job = {"id": jid, "k": k, "type": req["type"], "model": "original", "priority": prio, "created": time.time(),
           "editor": ed, "gen": meta["gen"], "parent_weights": meta["parent_weights"],
           "out_dir": os.path.join(edir, "work", f"fwd_{k:02d}"), "request": req, "replay_of": r["id"]}
    if req["type"] == "generate":
        job.update(questions=list(req["questions"]), n=1, cap=int(req.get("cap", 8192)), set="reason")
    elif req["type"] == "read":
        if "texts" in req:
            texts = list(req["texts"])
        else:
            from transformers import AutoTokenizer
            from wsp.config import MODEL_DIR
            tk = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True); Q = data.questions()
            suf = req.get("suffixes") or [""] * len(req["questions"])
            texts = [data.render(Q[q], tk) + s for q, s in zip(req["questions"], suf)]
        job["texts_resolved"] = texts; job["return"] = req.get("return", {})
    else:
        print("skip", r["id"], req["type"]); continue
    p = os.path.join(QUEUE, "pending", jid + ".json")
    json.dump(job, open(p + ".tmp", "w")); os.replace(p + ".tmp", p)
    print("queued", jid, req["type"], req.get("set", ""), "replay of", r["id"])
