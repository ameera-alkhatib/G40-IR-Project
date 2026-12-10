import argparse, json

p = argparse.ArgumentParser()
p.add_argument("runs", nargs="+")
p.add_argument("--subset", default="data/wiki2/subset300.txt")
p.add_argument("--qrels", default="data/wiki2/test_qrels_wiki2.jsonl")
args = p.parse_args()

def doc_id(d):
    if isinstance(d, dict): return str(d.get("id"))
    if isinstance(d, (list, tuple)): return str(d[0])
    return str(d)

def mean(xs):
    return sum(xs) / len(xs) if xs else 0.0

keep = set(open(args.subset).read().split())
qrels = {}
for line in open(args.qrels):
    r = json.loads(line)
    if int(r["relevance"]) > 0:
        qrels.setdefault(r["query_id"], set()).add(str(r["doc_id"]))

def entities(memory):
    names, inside = [], False
    for line in memory.splitlines():
        t = line.strip()
        low = t.lower()
        if low.startswith("entities found"):
            inside = True
            continue
        if low.startswith("still missing"):
            break
        if inside and t.startswith("-") and ":" in t:
            name = t[1:].split(":")[0].strip().lower()
            if name and name not in ("none", "none yet"):
                names.append(name)
    return names

print(f"{'run':24s} {'step R@5':>9s} {'step P@5':>9s} {'pooled P':>9s} | {'mem ents':>8s} {'gold ents':>9s} {'dropped q%':>10s} {'drops/q':>7s}")
for path in args.runs:
    rows = {}
    for line in open(path):
        r = json.loads(line)
        if r["id"] in keep: rows[r["id"]] = r
    step_r, step_p, pooled_p = [], [], []
    mem_n, gold_n, drop_q, drops = [], [], [], []
    for qid, r in rows.items():
        rel = qrels.get(qid)
        if not rel: continue
        sr, sp, seen = [], [], set()
        prev, nd, last = None, 0, None
        for s in r.get("steps", []):
            docs = [doc_id(d) for d in s.get("docs") or []]
            if docs:
                hit = len(set(docs) & rel)
                sr.append(100 * hit / len(rel))
                sp.append(100 * hit / len(docs))
                seen.update(docs)
            m = s.get("memory")
            if m:
                cur = set(entities(m))
                if prev is not None: nd += len(prev - cur)
                prev, last = cur, cur
        if sr:
            step_r.append(mean(sr))
            step_p.append(mean(sp))
            pooled_p.append(100 * len(seen & rel) / len(seen))
        if last is not None:
            mem_n.append(len(last))
            gold_n.append(len(rel))
            drop_q.append(100 * (nd > 0))
            drops.append(nd)
    name = path.split("/")[-1]
    if mem_n:
        tail = f"{mean(mem_n):8.1f} {mean(gold_n):9.1f} {mean(drop_q):10.1f} {mean(drops):7.2f}"
    else:
        tail = f"{'-':>8s} {'-':>9s} {'-':>10s} {'-':>7s}"
    print(f"{name:24s} {mean(step_r):9.2f} {mean(step_p):9.2f} {mean(pooled_p):9.2f} | {tail}")
