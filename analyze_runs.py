import argparse, json
from collections import defaultdict

BASE = "/vol/csedu-nobackup/course/I00041_informationretrieval/users/amiraalkhatib"
p = argparse.ArgumentParser()
p.add_argument("runs", nargs="+")
p.add_argument("--qrels", default=f"{BASE}/data/wiki2/test_qrels_wiki2.jsonl")
p.add_argument("--subset", default="")
args = p.parse_args()

rel = defaultdict(set)
for l in open(args.qrels):
    r = json.loads(l)
    if int(r["relevance"]) > 0:
        rel[r["query_id"]].add(r["doc_id"])
keep = set(open(args.subset).read().split()) if args.subset else None

print(f"{'run':38} {'n':>4} {'searches':>9} {'forced%':>8} {'repeat%':>8} {'novelty%':>9} {'recall%':>8}")
for path in args.runs:
    rows = [json.loads(l) for l in open(path)]
    if keep:
        rows = [r for r in rows if r["id"] in keep]
    searches, forced, repeats, total_q, novel, total_docs, recalls = 0, 0, 0, 0, 0, 0, []
    for r in rows:
        seen_q, seen_d = set(), set()
        for s in r["steps"]:
            if s.get("action") != "search":
                continue
            qn = " ".join(s["query"].lower().split())
            repeats += qn in seen_q
            seen_q.add(qn)
            total_q += 1
            for d in s["docs"]:
                novel += d not in seen_d
                total_docs += 1
                seen_d.add(d)
        searches += r["nsearch"]
        forced += bool(r.get("forced"))
        if rel[r["id"]]:
            recalls.append(len(seen_d & rel[r["id"]]) / len(rel[r["id"]]))
    n = len(rows)
    print(f"{path.split('/')[-1]:38} {n:>4} {searches/n:>9.2f} {100*forced/n:>8.1f} "
          f"{100*repeats/max(total_q,1):>8.1f} {100*novel/max(total_docs,1):>9.1f} "
          f"{100*sum(recalls)/max(len(recalls),1):>8.2f}")
