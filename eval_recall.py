import argparse, glob, json
from collections import defaultdict

BASE = "/vol/csedu-nobackup/course/I00041_informationretrieval/users/amiraalkhatib"
p = argparse.ArgumentParser()
p.add_argument("--run", default=f"{BASE}/runs/bge_wiki2_test.trec")
p.add_argument("--qrels", default=f"{BASE}/data/wiki2/test_qrels_wiki2.jsonl")
p.add_argument("--index", default=f"{BASE}/indices/bge_base")
args = p.parse_args()

rel = defaultdict(set)
for l in open(args.qrels):
    r = json.loads(l)
    if int(r["relevance"]) > 0:
        rel[r["query_id"]].add(r["doc_id"])

run = defaultdict(list)
for l in open(args.run):
    qid, q0, did, rank, score, tag = l.split()
    run[qid].append(did)

print(f"queries with qrels: {len(rel)}, queries in run: {len(run)}")
for k in [3, 10, 100, 1000]:
    vals = [len(set(run[q][:k]) & rel[q]) / len(rel[q]) for q in rel]
    print(f"Recall@{k}: {100 * sum(vals) / len(vals):.2f}")

ids = set()
for f in glob.glob(f"{args.index}/ids_*.txt"):
    ids.update(open(f).read().split("\n"))
allrel = set().union(*rel.values())
print(f"relevant passages present in index: {len(allrel & ids)} / {len(allrel)}")
