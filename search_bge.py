import argparse, glob, json, os
import numpy as np, torch
from sentence_transformers import SentenceTransformer

BASE = "/vol/csedu-nobackup/course/I00041_informationretrieval/users/amiraalkhatib"
p = argparse.ArgumentParser()
p.add_argument("--index", default=f"{BASE}/indices/bge_base")
p.add_argument("--queries", default=f"{BASE}/data/wiki2/test_queries_wiki2.jsonl")
p.add_argument("--out", default=f"{BASE}/runs/bge_wiki2_test.trec")
p.add_argument("--k", type=int, default=1000)
args = p.parse_args()

INSTR = "Represent this sentence for searching relevant passages: "
queries = [json.loads(l) for l in open(args.queries)]
qids = [q["id"] for q in queries]
model = SentenceTransformer("BAAI/bge-base-en-v1.5", device="cuda")
model.half()
Q = model.encode([INSTR + q["question"] for q in queries], batch_size=128,
                 normalize_embeddings=True, convert_to_tensor=True).half()

shards = sorted(glob.glob(f"{args.index}/emb_[0-9][0-9][0-9].npy"))
print(f"{len(queries)} queries, {len(shards)} shards", flush=True)

best_s = torch.full((len(qids), args.k), -1e4, device="cuda")
best_i = torch.full((len(qids), args.k), -1, dtype=torch.long, device="cuda")
all_ids, offset = [], 0
for path in shards:
    ids = open(path.replace("emb_", "ids_").replace(".npy", ".txt")).read().split("\n")
    E = torch.from_numpy(np.load(path)).cuda()
    S = (Q @ E.T).float()
    s, i = S.topk(min(args.k, S.shape[1]), dim=1)
    cat_s = torch.cat([best_s, s], 1)
    cat_i = torch.cat([best_i, i + offset], 1)
    best_s, pos = cat_s.topk(args.k, dim=1)
    best_i = cat_i.gather(1, pos)
    all_ids.extend(ids)
    offset += len(ids)
    del E, S
    print(f"searched {os.path.basename(path)} ({offset} passages so far)", flush=True)

os.makedirs(os.path.dirname(args.out), exist_ok=True)
best_s, best_i = best_s.cpu().numpy(), best_i.cpu().numpy()
with open(args.out, "w") as f:
    for qi, qid in enumerate(qids):
        for r in range(args.k):
            if best_i[qi, r] < 0:
                break
            f.write(f"{qid} Q0 {all_ids[best_i[qi, r]]} {r+1} {best_s[qi, r]:.4f} bge\n")
print("wrote", args.out, flush=True)
