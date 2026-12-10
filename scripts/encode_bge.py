import argparse, json, os, time
import numpy as np
from sentence_transformers import SentenceTransformer

CORPUS = "/vol/csedu-nobackup/course/I00041_informationretrieval/shared/trqa/data/shared/corpus_wikipedia_en-20251001_rewritten_partial.jsonl"

p = argparse.ArgumentParser()
p.add_argument("--out", default="/vol/csedu-nobackup/course/I00041_informationretrieval/users/amiraalkhatib/indices/bge_base")
p.add_argument("--limit", type=int, default=0)          # 0 = whole corpus
p.add_argument("--shard_size", type=int, default=500_000)
p.add_argument("--batch_size", type=int, default=256)
args = p.parse_args()

os.makedirs(args.out, exist_ok=True)
model = SentenceTransformer("BAAI/bge-base-en-v1.5", device="cuda")
model.half()                      # fp16: faster, half the GPU memory
model.max_seq_length = 256        # passages are 20-100 words, so 256 tokens is enough

def encode_shard(i, ids, texts):
    emb_path = f"{args.out}/emb_{i:03d}.npy"
    if os.path.exists(emb_path):
        print(f"shard {i} already done, skipping", flush=True)
        return
    t = time.time()
    emb = model.encode(texts, batch_size=args.batch_size, normalize_embeddings=True,
                       convert_to_numpy=True, show_progress_bar=False).astype(np.float16)
    with open(f"{args.out}/ids_{i:03d}.txt", "w") as f:
        f.write("\n".join(ids))
    np.save(f"{args.out}/emb_{i:03d}.tmp.npy", emb)
    os.replace(f"{args.out}/emb_{i:03d}.tmp.npy", emb_path)   # only "done" once fully written
    sec = time.time() - t
    print(f"shard {i}: {len(ids)} passages in {sec/60:.1f} min ({len(ids)/sec:.0f} passages/s)", flush=True)

start = time.time()
ids, texts, shard, n = [], [], 0, 0
with open(CORPUS) as f:
    for line in f:
        d = json.loads(line)
        ids.append(d["id"])
        texts.append(f'{d["title"]}. {d["contents"]}')
        n += 1
        if len(ids) == args.shard_size:
            encode_shard(shard, ids, texts)
            shard += 1
            ids, texts = [], []
        if args.limit and n >= args.limit:
            break
if ids:
    encode_shard(shard, ids, texts)
print(f"DONE: {n} passages in {(time.time()-start)/60:.1f} min", flush=True)
