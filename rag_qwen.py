import argparse, json, os, time, torch
from collections import defaultdict
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, DynamicCache

BASE = "/vol/csedu-nobackup/course/I00041_informationretrieval/users/amiraalkhatib"
CORPUS = "/vol/csedu-nobackup/course/I00041_informationretrieval/shared/trqa/data/shared/corpus_wikipedia_en-20251001_rewritten_partial.jsonl"
p = argparse.ArgumentParser()
p.add_argument("--run", default=f"{BASE}/runs/bge_wiki2_test.trec")
p.add_argument("--queries", default=f"{BASE}/data/wiki2/test_queries_wiki2.jsonl")
p.add_argument("--out", default=f"{BASE}/runs/rag_qwen_top10.jsonl")
p.add_argument("--k", type=int, default=10)
p.add_argument("--maxwords", type=int, default=120)
p.add_argument("--chunk", type=int, default=1024)
p.add_argument("--limit", type=int, default=0)
args = p.parse_args()

queries = [json.loads(l) for l in open(args.queries)]
if args.limit:
    queries = queries[:args.limit]
wanted = {q["id"] for q in queries}

top = defaultdict(list)
for l in open(args.run):
    qid, q0, did, rank, score, tag = l.split()
    if qid in wanted and len(top[qid]) < args.k:
        top[qid].append(did)
needed = {d for docs in top.values() for d in docs}

t = time.time()
passages = {}
with open(CORPUS) as f:
    for l in f:
        d = json.loads(l)
        if d["id"] in needed:
            words = d["contents"].split()[:args.maxwords]
            passages[d["id"]] = d["title"] + ": " + " ".join(words)
print(f"loaded {len(passages)} passages in {time.time()-t:.0f}s", flush=True)

done = set()
if os.path.exists(args.out):
    done = {json.loads(l)["id"] for l in open(args.out)}

bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                         bnb_4bit_compute_dtype=torch.float16)
MODEL = "Qwen/Qwen2.5-7B-Instruct"
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, quantization_config=bnb, device_map="cuda",
                                             attn_implementation="sdpa")
print("model loaded", flush=True)

SYSTEM = ("You answer questions using the given Wikipedia passages. "
          "The answer is always a single number. "
          "Reply with only the final number, nothing else.")

def answer(question, docs):
    ctx = "\n\n".join(f"[{i+1}] {passages.get(d, '')}" for i, d in enumerate(docs))
    user = f"Passages:\n{ctx}\n\nQuestion: {question}\nAnswer:"
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
    inputs = tok.apply_chat_template(msgs, add_generation_prompt=True,
                                     return_tensors="pt", return_dict=True).to("cuda")
    ids = inputs["input_ids"]
    cache = DynamicCache()
    with torch.no_grad():
        for start in range(0, ids.shape[1] - 1, args.chunk):
            end = min(start + args.chunk, ids.shape[1] - 1)
            model(input_ids=ids[:, start:end], past_key_values=cache, use_cache=True, logits_to_keep=1)
        out = model.generate(input_ids=ids, attention_mask=inputs["attention_mask"],
                             past_key_values=cache, max_new_tokens=32, do_sample=False)
    return tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True).strip()

t = time.time()
reduced = 0
with open(args.out, "a") as fout:
    for n, q in enumerate(queries, 1):
        if q["id"] in done:
            continue
        docs = top[q["id"]]
        while True:
            try:
                pred = answer(q["question"], docs)
                break
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                if len(docs) <= 1:
                    pred = ""
                    break
                docs = docs[:len(docs) // 2]
        if len(docs) < len(top[q["id"]]):
            reduced += 1
        fout.write(json.dumps({"id": q["id"], "question": q["question"], "gold": q["answer"],
                               "prediction": pred, "kused": len(docs)}) + "\n")
        fout.flush()
        if n % 50 == 0 or n == len(queries):
            print(f"{n}/{len(queries)} done, {time.time()-t:.0f}s, reduced so far: {reduced}", flush=True)
print(f"DONE, questions answered with fewer passages: {reduced}", flush=True)
