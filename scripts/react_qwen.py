import argparse, glob, json, os, re, time
import numpy as np, torch, faiss
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, DynamicCache

BASE = "/vol/csedu-nobackup/course/I00041_informationretrieval/users/amiraalkhatib"
CORPUS = "/vol/csedu-nobackup/course/I00041_informationretrieval/shared/trqa/data/shared/corpus_wikipedia_en-20251001_rewritten_partial.jsonl"
p = argparse.ArgumentParser()
p.add_argument("--queries", default=f"{BASE}/data/wiki2/test_queries_wiki2.jsonl")
p.add_argument("--subset", default="")
p.add_argument("--out", default=f"{BASE}/runs/react_qwen.jsonl")
p.add_argument("--index", default=f"{BASE}/indices/bge_base")
p.add_argument("--topk", type=int, default=5)
p.add_argument("--maxsteps", type=int, default=10)
p.add_argument("--maxwords", type=int, default=120)
p.add_argument("--chunk", type=int, default=1024)
p.add_argument("--limit", type=int, default=0)
args = p.parse_args()

queries = [json.loads(l) for l in open(args.queries)]
if args.subset:
    keep = set(open(args.subset).read().split())
    queries = [q for q in queries if q["id"] in keep]
if args.limit:
    queries = queries[:args.limit]
done = set()
if os.path.exists(args.out):
    done = {json.loads(l)["id"] for l in open(args.out)}

bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                         bnb_4bit_compute_dtype=torch.float16)
MODEL = "Qwen/Qwen2.5-7B-Instruct"
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, quantization_config=bnb, device_map="cuda",
                                             attn_implementation="sdpa")
print("qwen loaded", flush=True)

enc = SentenceTransformer("BAAI/bge-base-en-v1.5", device="cuda")
enc.half()
INSTR = "Represent this sentence for searching relevant passages: "
t = time.time()
index = faiss.IndexScalarQuantizer(768, faiss.ScalarQuantizer.QT_fp16, faiss.METRIC_INNER_PRODUCT)
allids = []
for path in sorted(glob.glob(f"{args.index}/emb_[0-9][0-9][0-9].npy")):
    E = np.load(path).astype(np.float32)
    index.add(E)
    allids.extend(open(path.replace("emb_", "ids_").replace(".npy", ".txt")).read().split("\n"))
    del E
print(f"index ready: {index.ntotal} passages in {time.time()-t:.0f}s", flush=True)

t = time.time()
offsets = np.zeros(len(allids), dtype=np.int64)
corpus = open(CORPUS, "rb")
pos = 0
for n, line in enumerate(corpus):
    offsets[n] = pos
    pos += len(line)
print(f"corpus offsets ready in {time.time()-t:.0f}s", flush=True)

def passage(i):
    corpus.seek(int(offsets[i]))
    d = json.loads(corpus.readline())
    return d["title"] + ": " + " ".join(d["contents"].split()[:args.maxwords])

assert json.loads((corpus.seek(int(offsets[5])), corpus.readline())[1])["id"] == allids[5]

def search(query):
    qv = enc.encode([INSTR + query], normalize_embeddings=True, convert_to_numpy=True).astype(np.float32)
    scores, idx = index.search(qv, args.topk)
    return [int(i) for i in idx[0] if i >= 0]

def generate(msgs, maxnew):
    inputs = tok.apply_chat_template(msgs, add_generation_prompt=True,
                                     return_tensors="pt", return_dict=True).to("cuda")
    ids = inputs["input_ids"]
    cache = DynamicCache()
    with torch.no_grad():
        for start in range(0, ids.shape[1] - 1, args.chunk):
            end = min(start + args.chunk, ids.shape[1] - 1)
            model(input_ids=ids[:, start:end], past_key_values=cache, use_cache=True, logits_to_keep=1)
        out = model.generate(input_ids=ids, attention_mask=inputs["attention_mask"],
                             past_key_values=cache, max_new_tokens=maxnew, do_sample=False)
    return tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True).strip()

SYSTEM = ("You are a research agent that answers questions using a Wikipedia search tool. "
          "The questions usually need information about many entities, followed by a calculation. "
          "Work step by step. In each step write exactly:\n"
          "Thought: <your reasoning about what to do next>\n"
          "Action: Search[<search query>]\n"
          "After each search you receive an Observation with Wikipedia passages. "
          "When you have enough information, write:\n"
          "Thought: <your reasoning and calculation>\n"
          "Action: Finish[<number>]\n"
          "The final answer is always a single number. Write only one Action per step.")
PATTERN = re.compile(r"Action:\s*(Search|Finish)\s*\[(.*?)\]", re.S)

t = time.time()
with open(args.out, "a") as fout:
    for n, q in enumerate(queries, 1):
        if q["id"] in done:
            continue
        msgs = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": f"Question: {q['question']}"}]
        steps, pred, forced, error = [], "", False, ""
        try:
            for step in range(args.maxsteps):
                reply = generate(msgs, 200).split("Observation:")[0].strip()
                msgs.append({"role": "assistant", "content": reply})
                m = PATTERN.search(reply)
                if not m:
                    steps.append({"reply": reply, "action": "none"})
                    msgs.append({"role": "user", "content": "Continue with 'Action: Search[...]' or 'Action: Finish[...]'."})
                    continue
                kind, arg = m.group(1), m.group(2).strip()
                if kind == "Finish":
                    steps.append({"reply": reply, "action": "finish"})
                    pred = arg
                    break
                hits = search(arg)
                obs = "\n\n".join(f"[{j+1}] {passage(i)}" for j, i in enumerate(hits))
                msgs.append({"role": "user", "content": f"Observation:\n{obs}"})
                steps.append({"reply": reply, "action": "search", "query": arg,
                              "docs": [allids[i] for i in hits]})
            if not pred:
                forced = True
                msgs.append({"role": "user", "content": "You have no steps left. Do not explain. Reply with exactly one line: Action: Finish[<number>]"})
                reply = generate(msgs, 200)
                m = re.search(r"Finish\s*\[(.*?)\]", reply)
                nums = re.findall(r"-?\d[\d,]*\.?\d*", reply)
                pred = m.group(1).strip() if m else (nums[-1] if nums else "")
                steps.append({"reply": reply, "action": "forced_finish"})
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            error = "oom"
        nsearch = sum(1 for s in steps if s["action"] == "search")
        fout.write(json.dumps({"id": q["id"], "question": q["question"], "gold": q["answer"],
                               "prediction": pred, "nsearch": nsearch, "forced": forced,
                               "error": error, "steps": steps}) + "\n")
        fout.flush()
        print(f"{n}/{len(queries)} done, {time.time()-t:.0f}s, searches: {nsearch}, pred: {pred}", flush=True)
print("DONE", flush=True)
