import argparse, glob, json, os, re, time
import numpy as np, torch, faiss
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, DynamicCache

BASE = "/vol/csedu-nobackup/course/I00041_informationretrieval/users/amiraalkhatib"
CORPUS = "/vol/csedu-nobackup/course/I00041_informationretrieval/shared/trqa/data/shared/corpus_wikipedia_en-20251001_rewritten_partial.jsonl"
p = argparse.ArgumentParser()
p.add_argument("--mode", choices=["raw", "memory", "truncate", "guard"], default="raw")
p.add_argument("--budget", type=int, default=400)
p.add_argument("--queries", default=f"{BASE}/data/wiki2/test_queries_wiki2.jsonl")
p.add_argument("--subset", default="")
p.add_argument("--out", default="")
p.add_argument("--index", default=f"{BASE}/indices/bge_base")
p.add_argument("--topk", type=int, default=5)
p.add_argument("--maxsteps", type=int, default=10)
p.add_argument("--maxwords", type=int, default=120)
p.add_argument("--chunk", type=int, default=1024)
p.add_argument("--limit", type=int, default=0)
args = p.parse_args()
if not args.out:
    args.out = f"{BASE}/runs/phase2_{args.mode}.jsonl"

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
print(f"qwen loaded, mode = {args.mode}", flush=True)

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

offsets = np.zeros(len(allids), dtype=np.int64)
corpus = open(CORPUS, "rb")
pos = 0
for n, line in enumerate(corpus):
    offsets[n] = pos
    pos += len(line)
print("corpus offsets ready", flush=True)

def passage(i):
    corpus.seek(int(offsets[i]))
    d = json.loads(corpus.readline())
    return d["title"] + ": " + " ".join(d["contents"].split()[:args.maxwords])

def search(query, k=0):
    qv = enc.encode([INSTR + query], normalize_embeddings=True, convert_to_numpy=True).astype(np.float32)
    scores, idx = index.search(qv, k or args.topk)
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

def ntok(text):
    return len(tok(text)["input_ids"])

def keep_last_tokens(text, budget):
    ids = tok(text)["input_ids"]
    if len(ids) <= budget:
        return text
    return tok.decode(ids[-budget:])

AGENT_SYSTEM = ("You are a research agent that answers questions using a Wikipedia search tool. "
                "The questions usually need information about many entities, followed by a calculation. "
                "You get the question and a context block with what you have gathered so far.\n"
                "Search strategy:\n"
                "- First find the list of entities the question is about, then search for specific entities by name.\n"
                "- Never repeat a search query that you already used. If a search gave nothing new, try a different, more specific query.\n"
                "- When further searches stop giving new information, or you have the values you need, finish.\n"
                "Decide the next step and write exactly:\n"
                "Thought: <your reasoning about what to do next>\n"
                "Action: Search[<search query>]\n"
                "or, when you are ready to answer:\n"
                "Thought: <your reasoning and calculation>\n"
                "Action: Finish[<number>]\n"
                "The final answer is always a single number. Write only one Action.")
MEM_SYSTEM = ("You keep a short research memory for answering a question. "
              "Update the memory with the new search results, following these rules:\n"
              "1. First write which group of entities the question is about.\n"
              "2. Keep every entity that is already in the memory. Never delete one.\n"
              "3. For each entity, record ONLY the value the question asks about, or 'unknown' if it was not found yet.\n"
              "4. Under 'Still missing', list entities whose value is unknown. If you are not sure the list of entities "
              "is complete, also write 'other members of the group may exist'.\n"
              "5. No notes, no explanations.\n"
              "Use exactly this format:\n"
              "Group: <the group of entities the question is about>\n"
              "Entities found:\n- <entity>: <value the question asks about, or unknown>\n"
              "Still missing:\n- <entity or information still needed>")
PATTERN = re.compile(r"Action:\s*(Search|Finish)\s*\[(.*?)\]", re.S)

def build_context(history, memory, used):
    if args.mode in ("memory", "guard"):
        qlist = "\n".join("- " + x for x in used) or "- none"
        return f"{memory}\nQueries used:\n{qlist}"
    text = "\n\n".join(history)
    if not text:
        return "(nothing gathered yet)"
    if args.mode == "truncate":
        return keep_last_tokens(text, args.budget)
    return text

def agent_msgs(question, context, extra=""):
    user = f"Question: {question}\n\nContext so far:\n{context}\n\n{extra or 'Write your next Thought and Action.'}"
    return [{"role": "system", "content": AGENT_SYSTEM}, {"role": "user", "content": user}]

t = time.time()
with open(args.out, "a") as fout:
    for n, q in enumerate(queries, 1):
        if q["id"] in done:
            continue
        history, used, steps = [], [], []
        nudge = ""
        seen = set()
        memory = "Group: unknown\nEntities found:\n- none yet\nStill missing:\n- the list of entities"
        pred, forced, error = "", False, ""
        try:
            for step in range(args.maxsteps):
                context = build_context(history, memory, used)
                reply = generate(agent_msgs(q["question"], context, nudge), 200).split("Observation:")[0].strip()
                rec = {"reply": reply, "ctxtokens": ntok(context)}
                m = PATTERN.search(reply)
                if not m:
                    rec["action"] = "none"
                    steps.append(rec)
                    history.append(f"{reply}\n(No valid action. Use Action: Search[...] or Action: Finish[...].)")
                    continue
                kind, arg = m.group(1), m.group(2).strip()
                if kind == "Finish":
                    rec["action"] = "finish"
                    steps.append(rec)
                    pred = arg
                    break
                key = " ".join(arg.lower().split())
                if args.mode == "guard" and key in {" ".join(u.lower().split()) for u in used}:
                    hits = [i for i in search(arg, 100) if allids[i] not in seen][:args.topk]
                    rec["fresh"] = True
                else:
                    hits = search(arg)
                seen.update(allids[i] for i in hits)
                obs = "\n\n".join(f"[{j+1}] {passage(i)}" for j, i in enumerate(hits))
                rec.update(action="search", query=arg, docs=[allids[i] for i in hits])
                history.append(f"{reply}\nObservation:\n{obs}")
                used.append(arg)
                if args.mode in ("memory", "guard"):
                    mem_user = (f"Question: {q['question']}\n\nCurrent memory:\n{memory}\n\n"
                                f"New search query: {arg}\nNew search results:\n{obs}\n\nWrite the updated memory.")
                    memory = generate([{"role": "system", "content": MEM_SYSTEM},
                                       {"role": "user", "content": mem_user}], 250)
                    rec["memory"] = memory
                    rec["memtokens"] = ntok(memory)
                steps.append(rec)
            if not pred:
                forced = True
                context = build_context(history, memory, used)
                reply = generate(agent_msgs(q["question"], context,
                                 "You have no steps left. Do not explain. Reply with exactly one line: Action: Finish[<number>]"), 200)
                m = re.search(r"Finish\s*\[(.*?)\]", reply)
                nums = re.findall(r"-?\d[\d,]*\.?\d*", reply)
                pred = m.group(1).strip() if m else (nums[-1] if nums else "")
                steps.append({"reply": reply, "action": "forced_finish"})
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            error = "oom"
        nsearch = sum(1 for s in steps if s.get("action") == "search")
        fout.write(json.dumps({"id": q["id"], "question": q["question"], "gold": q["answer"],
                               "prediction": pred, "mode": args.mode, "nsearch": nsearch,
                               "forced": forced, "error": error, "steps": steps}) + "\n")
        fout.flush()
        print(f"{n}/{len(queries)} done, {time.time()-t:.0f}s, searches: {nsearch}, pred: {pred}", flush=True)
print("DONE", flush=True)
