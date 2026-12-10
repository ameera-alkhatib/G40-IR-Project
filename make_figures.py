import argparse, json, os, re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

p = argparse.ArgumentParser()
p.add_argument("--subset", default="data/wiki2/subset300.txt")
p.add_argument("--qrels", default="data/wiki2/test_qrels_wiki2.jsonl")
p.add_argument("--out", default="figures")
p.add_argument("--tol", type=float, default=20)
args = p.parse_args()

SYSTEMS = [("RAG K=10", "runs/rag_qwen_top10.jsonl"), ("RAG K=50", "runs/rag_qwen_top50.jsonl"),
           ("ReAct", "runs/react_qwen.jsonl"), ("Raw", "runs/phase2_raw.jsonl"),
           ("Memory", "runs/phase2_memory.jsonl"), ("Truncate", "runs/phase2_truncate.jsonl"),
           ("Guard", "runs/phase2_guard.jsonl")]
AGENTS = SYSTEMS[2:]
BLUE, GREY, INK, MUTED = "#2a78d6", "#a3a29e", "#0b0b0b", "#52514e"

def tonumber(s):
    m = re.search(r"-?[0-9][0-9,]{0,}[.]?[0-9]{0,}", str(s))
    if not m: return None
    try: return float(m.group().replace(",", ""))
    except ValueError: return None

def correct(pred, gold):
    g, pr = tonumber(gold), tonumber(pred)
    if g is None or pr is None: return False
    if g == 0: return pr == 0
    return abs(pr - g) / abs(g) <= args.tol / 100

def doc_id(d):
    if isinstance(d, dict): return str(d.get("id"))
    if isinstance(d, (list, tuple)): return str(d[0])
    return str(d)

keep = set(open(args.subset).read().split())
qrels = {}
for line in open(args.qrels):
    r = json.loads(line)
    if int(r["relevance"]) > 0:
        qrels.setdefault(r["query_id"], set()).add(str(r["doc_id"]))

def load(path):
    rows = {}
    for line in open(path):
        r = json.loads(line)
        if r["id"] in keep: rows[r["id"]] = r
    return list(rows.values())

def stats(rows):
    hits = [100 * correct(r["prediction"], r["gold"]) for r in rows]
    sm = sum(hits) / len(hits)
    sd = (sum((h - sm) ** 2 for h in hits) / (len(hits) - 1)) ** 0.5
    ci = 1.96 * sd / len(hits) ** 0.5
    searches = repeats = 0
    recalls = []
    for r in rows:
        seen_q, seen_d = set(), set()
        for s in r.get("steps", []):
            q = s.get("query")
            if q:
                q = " ".join(q.lower().split())
                searches += 1
                repeats += q in seen_q
                seen_q.add(q)
            for d in s.get("docs") or []:
                seen_d.add(doc_id(d))
        rel = qrels.get(r["id"])
        if rel: recalls.append(100 * len(seen_d & rel) / len(rel))
    rep = 100 * repeats / searches if searches else 0
    rec = sum(recalls) / len(recalls) if recalls else 0
    return sm, rep, rec, ci

def style(ax, title, ylabel):
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.set_ylabel(ylabel, color=MUTED)
    for side in ["top", "right", "left"]:
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#cfcfcb")
    ax.tick_params(colors=MUTED, length=0)
    ax.yaxis.grid(True, color="#ececea", linewidth=0.8)
    ax.set_axisbelow(True)

def bars(ax, names, values, fmt, colors=None, err=None):
    b = ax.bar(names, values, color=colors or BLUE, width=0.6, yerr=err,
               error_kw={"ecolor": MUTED, "elinewidth": 1, "capsize": 3})
    ends = [v + e for v, e in zip(values, err)] if err else values
    for x, end, v in zip(range(len(values)), ends, values):
        ax.annotate(fmt.format(v), (x, end), xytext=(0, 3), textcoords="offset points",
                    ha="center", va="bottom", color=INK, fontsize=9)
    ax.set_ylim(0, max(ends) * 1.18)

os.makedirs(args.out, exist_ok=True)
results = {name: stats(load(path)) for name, path in SYSTEMS}
for name, (sm, rep, rec, ci) in results.items():
    print(f"{name:10s} SM{args.tol:g} {sm:6.2f} +- {ci:5.2f}   repeat% {rep:6.1f}   pooled recall% {rec:5.2f}")

fig, ax = plt.subplots(figsize=(7.6, 3.8))
names = [n for n, _ in SYSTEMS]
colors = [GREY if n.startswith("RAG") else BLUE for n in names]
bars(ax, names, [results[n][0] for n in names], "{:.1f}", colors, [results[n][3] for n in names])
style(ax, f"Answer accuracy (SM{args.tol:g}) on the 300-question test subset, 95% CI", f"SM{args.tol:g} (%)")
fig.tight_layout()
fig.savefig(f"{args.out}/accuracy.png", dpi=200)

fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
names = [n for n, _ in AGENTS]
bars(axes[0], names, [results[n][1] for n in names], "{:.0f}")
style(axes[0], "Repeated searches", "share of searches (%)")
bars(axes[1], names, [results[n][2] for n in names], "{:.2f}")
style(axes[1], "Pooled recall", "relevant passages seen (%)")
fig.tight_layout()
fig.savefig(f"{args.out}/behaviour.png", dpi=200)
print(f"saved {args.out}/accuracy.png and {args.out}/behaviour.png")
