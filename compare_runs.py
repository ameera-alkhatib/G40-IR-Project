import argparse, json, math, os, re, statistics, sys
from scipy import stats

p = argparse.ArgumentParser()
p.add_argument("runA")
p.add_argument("runB")
p.add_argument("--subset", default="")
p.add_argument("--tol", type=float, default=20)
p.add_argument("--qrels", default="")
args = p.parse_args()

def tonumber(s):
    m = re.search(r"-?\d[\d,]*\.?\d*", str(s))
    if not m: return None
    try: return float(m.group().replace(",", ""))
    except ValueError: return None

def correct(pred, gold):
    g, pr = tonumber(gold), tonumber(pred)
    if g is None or pr is None: return 0
    if g == 0: return int(pr == 0)
    return int(abs(pr - g) / abs(g) <= args.tol / 100)

def load(path):
    rows = {}
    for line in open(path):
        r = json.loads(line)
        rows[r["id"]] = r
    return rows

def seen_docs(r):
    out = set()
    for s in r.get("steps", []):
        for d in s.get("docs") or []:
            if isinstance(d, dict): d = d.get("id")
            elif isinstance(d, (list, tuple)): d = d[0]
            out.add(str(d))
    return out

def qrels_path():
    if args.qrels: return args.qrels
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(here, "..", "data", "wiki2", "test_qrels_wiki2.jsonl")

def report(name, a, b):
    diff = [x - y for x, y in zip(a, b)]
    n = len(diff)
    mean = statistics.mean(diff)
    sd = statistics.stdev(diff) if n > 1 else 0
    print(f"\n{name}")
    print(f"  A: {statistics.mean(a):.2f}   B: {statistics.mean(b):.2f}   difference A-B: {mean:+.2f}")
    if sd == 0:
        print("  A and B are the same on every question, so no test is possible")
        return
    t, pval = stats.ttest_rel(a, b)
    half = stats.t.ppf(0.975, n - 1) * sd / math.sqrt(n)
    print(f"  95% CI of difference: [{mean - half:+.2f}, {mean + half:+.2f}]")
    print(f"  t = {t:.3f}   p = {pval:.4f}   Cohen's d = {mean / sd:.3f}")
    print("  significant at 0.05" if pval < 0.05 else "  not significant at 0.05")

A, B = load(args.runA), load(args.runB)
ids = set(A) & set(B)
if args.subset:
    ids &= set(open(args.subset).read().split())
ids = sorted(ids)
print(f"A = {args.runA}\nB = {args.runB}\nquestions in both: {len(ids)}")
if len(ids) < 2:
    sys.exit("need at least 2 questions in both runs")

sa = [100 * correct(A[i]["prediction"], A[i]["gold"]) for i in ids]
sb = [100 * correct(B[i]["prediction"], B[i]["gold"]) for i in ids]
report(f"SM{args.tol:g} (% correct)", sa, sb)

if all("steps" in A[i] and "steps" in B[i] for i in ids):
    qrels = {}
    for line in open(qrels_path()):
        r = json.loads(line)
        if int(r["relevance"]) > 0:
            qrels.setdefault(r["query_id"], set()).add(str(r["doc_id"]))
    keep = [i for i in ids if i in qrels]
    ra = [100 * len(seen_docs(A[i]) & qrels[i]) / len(qrels[i]) for i in keep]
    rb = [100 * len(seen_docs(B[i]) & qrels[i]) / len(qrels[i]) for i in keep]
    report("Pooled recall (%)", ra, rb)
else:
    print("\n(one run has no search steps, so pooled recall is skipped)")
