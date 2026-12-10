import argparse, json, re

p = argparse.ArgumentParser()
p.add_argument("runA")
p.add_argument("runB")
p.add_argument("--subset", default="")
p.add_argument("--tol", type=float, default=20)
p.add_argument("--n", type=int, default=3)
args = p.parse_args()

def tonumber(s):
    m = re.search(r"-?\d[\d,]*\.?\d*", str(s))
    if not m: return None
    try: return float(m.group().replace(",", ""))
    except ValueError: return None

def correct(pred, gold):
    g, pr = tonumber(gold), tonumber(pred)
    if g is None or pr is None: return False
    if g == 0: return pr == 0
    return abs(pr - g) / abs(g) <= args.tol / 100

def load(path):
    return {r["id"]: r for r in (json.loads(l) for l in open(path))}

def queries(r):
    return [s.get("query") for s in r.get("steps", []) if s.get("query")]

def show(r, name):
    qs = queries(r)
    print(f"  {name}: prediction {r['prediction']!r}, {len(qs)} searches, forced {bool(r.get('forced'))}")
    for q in qs:
        print(f"      - {q}")

A, B = load(args.runA), load(args.runB)
ids = set(A) & set(B)
if args.subset:
    ids &= set(open(args.subset).read().split())
ids = sorted(ids)

aw = [i for i in ids if correct(A[i]["prediction"], A[i]["gold"]) and not correct(B[i]["prediction"], B[i]["gold"])]
bw = [i for i in ids if correct(B[i]["prediction"], B[i]["gold"]) and not correct(A[i]["prediction"], A[i]["gold"])]
both = sum(1 for i in ids if correct(A[i]["prediction"], A[i]["gold"]) and correct(B[i]["prediction"], B[i]["gold"]))
print(f"A = {args.runA}\nB = {args.runB}\nquestions: {len(ids)}, both right: {both}, only A right: {len(aw)}, only B right: {len(bw)}")

for title, group in [("ONLY A RIGHT", aw), ("ONLY B RIGHT", bw)]:
    print(f"\n===== {title} =====")
    for i in group[:args.n]:
        print(f"\n[{i}] {A[i].get('question', '')}\n  gold: {A[i]['gold']}")
        show(A[i], "A")
        show(B[i], "B")
