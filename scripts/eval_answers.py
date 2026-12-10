import argparse, json, math, re

p = argparse.ArgumentParser()
p.add_argument("--pred", default="/vol/csedu-nobackup/course/I00041_informationretrieval/users/amiraalkhatib/runs/rag_qwen_top10.jsonl")
p.add_argument("--subset", default="")
args = p.parse_args()

def tonumber(s):
    m = re.search(r"-?\d[\d,]*\.?\d*", str(s))
    if not m:
        return None
    try:
        return float(m.group().replace(",", ""))
    except ValueError:
        return None

rows = [json.loads(l) for l in open(args.pred)]
if args.subset:
    keep = set(open(args.subset).read().split())
    rows = [r for r in rows if r["id"] in keep]

tolerances = [10, 20, 50, 90]
em, sm, unparsed = 0, {t: 0 for t in tolerances}, 0
for r in rows:
    g, pr = tonumber(r["gold"]), tonumber(r["prediction"])
    if pr is None or g is None:
        unparsed += 1
        continue
    if math.isclose(pr, g, rel_tol=1e-9, abs_tol=1e-9):
        em += 1
    for t in tolerances:
        ok = (pr == g) if g == 0 else abs(pr - g) / abs(g) <= t / 100
        sm[t] += ok

n = len(rows)
print(f"questions: {n}, unparsable predictions: {unparsed}")
print(f"EM:   {100*em/n:.2f}")
for t in tolerances:
    print(f"SM{t}: {100*sm[t]/n:.2f}")
