import sys
path = "scripts/react_phase2.py"
s = open(path).read()
NL = chr(10)
pad = "                "

def swap(old, new, count):
    global s
    found = s.count(old)
    if found != count:
        sys.exit(f"stopped: expected {count} of [{old}] but found {found}; nothing was changed")
    s = s.replace(old, new)

swap("def search(query):", "def search(query, k=0):", 1)
swap("index.search(qv, args.topk)", "index.search(qv, k or args.topk)", 1)
init = 'history, used, steps = [], [], []' + NL + '        nudge = ""'
swap(init, init + NL + '        seen = set()', 1)
old = [
    '    rec.update(action="blocked", blocked=arg)',
    '    steps.append(rec)',
    '    nudge = "Your last query was already used, so it was not run. Write a different, more specific query, or finish."',
    '    continue',
    'nudge = ""',
    'hits = search(arg)',
]
new = [
    '    hits = [i for i in search(arg, 100) if allids[i] not in seen][:args.topk]',
    '    rec["fresh"] = True',
    'else:',
    '    hits = search(arg)',
    'seen.update(allids[i] for i in hits)',
]
swap(NL.join(pad + x for x in old), NL.join(pad + x for x in new), 1)
open(path, "w").write(s)
print("fresh passages added")
