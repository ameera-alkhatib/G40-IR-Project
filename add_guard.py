import sys
path = "scripts/react_phase2.py"
s = open(path).read()
NL = chr(10)

def swap(old, new, count):
    global s
    found = s.count(old)
    if found != count:
        sys.exit(f"stopped: expected {count} of [{old}] but found {found}; nothing was changed")
    s = s.replace(old, new)

swap('choices=["raw", "memory", "truncate"]', 'choices=["raw", "memory", "truncate", "guard"]', 1)
swap('if args.mode == "memory":', 'if args.mode in ("memory", "guard"):', 2)
swap('agent_msgs(q["question"], context), 200)', 'agent_msgs(q["question"], context, nudge), 200)', 1)
swap('history, used, steps = [], [], []', 'history, used, steps = [], [], []' + NL + '        nudge = ""', 1)
block = [
    'key = " ".join(arg.lower().split())',
    'if args.mode == "guard" and key in {" ".join(u.lower().split()) for u in used}:',
    '    rec.update(action="blocked", blocked=arg)',
    '    steps.append(rec)',
    '    nudge = "Your last query was already used, so it was not run. Write a different, more specific query, or finish."',
    '    continue',
    'nudge = ""',
    'hits = search(arg)',
]
pad = "                "
swap(pad + 'hits = search(arg)', NL.join(pad + line for line in block), 1)
open(path, "w").write(s)
print("guard mode added")
