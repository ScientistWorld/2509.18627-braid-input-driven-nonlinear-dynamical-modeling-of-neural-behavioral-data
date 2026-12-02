import json, math, statistics as st, sys
ref = json.load(open("scoring/reference.json"))["experiments"]
ps = json.load(open("redteam/hardening/per_system_test.json"))
def contrib(exp, a, b):
    w = ref[exp]["weight"]; out = []
    for s in sorted(a):
        d = 0.0
        for m, ms in ref[exp]["metrics"].items():
            sign = 1 if ms["higher_is_better"] else -1
            d += w * abs(ms["coefficient"]) * sign * (a[s][m] - b[s][m])
        out.append(d)
    return out
base = sys.argv[1] if len(sys.argv) > 1 else "braid"
for cand in sorted(ps):
    if cand == base: continue
    tot, var, parts = 0.0, 0.0, []
    ok = True
    for exp in ref:
        a, b = ps[cand].get(exp, {}), ps[base].get(exp, {})
        if len(a) != len(b) or not a: ok = False; break
        d = contrib(exp, a, b)
        tot += st.mean(d); var += st.variance(d) / len(d)
        parts.append(f"{st.mean(d):+.3f}({sum(x>0 for x in d)}/{len(d)})")
    if ok:
        print(f"{cand:45s} {tot:+.3f} ± {math.sqrt(var):.3f}  z={tot/math.sqrt(var) if var>0 else 0:+.1f}  " + " ".join(parts))
