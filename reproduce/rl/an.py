import json, numpy as np
rs = np.random.RandomState(1)
L = lambda f: json.load(open(f))
def g(R, nm, n=None):
    ks = sorted(R, key=int)[:n] if n else sorted(R, key=int)
    return np.array([float(R[k][nm]["goal"]) for k in ks])
def d(a, b):
    x = a - b; bs = np.sort([x[rs.randint(0, len(x), len(x))].mean() for _ in range(3000)])
    return f"{100*x.mean():+.1f} [{100*bs[75]:+.1f},{100*bs[2924]:+.1f}]"
def tab(title, R, pols, fixed, extra=None, n=None):
    print(f"\n== {title} (n={len(g(R, pols[0], n))})")
    G = {p: g(R, p, n) for p in pols}
    if extra: G.update(extra)
    bf = min(fixed, key=lambda p: G[p].mean())
    for p in G:
        row = f"  {p:10s} {100*G[p].mean():5.1f}"
        if p not in fixed: row += f" | meno miglior fissa ({bf}) {d(G[p], G[bf])}"
        if p not in fixed and p != "sage" and "sage" in G: row += f" | meno sage {d(G[p], G['sage'])}"
        print(row)
ref = L("riferimento_s20.json"); bud = L("budget_s20.json"); sem = L("semi_s20.json")
tab("1. meno situazioni, riferimento", ref, ["linea", "soglia", "bhuman26", "sage", "rl_card"], ["linea", "soglia", "bhuman26"],
    extra={k: g(bud, k) for k in ("rl_10k", "rl_50k", "rl_200k", "rl_ref")})
tab("3 semi, riferimento", ref, ["linea", "soglia", "bhuman26", "sage"], ["linea", "soglia", "bhuman26"], extra={k: g(sem, k) for k in ("rl_ref", "rl_ref_s3", "rl_ref_s4")})
F = ["linea", "soglia", "bhuman26"]
for c in ("none", "A", "B", "R"):
    R = L(f"wide_{c}_s20_n2000.json"); tab(f"riferimento, avversari {c}", R, [p for p in ("linea", "soglia", "bhuman26", "sage", "sage_wide", "rl_ref", "rl_card") if p in R["0"]], F)
for c in ("none", "A", "B", "R"):
    R = L(f"finale_{c}_s0.json"); ex = {"rl_finale": g(L("finale_rl_s0.json"), "rl_finale")} if c == "none" else None
    tab(f"portiere finale, avversari {c}", R, ["linea", "soglia", "bhuman26", "sage", "sage_wide"], F, extra=ex)
tab("portiere di base", L("base_s0.json"), ["linea", "soglia", "bhuman26", "sage", "rl_base"], F)
