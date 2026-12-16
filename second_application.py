"""
second_application.py  --  SECOND APPLICATION OF THE PHI PROTOCOL (replaces transferability.py)

WHAT IT DOES
  1. Takes the DEMATEL results PUBLISHED by Goncu & Cetin (2022) (17 criteria, Table 1: D and R).
  2. Applies Phi (N > delta rule, sum aggregation) to get weights for (Cost, Resource, Env).
  3. Builds a properly sized supplier-allocation MIP (10 suppliers x 3 products, binary
     "supplier used" variables, capacities, minimum lots, supplier-count limits, share cap,
     quality floor, budget) whose objective is the Phi-weighted sum of three normalised terms.
  4. Sweeps the weight simplex, maps decision regions, finds the stability margin, and tests
     delta / aggregator / mapping / soft-threshold alternatives, equal weights, a random null.

NEEDS: numpy, scipy (>=1.9).   If scipy is missing:  pip install scipy
RUN:   python second_application.py            (about 1-3 minutes)
OUTPUT: results/second_application/second_application_results.json and ..._summary.txt

HONESTY NOTE (keep this in the paper): the DEMATEL numbers are published; the supplier data
below are ILLUSTRATIVE (hypothetical), designed with a realistic cost-quality-sustainability
trade-off. The paper demonstrates the PROTOCOL, not these suppliers.
"""
import json, math, itertools
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds

OUT = Path("results") / "second_application"; OUT.mkdir(parents=True, exist_ok=True)
LOG = []
def say(m=""): print(m, flush=True); LOG.append(str(m))

# ---------------------------------------------------------------- 1. published DEMATEL output
# Goncu, K. K., & Cetin, O. (2022). Sustainability, 14(21), 13912. https://doi.org/10.3390/su142113912
# Table 1 (D_i and R_j printed to 6 decimals). Cluster -> Phi dimension mapping is ours.
PUBLISHED = [
 ("F1","Price",1.878125,3.014562),("F2","Price",2.277389,1.999609),("F3","Price",1.987306,1.875904),
 ("L1","Logistics",1.82799,1.774687),("L2","Logistics",2.179614,1.659585),("L3","Logistics",1.652494,1.680904),
 ("K1","Quality",1.910271,2.877534),("K2","Quality",2.142375,1.415844),("K3","Quality",2.249033,1.643915),
 ("T1","Technical",1.909504,2.018933),("T2","Technical",1.94151,1.946048),("T3","Technical",2.519678,1.658125),
 ("I1","OHS",2.196652,2.143045),("I2","OHS",2.131856,2.497386),("I3","OHS",1.562358,2.105382),
 ("S1","Sustainability",2.166784,2.336688),("S2","Sustainability",2.447625,2.332412)]
LAB = [p[0] for p in PUBLISHED]; CLU = [p[1] for p in PUBLISHED]
D = np.array([p[2] for p in PUBLISHED]); R = np.array([p[3] for p in PUBLISHED])
P, N = D + R, D - R
MAP_BASE = {"Price": "Cost", "Logistics": "Resource", "Quality": "Resource", "Technical": "Resource",
            "OHS": "Env", "Sustainability": "Env"}      # Env = social-environmental (OHS + sustainability)
DELTA = 0.05

def phi(delta=DELTA, method="sum", mapping=None, soft_beta=None, all_selected=False):
    mapping = mapping or MAP_BASE
    if soft_beta is not None: s = 1 / (1 + np.exp(-(N - delta) / soft_beta))
    elif all_selected: s = np.ones(17)
    else: s = (N > delta).astype(float)
    g = {"Cost": [], "Resource": [], "Env": []}
    for i in range(17):
        if s[i] > 0: g[mapping[CLU[i]]].append(s[i] * P[i])
    if method == "sum": a = {k: sum(v) for k, v in g.items()}
    elif method == "mean": a = {k: (sum(v) / len(v) if v else 0.) for k, v in g.items()}
    elif method == "max": a = {k: (max(v) if v else 0.) for k, v in g.items()}
    elif method == "size_norm":
        size = {k: sum(1 for c in CLU if mapping[c] == k) for k in g}
        a = {k: sum(v) / size[k] for k, v in g.items()}
    t = sum(a.values())
    return (float(a["Cost"] / t), float(a["Resource"] / t), float(a["Env"] / t)) if t > 0 else (1/3, 1/3, 1/3)

# ---------------------------------------------------------------- 2. supplier-allocation MIP (illustrative data)
SUPP = ["S01","S02","S03","S04","S05","S06","S07","S08","S09","S10"]
PROD = ["A","B","C"]
DEMAND = np.array([1000., 600., 400.])                      # units per product
BASE_PRICE = np.array([100., 160., 240.])                   # currency units / unit
#            price multiplier, capacity(units), fixed order cost, min lot, resource score (0-100), social-env score (0-100)
SDATA = {
 "S01": (0.86, 1200, 1500, 150, 58, 42),   # low-cost, weak quality, weak sustainability
 "S02": (0.88,  900, 1200, 100, 62, 48),
 "S03": (0.95, 1000, 2000, 150, 74, 60),   # mid-market
 "S04": (1.00,  800, 2200, 100, 78, 66),
 "S05": (1.02,  700, 2500, 100, 72, 82),   # green-oriented
 "S06": (1.08,  600, 3000,  80, 70, 93),
 "S07": (1.12,  700, 3500, 100, 88, 70),   # quality-oriented
 "S08": (1.20,  500, 4000,  80, 94, 76),
 "S09": (1.25,  500, 4500,  80, 92, 90),   # premium on both
 "S10": (0.92,  600, 1800,  80, 66, 55),
}
S, Pn = len(SUPP), len(PROD)
price = np.array([[SDATA[s][0] * BASE_PRICE[p] for p in range(Pn)] for s in SUPP])
cap = np.array([SDATA[s][1] for s in SUPP], float); fix = np.array([SDATA[s][2] for s in SUPP], float)
minlot = np.array([SDATA[s][3] for s in SUPP], float)
rs = np.array([SDATA[s][4] for s in SUPP], float); es = np.array([SDATA[s][5] for s in SUPP], float)
K_MIN, K_MAX, SHARE_CAP, Q_FLOOR, BUDGET = 2, 4, 0.60, 70.0, 520_000.0
TOT = DEMAND.sum(); NV = S * Pn + S          # x[s,p] then y[s]
def xi(s, p): return s * Pn + p
def yi(s): return S * Pn + s

def build_constraints():
    A, lo, hi = [], [], []
    def add(row, l, h): A.append(row); lo.append(l); hi.append(h)
    for p in range(Pn):                                           # demand met exactly
        r = np.zeros(NV); r[[xi(s, p) for s in range(S)]] = 1; add(r, DEMAND[p], DEMAND[p])
    for s in range(S):
        r = np.zeros(NV); r[[xi(s, p) for p in range(Pn)]] = 1; r[yi(s)] = -cap[s]; add(r, -np.inf, 0)      # capacity
        r = np.zeros(NV); r[[xi(s, p) for p in range(Pn)]] = 1; r[yi(s)] = -minlot[s]; add(r, 0, np.inf)    # min lot
    r = np.zeros(NV); r[S * Pn:] = 1; add(r, K_MIN, K_MAX)                                                 # number of suppliers
    r = np.zeros(NV)
    for s in range(S):
        for p in range(Pn): r[xi(s, p)] = rs[s] - Q_FLOOR
    add(r, 0, np.inf)                                                                                      # volume-weighted quality floor
    r = np.zeros(NV)
    for s in range(S):
        for p in range(Pn): r[xi(s, p)] = price[s, p]
        r[yi(s)] = fix[s]
    add(r, -np.inf, BUDGET)                                                                                # budget
    return LinearConstraint(np.array(A), np.array(lo), np.array(hi))
CONS = build_constraints()
ub = np.zeros(NV)
for s in range(S):
    for p in range(Pn): ub[xi(s, p)] = SHARE_CAP * DEMAND[p]                                               # max share per product
    ub[yi(s)] = 1
BOUNDS = Bounds(np.zeros(NV), ub)
INTEG = np.concatenate([np.zeros(S * Pn), np.ones(S)])

cost_vec = np.zeros(NV); res_vec = np.zeros(NV); env_vec = np.zeros(NV)
for s in range(S):
    for p in range(Pn):
        cost_vec[xi(s, p)] = price[s, p]; res_vec[xi(s, p)] = rs[s] / TOT; env_vec[xi(s, p)] = es[s] / TOT
    cost_vec[yi(s)] = fix[s]

def _solve(c):
    r = milp(c, constraints=CONS, integrality=INTEG, bounds=BOUNDS, options={"mip_rel_gap": 1e-9})
    return r.x if r.status == 0 else None

# payoff table -> normalisation bounds from the problem itself (no arbitrary bounds)
def objectives(x): return cost_vec @ x, res_vec @ x, env_vec @ x
x_c = _solve(cost_vec); x_r = _solve(-res_vec); x_e = _solve(-env_vec)
PAY = np.array([objectives(x) for x in (x_c, x_r, x_e)])           # rows: cost-opt, res-opt, env-opt
COST_BEST, COST_WORST = PAY[0, 0], PAY[:, 0].max()
RES_BEST, RES_WORST = PAY[1, 1], PAY[:, 1].min()
ENV_BEST, ENV_WORST = PAY[2, 2], PAY[:, 2].min()
# normalised objective (maximise): w_c*(worst-cost)/(worst-best) + w_r*(res-worst)/(best-worst) + w_e*(env-worst)/(best-worst)
c_cost = -cost_vec / (COST_WORST - COST_BEST); c_res = res_vec / (RES_BEST - RES_WORST); c_env = env_vec / (ENV_BEST - ENV_WORST)

CACHE = {}
def solve_w(w):
    key = tuple(round(float(v), 6) for v in w)
    if key in CACHE: return CACHE[key]
    c = -(w[0] * c_cost + w[1] * c_res + w[2] * c_env)              # milp minimises
    x = _solve(c)
    if x is None: CACHE[key] = None; return None
    vol = np.array([sum(x[xi(s, p)] for p in range(Pn)) for s in range(S)])
    used = [SUPP[s] for s in range(S) if x[yi(s)] > 0.5]
    cst, rsc, ens = objectives(x)
    # DECISION = the set of suppliers used (what a buyer actually decides); volumes are reported separately
    d = {"id": tuple(SUPP[s] for s in range(S) if x[yi(s)] > 0.5),
         "vols": {SUPP[s]: int(round(vol[s])) for s in range(S) if vol[s] > 0.5},
         "suppliers": used, "cost": float(cst), "resource": float(rsc), "env": float(ens)}
    CACHE[key] = d
    return d

def lab(d): return "+".join(d["id"])
def labv(d): return ", ".join(f"{k}:{v}" for k, v in d["vols"].items())

# ---------------------------------------------------------------- 3. analyses
def simplex_points(step):
    g = np.arange(0.0, 1.0 + 1e-9, step); pts = []
    for a in g:
        for b in g:
            c = 1 - a - b
            if c > -1e-9: pts.append((float(a), float(b), max(c, 0.0)))
    return pts
E1 = np.array([1, -1, 0]) / math.sqrt(2); E2 = np.array([1, 1, -2]) / math.sqrt(6)
def margin(w0, n_dir=36, n_scan=24):
    w0 = np.array(w0, float); d0 = solve_w(w0); best, pt = None, None
    for k in range(n_dir):
        th = 2 * math.pi * k / n_dir; d = math.cos(th) * E1 + math.sin(th) * E2
        neg = d < -1e-12; tmax = float(np.min(w0[neg] / (-d[neg]))); prev = 0.0
        for j in range(1, n_scan + 1):
            t = tmax * j / n_scan; dj = solve_w(np.clip(w0 + t * d, 0, None))
            if dj is not None and dj["id"] != d0["id"]:
                lo, hi = prev, t
                for _ in range(12):
                    mid = (lo + hi) / 2; dm = solve_w(np.clip(w0 + mid * d, 0, None))
                    if dm is not None and dm["id"] != d0["id"]: hi = mid
                    else: lo = mid
                if best is None or hi < best: best, pt = hi, (w0 + hi * d).round(4).tolist()
                break
            prev = t
    return best, pt

def main():
    res = {}
    say("SECOND APPLICATION: Phi on the DEMATEL results of Goncu & Cetin (2022), 17 criteria")
    say(f"Selected causes (N > {DELTA}): " + ", ".join(f"{LAB[i]}({CLU[i]}, N={N[i]:+.3f}, P={P[i]:.3f})" for i in range(17) if N[i] > DELTA))
    wphi = phi(); res["w_phi"] = [round(v, 4) for v in wphi]
    say(f"Phi weights (Cost, Resource, Env) = {tuple(round(float(v), 4) for v in wphi)}")
    say("Near-threshold criteria: " + ", ".join(f"{LAB[i]} N={N[i]:+.4f}" for i in range(17) if abs(N[i] - DELTA) < 0.02))
    say("\nDelta sweep (shows the discontinuity of the hard threshold on PUBLISHED data):")
    res["delta_sweep"] = {}
    for dl in (0.0, 0.03, 0.05, 0.053, 0.054, 0.06, 0.10, 0.20, 0.30):
        w = phi(delta=dl); dd = solve_w(w); res["delta_sweep"][str(dl)] = {"w": [round(v, 4) for v in w], "decision": lab(dd)}
        say(f"   delta={dl:<5}: w={tuple(round(float(v), 3) for v in w)}  -> {lab(dd)}")

    say(f"\nMIP: {S} suppliers x {Pn} products, {S*Pn} continuous + {S} binary variables, "
        f"{CONS.A.shape[0]} constraints (demand, capacity, min lot, {K_MIN}-{K_MAX} suppliers, {int(SHARE_CAP*100)}% share cap, "
        f"quality floor {Q_FLOOR}, budget {BUDGET:,.0f}).")
    say(f"Payoff-table bounds: cost [{COST_BEST:,.0f} .. {COST_WORST:,.0f}], resource [{RES_WORST:.2f} .. {RES_BEST:.2f}], env [{ENV_WORST:.2f} .. {ENV_BEST:.2f}]")
    dphi = solve_w(wphi); res["phi_decision"] = lab(dphi)
    say(f"\nDecision at wPhi: {lab(dphi)} (volumes {labv(dphi)}) | cost={dphi['cost']:,.0f} resource={dphi['resource']:.1f} env={dphi['env']:.1f}")
    for nm, w in (("cost_only", (1, 0, 0)), ("resource_only", (0, 1, 0)), ("env_only", (0, 0, 1)), ("equal", (1/3, 1/3, 1/3))):
        d = solve_w(w); res[nm] = lab(d)
        say(f"   {nm:14s}: {lab(d)} | cost={d['cost']:,.0f} resource={d['resource']:.1f} env={d['env']:.1f}")

    pts = simplex_points(0.05); ids = []; ids_in = []
    for w in pts:
        d = solve_w(w)
        if d: ids.append(d["id"]); 
        if d and min(w) > 1e-9: ids_in.append(d["id"])
    def pack(l):
        c = Counter(l); n = len(l); return [{"decision": "+".join(k), "share": round(v / n, 3)} for k, v in c.most_common()]
    res["regions_all"], res["regions_interior"] = pack(ids), pack(ids_in)
    phi_share = sum(r["share"] for r in res["regions_all"] if r["decision"] == lab(dphi))
    phi_share_in = sum(r["share"] for r in res["regions_interior"] if r["decision"] == lab(dphi))
    say(f"\nSimplex map (step 0.05, {len(ids)} points): {len(res['regions_all'])} distinct decisions; wPhi region = {phi_share:.1%} (interior only {phi_share_in:.1%})")
    for r in res["regions_all"]: say(f"     {r['share']:.1%}  {r['decision']}")
    m, pt = margin(wphi); res["margin"], res["margin_point"] = m, pt
    say("Stability margin: " + ("none" if m is None else f"{m:.4f} (nearest boundary near w={pt})"))

    # alternatives
    lib = {"equal": [(1/3, 1/3, 1/3)], "centrality_only": [phi(all_selected=True)],
           "aggregators": [phi(method=m_) for m_ in ("mean", "max", "size_norm")],
           "soft_threshold": [phi(soft_beta=b) for b in (0.05, 0.1, 0.2)]}
    causes = [i for i in range(17) if N[i] > DELTA]; mv = []
    for i in causes:
        for tgt in ("Cost", "Resource", "Env"):
            if MAP_BASE[CLU[i]] != tgt:
                mp = dict(MAP_BASE); 
                # move only this criterion: emulate by temporary per-criterion mapping
                g = {"Cost": 0., "Resource": 0., "Env": 0.}
                for j in causes: g[tgt if j == i else MAP_BASE[CLU[j]]] += P[j]
                t = sum(g.values()); mv.append((g["Cost"] / t, g["Resource"] / t, g["Env"] / t))
    lib["mappings_one_move"] = mv
    rng = np.random.default_rng(42); lib["random_dirichlet"] = [tuple(rng.dirichlet([1, 1, 1])) for _ in range(300)]
    res["alternatives"] = {}; say("")
    for g, vecs in lib.items():
        same, oth = 0, Counter()
        for w in vecs:
            d = solve_w(w)
            if d is None: continue
            if d["id"] == dphi["id"]: same += 1
            else: oth[lab(d)] += 1
        res["alternatives"][g] = {"n": len(vecs), "same_as_phi": same, "different": dict(oth)}
        say(f"  {g:22s}: {same}/{len(vecs)} same decision as wPhi" + ("" if not oth else f"   DIFFERENT: {dict(oth)}"))
    (OUT / "second_application_results.json").write_text(json.dumps(res, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    (OUT / "second_application_summary.txt").write_text("\n".join(LOG), encoding="utf-8")
    say(f"\nDONE. Results written to {OUT/'second_application_results.json'} and {OUT/'second_application_summary.txt'}")

if __name__ == "__main__":
    main()
