import numpy as np, json
from block import *
from regions import *
from run_block_regions import make_solver, edge_tied_factory
wphi=np.array([0.3835,0.4534,0.1631])
def ideal_test(prof):
    """Proposition 2 test: solve the three single-objective problems (corners) and the centre;
    weights are irrelevant iff the centre solution attains all three single-objective maxima."""
    zstar=[]
    for d in range(3):
        e=np.zeros(3); e[d]=1; x,p=solve(e,prof); zstar.append(outcome(x,p)[0][d])
    x,p=solve(np.ones(3)/3,prof); zc,_=outcome(x,p)
    return bool(np.all(zc>=np.array(zstar)-1e-7)), np.round(zstar,4), np.round(zc,4)
rows=[]
def run(name,prof):
    res=decompose(make_solver(prof)); la=label_area(res); k=locate(res,wphi); lab=res['L'][k]
    mu=margin(res,wphi,edge_tied_factory(prof)); ideal,_,_=ideal_test(prof)
    x,p=solve(wphi,prof); r=report(x,p)
    d=dict(case=name,ideal=ideal,n_dec=len(la),share=round(la[lab],4),margin=round(mu,3),
           cement=round(r['cement'],3),rec=round(r['rec'],1),cost=round(r['cost'],2),strength=round(r['strength'],2))
    rows.append(d); print(d)
for base in ("F1","REL"):
    pr=PROFILES[base]
    run(base+" linear (reported)",pr)
    for B in (5,10,20): run(f"{base} Abrams B={B}",dict(pr,model="abrams",abrams_B=B))
    for k in (0.10,0.20): run(f"{base} yield slope {k}",dict(pr,ykoef=k))
    for yo in (0.60,0.70): run(f"{base} yield optimum {yo}",dict(pr,yopt=yo))
# water floor example
for wm in (1.0,0.9,0.8):
    run(f"F1 water floor {wm}",dict(wmin=wm))
json.dump(rows,open('sensitivity.json','w'),indent=1)
print('ideal tests', ideal_test(PROFILES['F1']), ideal_test(PROFILES['REL']))
