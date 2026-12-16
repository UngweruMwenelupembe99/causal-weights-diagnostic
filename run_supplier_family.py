import numpy as np, json, time, sys
from supplier import *
from regions import *
from goncu import *
from phi import phi
rng=np.random.default_rng(11)
wphi=phi(P,N,dmap)
variants={"delta=0.054":phi(P,N,dmap,delta=0.054),"delta=0.20":phi(P,N,dmap,delta=0.20),
 "soft b=0.05":phi(P,N,dmap,rule='soft',beta=0.05),"soft b=0.10":phi(P,N,dmap,rule='soft',beta=0.10),
 "soft b=0.20":phi(P,N,dmap,rule='soft',beta=0.20),"mean":phi(P,N,dmap,agg='mean'),"max":phi(P,N,dmap,agg='max'),
 "size":phi(P,N,dmap,agg='size'),"centrality-only":phi(P,N,dmap,rule='all'),"equal":np.ones(3)/3}
pert_hard=[];pert_soft=[]
import json as _j
_pr=_j.load(open('results/panel_real.json')); SDN,RSDP=_pr['k4_sdN'],_pr['k4_rsdP']
for _ in range(300):
    Pp=P*(1+RSDP*rng.standard_normal(len(P))); Np=N+SDN*rng.standard_normal(len(N))
    pert_hard.append(phi(Pp,Np,dmap)); pert_soft.append(phi(Pp,Np,dmap,rule='soft'))
pert_hard=np.array(pert_hard); pert_soft=np.array(pert_soft)
dirich=rng.dirichlet(np.ones(3),300)
level=sys.argv[1]; n=int(sys.argv[2]); start=int(sys.argv[3]); out=[]
t0=time.time()
for seed in range(start,start+n):
    try: M=Model(instance(1000+seed,level))
    except RuntimeError: continue
    res=decompose(M.solver,init_step=0.1)
    la=label_area(res); lab=res['L'][locate(res,wphi)]
    agree=lambda W: float(np.mean([res['L'][locate(res,w)]==lab for w in W]))
    out.append(dict(seed=seed,nsolve=res['nsolve'],n_sets=len(la),n_out=len(res['F']),share=la[lab],
        margin=margin(res,wphi),variants={k:bool(res['L'][locate(res,v)]==lab) for k,v in variants.items()},
        pert_hard=agree(pert_hard),pert_soft=agree(pert_soft),dirichlet=agree(dirich)))
json.dump(dict(level=level,seconds=time.time()-t0,rows=out),open(f"results/supplier2_{level}_{start}.json","w"))
print(level,len(out),'done',round(time.time()-t0))
