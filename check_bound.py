import numpy as np, json, glob
from scipy.optimize import milp, LinearConstraint
from supplier import *
from goncu import *
from phi import phi
w=phi(P,N,dmap)
rows=[]
for f in glob.glob('results/supplier2_base_*.json'): rows+=json.load(open(f))['rows']
rows=sorted(rows,key=lambda r:r['seed'])[:40]
ok=0; ratios=[]
for r in rows:
    M=Model(instance(1000+r['seed'],'base'))
    sc=np.array([1/(M.worst[0]-M.best[0]),1/(M.best[1]-M.worst[1]),1/(M.best[2]-M.worst[2])])
    obj=w[0]*sc[0]*M.c - w[1]*sc[1]*M.rv - w[2]*sc[2]*M.ev
    x1=M._solve(obj,M.budget); y=x1[M.nx:]>0.5
    # best solution with a different supplier set: no-good cut
    cut=np.zeros(M.nv); cut[M.nx:]=np.where(y,-1,1); rhs=1-y.sum()
    A=np.vstack([M.A,M.c,cut]); lb=np.r_[M.lb,-np.inf,rhs]; ub=np.r_[M.ub,M.budget,np.inf]
    x2=milp(obj,constraints=LinearConstraint(A,lb,ub),integrality=M.integ,bounds=M.bounds,options=dict(mip_rel_gap=1e-9)).x
    g=w@M.z(x1)-w@M.z(x2); bound=g/np.sqrt(8/3)
    ok+= bound<=r['margin']+1e-6; ratios.append(bound/r['margin'] if r['margin']>0 else np.nan)
print('bound <= exact margin in',ok,'of',len(rows),'; median bound/margin',round(np.nanmedian(ratios),2),'range',np.round(np.nanpercentile(ratios,[10,90]),2))
