import numpy as np, json, time
from block import *
from regions import *
wphi=np.array([0.3835,0.4534,0.1631])
def make_solver(prof):
    def s(w):
        x,p=solve(w,prof); f,_=outcome(x,p); return f, decision(x)
    return s
def edge_tied_factory(prof):
    # on an edge with a zero weight, the decision is undetermined if the optimal face contains
    # solutions with different recycled share or cement content
    def tied(P,Q):
        m=w3((P[0]+Q[0])/2,(P[1]+Q[1])/2)
        x,p=solve(m,prof); A,b,Ae,be,bounds,_=build(prof)
        val=m[0]*x[IDX['zC']]+m[1]*x[IDX['zR']]+m[2]*x[IDX['zE']]
        cons=-row(zC=m[0],zR=m[1],zE=m[2])
        labs=set()
        for var in ('c','r'):
            o=np.zeros(NV); o[IDX[var]]=1
            lo,_=solve(m,prof,extra=(cons,-val+1e-9),obj=o)
            hi,_=solve(m,prof,extra=(cons,-val+1e-9),obj=-o)
            labs.add(decision(lo)); labs.add(decision(hi))
        return len(labs)>1
    return tied
out={}
cases=dict(PROFILES)
cases["F1_emis_central"]=dict(ef_vir=0.0088,ef_rec=0.0119)
cases["F1_emis_high"]=dict(ef_vir=0.0088,ef_rec=0.0175)
cases["REL_emis_central"]=dict(PROFILES["REL"],ef_vir=0.0088,ef_rec=0.0119)
cases["REL_emis_high"]=dict(PROFILES["REL"],ef_vir=0.0088,ef_rec=0.0175)
for name,prof in cases.items():
    t=time.time(); res=decompose(make_solver(prof)); dt=time.time()-t
    la=label_area(res); k=locate(res,wphi); lab=res['L'][k]
    mu=margin(res,wphi,edge_tied_factory(prof))
    out[name]=dict(nsolve=res['nsolve'],seconds=round(dt,2),labels={str(k):round(v,4) for k,v in la.items()},
                   wphi_label=str(lab),share=round(la[lab],4),margin=round(mu,4))
    print(name,out[name])
json.dump(out,open('block_regions.json','w'),indent=1)
