"""Block-production LP (n fixed at 9 batches) with configurable strength model,
yield function and aggregate emissions. Reimplementation of the thesis model (Appendix B1)."""
import numpy as np
from scipy.optimize import linprog
N=10800; MASS=2200*0.016*0.54
FIXED_COST=(10.8*15*233 + 9*50000)/N
FIXED_CO2=10.8*15*0.12/N
PRICE=dict(c=900,w=20,x1=73.4,x2=43.8,r=20,s=35)
IDX=dict(c=0,w=1,x1=2,x2=3,r=4,s=5,zC=6,zR=7,zE=8,dp=9,dn=10,eta=11)
NV=12
BASE=dict(strength=7.0,curing=0.6,rcap=0.2,wmin=1.0,cmin=0.40,fmax=0.45,fmin=0.30,absmax=15.0,
          ef_rec=0.0,ef_vir=0.0,wc=0.65,model="linear",abrams_B=10.0,ykoef=0.15,yopt=0.65)
PROFILES={
 "F1":dict(),
 "F2":dict(strength=7.0,curing=.7,rcap=.25,wmin=.8,cmin=.35,fmax=.5),
 "F3":dict(strength=6.5,curing=.75,rcap=.35,wmin=.6,cmin=.3,fmax=.55),
 "F4":dict(strength=6.0,curing=.8,rcap=.45,wmin=.4,cmin=.2,fmax=.6),
 "F5":dict(strength=5.0,curing=.85,rcap=.6,wmin=0.0,cmin=0.0,fmax=.65),
 "REL":dict(rcap=.5,wmin=.7,cmin=.3,fmax=.5),
}
def row(**d):
    v=np.zeros(NV)
    for k,val in d.items(): v[IDX[k]]=val
    return v
def build(p):
    q=dict(BASE); q.update(p); p=q
    A=[];b=[];Ae=[];be=[]
    Ae.append(row(c=1,w=1,x1=1,x2=1,r=1,s=1)); be.append(MASS)
    cm=p['cmin']; A.append(row(x1=-(1-cm),x2=-(1-cm),r=-(1-cm),s=cm)); b.append(0)
    A.append(row(w=1,c=-p['wc'])); b.append(0)
    rc=p['rcap']; pen=1-0.1*rc if rc>0 else 1.0
    target=p['strength']+1.28*0.84
    if p['model']=="linear":
        A.append(row(c=-10.5*pen,w=5*pen)); b.append(-target-2.5*pen)
    else:  # Abrams: f = Aab / B^(w/c), calibrated f(0.70)=8.0  ->  w/c <= r*
        B=p['abrams_B']; Aab=8.0*B**0.70
        rstar=np.log(Aab*pen/target)/np.log(B)
        A.append(row(w=1,c=-rstar)); b.append(0)
    A.append(row(r=1-rc,x1=-rc,x2=-rc)); b.append(0)
    A.append(row(x2=0.9,x1=-0.1,r=-0.1)); b.append(0)
    fmn=p['fmin']; A.append(row(s=-(1-fmn),x1=fmn,x2=fmn,r=fmn)); b.append(0)
    fmx=p['fmax']; A.append(row(s=(1-fmx),x1=-fmx,x2=-fmx,r=-fmx)); b.append(0)
    k=8-2*p['curing']-p['absmax']; A.append(row(x1=k,x2=k,r=k+5)); b.append(0)
    # normalised scores (auxiliary, <=)
    A.append(row(zC=1,c=900/5000,w=20/5000,x1=73.4/5000,x2=43.8/5000,r=20/5000,s=35/5000)); b.append(1-(FIXED_COST-1000)/5000)
    ev,er=p['ef_vir'],p['ef_rec']
    A.append(row(zE=1,c=0.82/2.5,x1=ev/2.5,x2=ev/2.5,s=ev/2.5,r=er/2.5)); b.append(1-(FIXED_CO2-0.5)/2.5)
    Ae.append(row(w=1,c=-p['yopt'],dp=-1,dn=1)); be.append(0)
    A.append(row(eta=1,dp=p['ykoef'],dn=p['ykoef'])); b.append(1)
    A.append(row(zR=0.08,eta=-1)); b.append(-0.92)
    bounds=[(1.2,5),(p['wmin'],3),(0,20),(0,5),(0,10),(0,15),(0,1),(0,1),(0,1),(0,None),(0,None),(0,1)]
    return np.array(A),np.array(b),np.array(Ae),np.array(be),bounds,p
def outcome(x,p):
    c,w,x1,x2,r,s=x[:6]
    cost=900*c+20*w+73.4*x1+43.8*x2+20*r+35*s+FIXED_COST
    co2=0.82*c+p['ef_vir']*(x1+x2+s)+p['ef_rec']*r+FIXED_CO2
    eta=min(1.0,1-p['ykoef']*abs(w-p['yopt']*c))
    return np.array([1-(cost-1000)/5000,(eta-0.92)/0.08,1-(co2-0.5)/2.5]),dict(cost=cost,co2=co2,eta=eta)
def solve(wt,prof=None,extra=None,obj=None):
    A,b,Ae,be,bounds,p=build(prof or {})
    if extra is not None:
        A=np.vstack([A,extra[0]]); b=np.append(b,extra[1])
    cvec=np.zeros(NV)
    if obj is None:
        cvec[IDX['zC']],cvec[IDX['zR']],cvec[IDX['zE']]=-np.array(wt)
        cvec[IDX['zC']]-=1e-9; cvec[IDX['zR']]-=1e-9; cvec[IDX['zE']]-=1e-9   # keep aux scores tight
    else: cvec=obj
    res=linprog(cvec,A_ub=A,b_ub=b,A_eq=Ae,b_eq=be,bounds=bounds,method='highs')
    assert res.status==0, res.message
    return res.x,p
def decision(x):
    c,w,x1,x2,r,s=x[:6]; co=x1+x2+r
    return (round(c,3),round(100*r/co,1) if co>0 else 0.0)
def report(x,p):
    c,w,x1,x2,r,s=x[:6]; co=x1+x2+r
    z,o=outcome(x,p); rf=r/co
    pen=1-0.1*rf
    st=(-2.5+10.5*c-5*w)*pen
    return dict(cement=c,water=w,rec=100*rf,cost=o['cost'],co2=o['co2'],eta=o['eta'],strength=st,
                absorption=8-2*p['curing']+5*rf,z=z)
