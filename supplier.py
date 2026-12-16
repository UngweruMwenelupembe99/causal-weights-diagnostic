"""Synthetic supplier-allocation family (structure as in the thesis's second application):
10 suppliers x 3 products, demand met exactly, capacities, minimum lot, 2..Smax suppliers,
<= 60% of any product from one supplier, volume-weighted quality floor, budget.
Objectives: cost (min), volume-weighted resource score, volume-weighted social-environmental score,
normalised with the payoff table of the three single-objective optima."""
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
NS,NP=10,3
LEVELS={"loose":dict(smax=6,qfloor=60,capf=(0.7,1.0),budf=1.6),
        "base": dict(smax=4,qfloor=70,capf=(0.3,0.7),budf=1.4),
        "tight":dict(smax=3,qfloor=75,capf=(0.25,0.5),budf=1.25)}
def instance(seed,level="base"):
    L=LEVELS[level]; g=np.random.default_rng(seed)
    d=np.array([1000.,800.,600.]); t=g.uniform(0,1,NS); u=g.uniform(0,1,NS)
    base=np.array([100.,60.,40.])
    cost=base[None,:]*(0.8+0.5*t[:,None]+0.1*g.standard_normal((NS,NP)))
    q=np.clip(55+40*t+5*g.standard_normal(NS),30,100)
    dl=np.clip(55+30*t+15*u+8*g.standard_normal(NS),30,100)
    te=np.clip(50+35*t+10*g.standard_normal(NS),30,100)
    res=(q+dl+te)/3
    env=np.clip(45+45*(0.5*t+0.5*g.uniform(0,1,NS))+5*g.standard_normal(NS),20,100)
    cap=d[None,:]*g.uniform(*L['capf'],(NS,NP))
    fixed=g.uniform(2000,8000,NS)
    return dict(d=d,cost=cost,q=q,res=res,env=env,cap=cap,fixed=fixed,L=L)
def build(I):
    nx=NS*NP; nv=nx+NS
    def xi(s,p): return s*NP+p
    A=[];lb=[];ub=[]
    for p in range(NP):               # demand
        r=np.zeros(nv); r[[xi(s,p) for s in range(NS)]]=1; A.append(r); lb.append(I['d'][p]); ub.append(I['d'][p])
    for s in range(NS):
        for p in range(NP):           # capacity and 60% share, linked to y
            r=np.zeros(nv); r[xi(s,p)]=1; r[nx+s]=-min(I['cap'][s,p],0.6*I['d'][p]); A.append(r); lb.append(-np.inf); ub.append(0)
        r=np.zeros(nv); r[[xi(s,p) for p in range(NP)]]=1; r[nx+s]=-0.05*I['d'].sum(); A.append(r); lb.append(0); ub.append(np.inf)  # min lot
    r=np.zeros(nv); r[nx:]=1; A.append(r); lb.append(2); ub.append(I['L']['smax'])
    r=np.zeros(nv)
    for s in range(NS):
        for p in range(NP): r[xi(s,p)]=I['q'][s]-I['L']['qfloor']
    A.append(r); lb.append(0); ub.append(np.inf)
    cvec=np.zeros(nv)
    for s in range(NS):
        for p in range(NP): cvec[xi(s,p)]=I['cost'][s,p]
    cvec[nx:]=I['fixed']
    rv=np.zeros(nv); ev=np.zeros(nv)
    for s in range(NS):
        for p in range(NP): rv[xi(s,p)]=I['res'][s]/I['d'].sum(); ev[xi(s,p)]=I['env'][s]/I['d'].sum()
    return np.array(A),np.array(lb),np.array(ub),cvec,rv,ev,nx,nv
class Model:
    def __init__(self,I):
        self.I=I; A,lb,ub,c,rv,ev,nx,nv=build(I); self.A,self.lb,self.ub=A,lb,ub
        self.c,self.rv,self.ev,self.nx,self.nv=c,rv,ev,nx,nv
        self.integ=np.r_[np.zeros(nx),np.ones(NS)]
        self.bounds=Bounds(np.zeros(nv),np.r_[np.full(nx,np.inf),np.ones(NS)])
        # budget from cost-only optimum
        x=self._solve(c,None); cmin=c@x
        self.budget=cmin*I['L']['budf']
        xs=[x,self._solve(-rv,None),self._solve(-ev,None)]
        F=np.array([[c@v,rv@v,ev@v] for v in xs])
        self.best=np.array([F[:,0].min(),F[:,1].max(),F[:,2].max()])
        self.worst=np.array([F[:,0].max(),F[:,1].min(),F[:,2].min()])
        self.feasible=True
    def _solve(self,obj,budget):
        A,lb,ub=self.A,self.lb,self.ub
        if budget is not None:
            A=np.vstack([A,self.c]); lb=np.r_[lb,-np.inf]; ub=np.r_[ub,budget]
        r=milp(obj,constraints=LinearConstraint(A,lb,ub),integrality=self.integ,bounds=self.bounds,
               options=dict(mip_rel_gap=1e-9,time_limit=30))
        if r.status!=0: raise RuntimeError(r.message)
        return r.x
    def z(self,x):
        v=np.array([self.c@x,self.rv@x,self.ev@x]); rng=np.where(self.worst!=self.best,self.worst-self.best,1)
        return np.array([(self.worst[0]-v[0])/rng[0]*-1*-1 if False else (self.worst[0]-v[0])/(self.worst[0]-self.best[0] or 1),
                         (v[1]-self.worst[1])/(self.best[1]-self.worst[1] or 1),
                         (v[2]-self.worst[2])/(self.best[2]-self.worst[2] or 1)])
    def solver(self,w):
        sc=np.array([1/(self.worst[0]-self.best[0] or 1),1/(self.best[1]-self.worst[1] or 1),1/(self.best[2]-self.worst[2] or 1)])
        obj=w[0]*sc[0]*self.c - w[1]*sc[1]*self.rv - w[2]*sc[2]*self.ev
        x=self._solve(obj,self.budget)
        lab=tuple(int(s) for s in np.where(x[self.nx:]>0.5)[0])
        return self.z(x),lab
