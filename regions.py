"""Exact decision regions for a weighted-sum model with three objectives.
solver(w) -> (f, label): f = objective vector (to be maximised), label = decision identifier.
Algorithm: grow a candidate outcome set until every vertex of every candidate region is verified,
i.e. the true optimal value V(w) equals max_k w.f_k there. Because V is convex and piecewise linear,
agreement at all vertices implies agreement on each region (exact decomposition)."""
import numpy as np
TRI=[(1.0,0.0),(0.0,1.0),(0.0,0.0)]     # (w_C, w_R); w_E = 1 - w_C - w_R
def w3(a,b): return np.array([a,b,1-a-b])
def clip(poly,coef):
    """keep points with g(a,b)=coef[0]*a+coef[1]*b+coef[2] >= 0"""
    out=[]; n=len(poly)
    if n==0: return out
    for i in range(n):
        P=poly[i]; Q=poly[(i+1)%n]
        gp=coef[0]*P[0]+coef[1]*P[1]+coef[2]; gq=coef[0]*Q[0]+coef[1]*Q[1]+coef[2]
        if gp>=-1e-12: out.append(P)
        if (gp>=-1e-12)!=(gq>=-1e-12):
            t=gp/(gp-gq); out.append((P[0]+t*(Q[0]-P[0]),P[1]+t*(Q[1]-P[1])))
    return out
def area(poly):
    if len(poly)<3: return 0.0
    a=0.0
    for i in range(len(poly)):
        x1,y1=poly[i]; x2,y2=poly[(i+1)%len(poly)]; a+=x1*y2-x2*y1
    return abs(a)/2
def halfplane(fk,fj):
    d=fk-fj   # w.d >= 0 with w=(a,b,1-a-b)
    return (d[0]-d[2], d[1]-d[2], d[2])
def cell(k,F):
    poly=list(TRI)
    for j in range(len(F)):
        if j!=k: poly=clip(poly,halfplane(F[k],F[j]))
    return poly
def decompose(solver,init_step=0.25,tol=1e-7,maxit=60):
    F=[];L=[];nsolve=0
    def add(f,l):
        for g in F:
            if np.allclose(g,f,atol=1e-9): return False
        F.append(f); L.append(l); return True
    n=int(round(1/init_step))
    pts=[(i*init_step,j*init_step) for i in range(n+1) for j in range(n+1-i)]+[(1/3,1/3)]
    for a,b in pts:
        f,l=solver(w3(a,b)); nsolve+=1; add(f,l)
    checked=set()
    for it in range(maxit):
        new=False
        for k in range(len(F)):
            for v in cell(k,F):
                key=(round(v[0],10),round(v[1],10))
                if key in checked: continue
                checked.add(key)
                w=w3(*v); best=max(w@g for g in F)
                f,l=solver(w); nsolve+=1
                if w@f>best+tol:
                    add(f,l); new=True
        if not new: break
    cells=[cell(k,F) for k in range(len(F))]
    return dict(F=F,L=L,cells=cells,areas=[2*area(c) for c in cells],nsolve=nsolve)
def dist_point_seg(w,P,Q):
    P=w3(*P);Q=w3(*Q); d=Q-P; t=np.clip((w-P)@d/(d@d),0,1) if d@d>0 else 0
    return np.linalg.norm(w-(P+t*d))
def on_simplex_edge(P,Q,eps=1e-9):
    for g in (lambda v:v[0], lambda v:v[1], lambda v:1-v[0]-v[1]):
        if abs(g(P))<eps and abs(g(Q))<eps: return True
    return False
def label_area(res):
    out={}
    for l,a in zip(res['L'],res['areas']):
        out[l]=out.get(l,0)+a
    return {k:v for k,v in sorted(out.items(),key=lambda kv:-kv[1]) if v>1e-9}
def locate(res,w):
    vals=[w@f for f in res['F']]; k=int(np.argmax(vals)); return k
def margin(res,w,edge_tied=None):
    """distance from w to the nearest boundary across which the decision LABEL changes.
    edge_tied(P,Q)->bool says whether a simplex edge segment leaves the decision undetermined."""
    k=locate(res,w); lab=res['L'][k]
    best=np.inf
    for j,c in enumerate(res['cells']):
        if res['L'][j]!=lab or res['areas'][j]<=1e-12: continue
        n=len(c)
        for i in range(n):
            P,Q=c[i],c[(i+1)%n]
            if on_simplex_edge(P,Q):
                if edge_tied is None or not edge_tied(P,Q): continue
            else:
                # interior edge: is the neighbour across it a different label?
                if abs(Q[0]-P[0])+abs(Q[1]-P[1])<1e-12: continue
                mid=((P[0]+Q[0])/2,(P[1]+Q[1])/2); nrm=np.array([-(Q[1]-P[1]),Q[0]-P[0]])
                nrm=nrm/np.linalg.norm(nrm)*1e-6
                cand=[(mid[0]+nrm[0],mid[1]+nrm[1]),(mid[0]-nrm[0],mid[1]-nrm[1])]
                labs=set(res['L'][locate(res,w3(*q))] for q in cand)
                if labs=={lab}: continue
            best=min(best,dist_point_seg(w,P,Q))
    return best
