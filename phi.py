import numpy as np
from dematel_data import names, dim, PN
DIMS=["C","R","E"]
def phi(P,N,dmap,delta=0.05,rule="hard",beta=0.10,agg="sum"):
    P=np.asarray(P);N=np.asarray(N); dmap=np.asarray(dmap)
    if rule=="hard": s=(N>delta).astype(float)
    elif rule=="soft": s=1/(1+np.exp(-(N-delta)/beta))
    elif rule=="all": s=np.ones_like(N)
    S=np.zeros(3)
    for k,d in enumerate(DIMS):
        m=dmap==d; sel=m&(s>0.5) if rule=="hard" else m
        if agg=="sum": S[k]=(s[m]*P[m]).sum()
        elif agg=="mean": S[k]=(s[m]*P[m]).sum()/max(sel.sum(),1)
        elif agg=="max": S[k]=(s[m]*P[m]).max() if m.any() else 0
        elif agg=="size": S[k]=(s[m]*P[m]).sum()/m.sum()
    return S/S.sum()
