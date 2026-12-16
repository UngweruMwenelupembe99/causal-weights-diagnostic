import numpy as np, json
from dematel_data import *
from phi import phi
import openpyxl
wb=openpyxl.load_workbook('data/expert_matrices.xlsx',data_only=True)
E=np.array([[list(r) for r in ws.iter_rows(values_only=True)] for ws in wb.worksheets],float); P0,N0,_=PN(E.mean(0)); ref=set(np.where(N0>0.05)[0])
rng=np.random.default_rng(2026); res={}
Ps4=[];Ns4=[]
for K in (4,5,10,15,20,30):
    for rule in ('hard','soft'):
        W=[];Z=0;Sd=0
        r2=np.random.default_rng(2026+K)  # same panels for both rules
        for _ in range(1000):
            idx=r2.integers(0,15,K); P,N,_=PN(E[idx].mean(0))
            w=phi(P,N,dim,rule=rule); W.append(w); Z+=(w<1e-12).any(); Sd+=set(np.where(N>0.05)[0])!=ref
            if K==4 and rule=='hard': Ps4.append(P); Ns4.append(N)
        W=np.array(W); np.save(f'results/Wr_{rule}_K{K}.npy',W)
        res[f'{rule}_K{K}']=dict(cv=np.round(100*W.std(0,ddof=1)/W.mean(0),1).tolist(),p_zero=round(Z/1000,3),p_setdiff=round(Sd/1000,3))
        print(K,rule,res[f'{rule}_K{K}'])
Ps4=np.array(Ps4);Ns4=np.array(Ns4)
sdN=float(Ns4.std(0,ddof=1).mean()); rsdP=float((Ps4.std(0,ddof=1)/Ps4.mean(0)).mean())
print('K=4 real-resampling: mean SD(N)',round(sdN,3),'mean rel SD(P)',round(rsdP,3))
res['k4_sdN']=sdN; res['k4_rsdP']=rsdP
json.dump(res,open('results/panel_real.json','w'),indent=1)
