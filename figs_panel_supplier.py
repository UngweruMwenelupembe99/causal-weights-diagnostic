import numpy as np, json, glob, pickle, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from dematel_data import *
from phi import phi
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.5,'pdf.fonttype':42,'hatch.linewidth':0.6})
OUT='figures/'
import openpyxl
wb=openpyxl.load_workbook('data/expert_matrices.xlsx',data_only=True)
E=np.array([[list(r) for r in ws.iter_rows(values_only=True)] for ws in wb.worksheets],float); P0,N0,_=PN(E.mean(0))
# --- S1, S2: bootstrap B=200, default_rng(42)
r=np.random.default_rng(42); idxs=[r.integers(0,15,15) for _ in range(200)]
for fn,rule,title in [('figS1_bootstrap_hard','hard','Hard threshold'),('figS2_bootstrap_soft','soft','Soft threshold ($\\beta=0.10$)')]:
    W=np.array([phi(*PN(E[i].mean(0))[:2],dim,rule=rule) for i in idxs]); w0=phi(P0,N0,dim,rule=rule)
    fig,axs=plt.subplots(1,3,figsize=(9,2.7),sharey=True)
    for k,(ax,t) in enumerate(zip(axs,['Cost weight $w_C$','Resource weight $w_R$','Environment weight $w_E$'])):
        ax.hist(W[:,k],bins=np.linspace(0,0.8,33),color='white',edgecolor='black',hatch='////',lw=0.6)
        ax.axvline(w0[k],color='black',ls='--',lw=1); ax.axvline(W[:,k].mean(),color='black',ls=':',lw=1.4)
        ax.set_title(t); ax.set_xlabel('Weight')
        for s in ['top','right']: ax.spines[s].set_visible(False)
    axs[0].set_ylabel('Resamples (of 200)')
    axs[0].plot([],[],color='black',ls='--',label='Full-panel weight'); axs[0].plot([],[],color='black',ls=':',lw=1.4,label='Bootstrap mean')
    axs[0].legend(frameon=False,fontsize=7); fig.suptitle(title,fontsize=9)
    fig.tight_layout(); fig.savefig(OUT+fn+'.pdf'); fig.savefig(OUT+fn+'.eps'); fig.savefig(OUT+fn+'.png',dpi=300); plt.close(fig)
# --- Figure 5: real-expert resampling
d=json.load(open('results/panel_real.json')); Ks=[4,5,10,15,20,30]
fig,axs=plt.subplots(1,3,figsize=(9,2.9),sharey=True)
for i,(ax,t) in enumerate(zip(axs,['Cost weight $w_C$','Resource weight $w_R$','Environment weight $w_E$'])):
    ax.plot(Ks,[d[f'hard_K{k}']['cv'][i] for k in Ks],'-o',color='black',ms=4,label='Hard threshold')
    ax.plot(Ks,[d[f'soft_K{k}']['cv'][i] for k in Ks],'--s',color='black',mfc='white',ms=4,label='Soft threshold ($\\beta=0.10$)')
    ax.set_title(t); ax.set_xlabel('Panel size $K$'); ax.set_xticks([4,10,15,20,30])
    for s in ['top','right']: ax.spines[s].set_visible(False)
axs[0].set_ylabel('Coefficient of variation (%)'); axs[0].legend(frameon=False,fontsize=7)
fig.tight_layout(); fig.savefig(OUT+'fig5_panel_size.pdf'); fig.savefig(OUT+'fig5_panel_size.eps'); fig.savefig(OUT+'fig5_panel_size.png',dpi=300); plt.close(fig)
# --- Figure 6: supplier family (rerun)
rows={}
for lev in ('loose','base','tight'):
    rows[lev]=[]
    for f in sorted(glob.glob(f'results/supplier2_{lev}_*.json')): rows[lev]+=json.load(open(f))['rows']
fig,axs=plt.subplots(1,2,figsize=(8.4,3.2))
mk={'loose':('o','white'),'base':('^','grey'),'tight':('s','black')}
for lev,rr in rows.items():
    m,f=mk[lev]; axs[0].scatter([x['margin'] for x in rr],[100*x['pert_hard'] for x in rr],marker=m,s=14,facecolor=f,edgecolor='black',lw=0.5,label=lev.capitalize())
axs[0].axvline(0.2,color='black',ls='--',lw=0.8); axs[0].set_xlabel(r'Stability margin $\mu(\mathbf{w}^{\Phi})$'); axs[0].set_ylabel('Perturbed weights giving\nthe $\\mathbf{w}^{\\Phi}$ supplier set (%)')
axs[0].legend(frameon=False,fontsize=7,title='Constraint level',title_fontsize=7); axs[0].set_title('(a) Agreement under four-expert noise',fontsize=9)
bp=axs[1].boxplot([[100*x['share'] for x in rows[l]] for l in ('loose','base','tight')],tick_labels=['Loose','Base','Tight'],patch_artist=True,widths=0.5,medianprops=dict(color='black'))
for b,h in zip(bp['boxes'],['','////','....']): b.set(facecolor='white',hatch=h)
axs[1].set_ylabel('Share of simplex in the\n$\\mathbf{w}^{\\Phi}$ region (%)'); axs[1].set_title('(b) Size of the $\\mathbf{w}^{\\Phi}$ region',fontsize=9)
for ax in axs:
    for s in ['top','right']: ax.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig(OUT+'fig6_supplier_family.pdf'); fig.savefig(OUT+'fig6_supplier_family.eps'); fig.savefig(OUT+'fig6_supplier_family.png',dpi=300); plt.close(fig)
# --- S5: exact regions of the thesis supplier instance
R=pickle.load(open('results/sa_regions.pkl','rb'))
S3=np.sqrt(3)/2
def xy(a,b): wE=1-a-b; return (b+0.5*wE,S3*wE)
la={}
for l,a in zip(R['L'],R['areas']): la[l]=la.get(l,0)+a
order=[k for k,v in sorted(la.items(),key=lambda kv:-kv[1]) if v>1e-9]
num={k:i+1 for i,k in enumerate(order)}
H=['////','....','xxxx','\\\\\\\\','++++','oo']
fig,ax=plt.subplots(figsize=(7.2,5.4))
ax.plot([0,1,0.5,0],[0,0,S3,0],color='black',lw=0.9)
for j,c in enumerate(R['cells']):
    if R['areas'][j]<=1e-12: continue
    k=R['L'][j]; i=num[k]-1
    ax.add_patch(Polygon([xy(*v) for v in c],closed=True,facecolor='white',edgecolor='black',lw=0.5,hatch=H[i] if i<len(H) else ''))
# labels at area-weighted centroid of each set (largest cell)
for k in order:
    if la[k]<0.015: continue
    cells=[(R['areas'][j],R['cells'][j]) for j in range(len(R['cells'])) if R['L'][j]==k and R['areas'][j]>0]
    a,c=max(cells,key=lambda t:t[0]); cx=np.mean([xy(*v)[0] for v in c]); cy=np.mean([xy(*v)[1] for v in c])
    if num[k]==1: cy-=0.09
    ax.text(cx,cy,str(num[k]),ha='center',va='center',fontsize=8,bbox=dict(boxstyle='round,pad=0.15',fc='white',ec='black',lw=0.5))
w=phi(*PN(E.mean(0))[:2],dim) # placeholder not used
from goncu import P as GP,N as GN,dmap
wphi=phi(GP,GN,dmap); p=xy(wphi[0],wphi[1]); ax.scatter(*p,marker='*',s=170,facecolor='white',edgecolor='black',lw=1,zorder=6)
ax.text(-0.02,-0.06,'$w_C=1$',ha='center'); ax.text(1.02,-0.06,'$w_R=1$',ha='center'); ax.text(0.5,S3+0.03,'$w_E=1$',ha='center')
leg='\n'.join(f"{num[k]:>2}  {'+'.join(k)}  ({100*la[k]:.1f}%)" for k in order if la[k]>=0.015)
leg+=f"\n     {sum(1 for k in order if la[k]<0.015)} further sets, each < 1.5%"
ax.text(1.05,S3,leg,va='top',ha='left',fontsize=7,family='DejaVu Sans Mono')
ax.set_aspect('equal'); ax.axis('off'); ax.set_xlim(-0.05,1.75)
fig.tight_layout(); fig.savefig(OUT+'figS5_supplier_instance.pdf',bbox_inches='tight'); fig.savefig(OUT+'figS5_supplier_instance.eps',bbox_inches='tight'); fig.savefig(OUT+'figS5_supplier_instance.png',dpi=250,bbox_inches='tight'); plt.close(fig)
print('ok', len(order), sum(1 for k in order if la[k]>=0.015))
