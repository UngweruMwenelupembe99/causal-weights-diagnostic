import numpy as np, json, glob, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from block import *
from regions import *
from run_block_regions import make_solver
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.5,'pdf.fonttype':42,'hatch.linewidth':0.6})
OUT='figures/'
S3=np.sqrt(3)/2
def xy(a,b): wE=1-a-b; return (b+0.5*wE, S3*wE)       # (w_C, w_R) -> plot coords
wphi=np.array([0.3835,0.4534,0.1631])
HATCH=['','////','....','xxxx','\\\\\\\\']
def frame(ax,title=None):
    ax.plot([0,1,0.5,0],[0,0,S3,0],color='black',lw=0.9)
    ax.text(-0.02,-0.06,'$w_C=1$',ha='center'); ax.text(1.02,-0.06,'$w_R=1$',ha='center'); ax.text(0.5,S3+0.03,'$w_E=1$',ha='center')
    ax.set_aspect('equal'); ax.axis('off')
    if title: ax.set_title(title,fontsize=9)
def draw(ax,prof,title=None,legend=True,tied_edge=False):
    res=decompose(make_solver(prof)); frame(ax,title)
    la=label_area(res); order=list(la.keys()); handles=[]
    for j,c in enumerate(res['cells']):
        if res['areas'][j]<=1e-9: continue
        h=HATCH[order.index(res['L'][j])%len(HATCH)]
        ax.add_patch(Polygon([xy(*v) for v in c],closed=True,facecolor='white',edgecolor='black',hatch=h,lw=0.6))
    for i,lab in enumerate(order):
        handles.append(plt.Rectangle((0,0),1,1,facecolor='white',edgecolor='black',hatch=HATCH[i%len(HATCH)],
            label=f'{lab[0]:.3f} kg cement, {lab[1]:.0f}% recycled ({100*la[lab]:.1f}%)'))
    if tied_edge:
        ax.plot([1,0.5],[0,S3],color='black',lw=2.4,ls=(0,(2,1.5)))
        handles.append(plt.Line2D([],[],color='black',lw=2.4,ls=(0,(2,1.5)),label='$w_C=0$: recycled share tied'))
    p=xy(wphi[0],wphi[1]); ax.scatter(*p,marker='*',s=150,facecolor='white',edgecolor='black',lw=1,zorder=5)
    handles.append(plt.Line2D([],[],marker='*',ls='',markersize=11,markerfacecolor='white',markeredgecolor='black',label=r'$\mathbf{w}^{\Phi}$'))
    if legend: ax.legend(handles=handles,loc='upper center',bbox_to_anchor=(0.5,-0.02),frameon=False,fontsize=7.5)
    return res
# Figure 3 and 4
for fn,prof,tie in [('fig3_regions_base',PROFILES['F1'],True),('fig4_regions_relaxed',PROFILES['REL'],True)]:
    fig,ax=plt.subplots(figsize=(4.4,4.3)); draw(ax,prof,tied_edge=tie)
    if fn=='fig4_regions_relaxed':
        a=np.array([0.0224,-0.371,0.0447]); pts=[]
        for P,Q in [((1,0,0),(0,1,0)),((0,1,0),(0,0,1)),((0,0,1),(1,0,0))]:
            P=np.array(P,float);Q=np.array(Q,float); fp,fq=a@P,a@Q
            if fp*fq<0: s=fp/(fp-fq); pts.append(P+s*(Q-P))
        X=[xy(p[0],p[1]) for p in pts]; ax.plot([X[0][0],X[1][0]],[X[0][1],X[1][1]],color='black',lw=1.2,ls='--')
    fig.tight_layout(); fig.savefig(OUT+fn+'.pdf',bbox_inches='tight'); fig.savefig(OUT+fn+'.eps',bbox_inches='tight'); fig.savefig(OUT+fn+'.png',dpi=300,bbox_inches='tight'); plt.close(fig)
# Supplementary S3: profiles F2..F5 ; S4: emissions
fig,axs=plt.subplots(1,4,figsize=(12,3.9))
for ax,k in zip(axs,['F2','F3','F4','F5']): draw(ax,PROFILES[k],title=k,tied_edge=True)
fig.tight_layout(); fig.savefig(OUT+'figS3_regions_profiles.pdf',bbox_inches='tight'); fig.savefig(OUT+'figS3_regions_profiles.eps',bbox_inches='tight'); fig.savefig(OUT+'figS3_regions_profiles.png',dpi=200,bbox_inches='tight'); plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(8,4.4))
for ax,(t,pr) in zip(axs,[('Central haulage',dict(PROFILES['REL'],ef_vir=0.0088,ef_rec=0.0119)),('High haulage',dict(PROFILES['REL'],ef_vir=0.0088,ef_rec=0.0175))]):
    draw(ax,pr,title=t)
fig.tight_layout(); fig.savefig(OUT+'figS4_regions_emissions.pdf',bbox_inches='tight'); fig.savefig(OUT+'figS4_regions_emissions.eps',bbox_inches='tight'); fig.savefig(OUT+'figS4_regions_emissions.png',dpi=200,bbox_inches='tight'); plt.close(fig)
