import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'pdf.fonttype':42})
OUT='figures/'
# ---------- Figure 2: prominence-relation diagram (numbered points = Table 1 rows)
F=[(5.239,1.108,1),(4.601,0.217,1),(7.411,0.193,1),(5.378,0.167,1),(5.580,0.137,1),(1.183,-0.008,0),
(4.773,-0.082,0),(5.741,-0.136,0),(5.701,-0.146,0),(6.708,-0.161,0),(5.476,-0.220,0),(7.116,-0.302,0),(5.799,-0.377,0),(5.445,-0.389,0)]
fig,ax=plt.subplots(figsize=(6.0,4.0))
off={1:(6,-3),2:(-11,3),3:(6,-3),4:(-3,6),5:(6,-4),6:(6,-3),7:(6,-3),8:(5,3),9:(-12,-3),10:(6,-3),11:(-14,-3),12:(6,-3),13:(6,-3),14:(-14,-4)}
for k,(p,r,s) in enumerate(F,1):
    ax.scatter(p,r,marker='o',s=36,facecolors='black' if s else 'white',edgecolors='black',zorder=3)
    ax.annotate(str(k),(p,r),xytext=off[k],textcoords='offset points',fontsize=8)
ax.axhline(0,color='black',lw=0.8,ls='-')
ax.axhline(0.05,color='black',lw=0.8,ls='--')
ax.text(1.0,0.075,r'dashed line: selection threshold $\delta=0.05$',fontsize=7.5)
ax.set_xlabel('Prominence $P_i = r_i + c_i$'); ax.set_ylabel('Relation $N_i = r_i - c_i$')
ax.set_xlim(0.8,8.0); ax.set_ylim(-0.5,1.25)
ax.scatter([],[],marker='o',facecolors='black',edgecolors='black',label='Selected net cause ($N_i>\\delta$)')
ax.scatter([],[],marker='o',facecolors='white',edgecolors='black',label='Not selected')
ax.legend(loc='upper left',frameon=False,fontsize=8)
for sp in ['top','right']: ax.spines[sp].set_visible(False)
fig.tight_layout(); fig.savefig(OUT+'fig2_prominence_relation.pdf'); fig.savefig(OUT+'fig2_prominence_relation.eps'); fig.savefig(OUT+'fig2_prominence_relation.png',dpi=300)
