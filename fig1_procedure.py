import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':7.6,'pdf.fonttype':42})
fig,ax=plt.subplots(figsize=(7.0,5.6)); ax.set_xlim(0,10); ax.set_ylim(0,10); ax.axis('off')
def box(x,y,w,h,t,ls='-',r=True):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.06' if r else 'square,pad=0.04',fc='white',ec='black',lw=0.9,ls=ls))
    ax.text(x+w/2,y+h/2,t,ha='center',va='center')
def dia(cx,cy,w,h,t):
    ax.add_patch(Polygon([(cx-w/2,cy),(cx,cy+h/2),(cx+w/2,cy),(cx,cy-h/2)],closed=True,fc='white',ec='black',lw=0.9))
    ax.text(cx,cy,t,ha='center',va='center')
def arr(x1,y1,x2,y2,t=None,ls='-',dx=0.1,dy=0.0):
    ax.annotate('',xy=(x2,y2),xytext=(x1,y1),arrowprops=dict(arrowstyle='->',lw=0.9,ls=ls,color='black'))
    if t: ax.text((x1+x2)/2+dx,(y1+y2)/2+dy,t,fontsize=7.4)
box(0.2,8.7,4.6,1.0,'Step 1. Build the weighted-sum model\nwith fixed normalisation bounds')
box(0.2,7.0,4.6,1.1,'Step 2. Ideal-point test (four solves):\nthree single-objective optima and the centre\nof the simplex (Proposition 2)')
dia(2.5,5.45,3.6,1.6,'Does the centre solution\nattain all three optima?')
box(5.4,4.95,4.4,1.0,'Weights cannot change the decision.\nReport the certificate; work on the\nbinding constraints instead.',r=False)
box(0.2,3.25,4.6,1.0,'Step 3. Exact decision regions\n(vertex-verified decomposition)')
box(0.2,1.65,4.6,1.0,'Step 4. Elicit weights: DEMATEL, then the\n$\\Phi$ protocol (soft threshold by default)',ls='--')
box(0.2,0.05,4.6,1.0,'Step 5. Locate $\\mathbf{w}^{\\Phi}$ and its alternatives;\ncompute share $\\pi$ and margin $\\mu$')
dia(7.5,2.2,3.7,1.5,'Is $\\mu \\geq 0.2$ and do the\nalternatives agree?')
box(5.4,0.05,4.4,1.0,'Robust: report $\\pi$, $\\mu$ and agreement.\nOtherwise: report every derivation choice\nand its decision; consider more experts.',r=False)
arr(2.5,8.7,2.5,8.1); arr(2.5,7.0,2.5,6.25); arr(4.3,5.45,5.4,5.45,'yes',dy=0.1)
arr(2.5,4.65,2.5,4.25,'no'); arr(2.5,3.25,2.5,2.65); arr(2.5,1.65,2.5,1.05,ls='--')
arr(4.8,0.55,5.65,1.75); arr(7.5,1.45,7.5,1.05)
fig.tight_layout(); fig.savefig('figures/fig1_procedure.pdf'); fig.savefig('figures/fig1_procedure.eps'); fig.savefig('figures/fig1_procedure.eps'); fig.savefig('figures/fig1_procedure.png',dpi=300)
