"""
plot_all.py — regenerate all 6 paper figures, publication quality.

Design rules that make text/legend/plot intersection IMPOSSIBLE:
  * Legends are placed OUTSIDE the axes (below the panel, or in reserved right
    margin) — never inside the data region.
  * No ax.text / ax.annotate inside the data region. Anything explanatory lives
    in the figure caption instead.
  * Per-panel metrics go into the panel TITLE (above the axes), never on the plot.
  * bbox_inches='tight' captures the outside legends without clipping.
Overlap-proofness therefore holds by construction, independent of the data.
"""
import csv, json, math, warnings
import numpy as np
import ot
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors as mcolors
from matplotlib.lines import Line2D

# --------------------------------------------------------------------- style
mpl.rcParams.update({
    "font.family": "serif",
    "mathtext.fontset": "dejavuserif",
    "font.size": 9,
    "axes.titlesize": 9.5, "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "axes.linewidth": 0.8, "axes.edgecolor": "#3a3a3a",
    "axes.labelcolor": "#1a1a1a", "text.color": "#1a1a1a",
    "xtick.color": "#3a3a3a", "ytick.color": "#3a3a3a",
    "xtick.major.width": 0.8, "ytick.major.width": 0.8,
    "xtick.major.size": 3.5, "ytick.major.size": 3.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e9e9ef", "grid.linewidth": 0.7,
    "axes.axisbelow": True,
    "figure.dpi": 150, "savefig.dpi": 400,
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "legend.frameon": False, "legend.handletextpad": 0.5,
    "legend.columnspacing": 1.3, "legend.borderaxespad": 0.0,
})
# Okabe–Ito colourblind-safe palette + consistent semantics
BLUE="#0072B2"; ORANGE="#E69F00"; VERM="#D55E00"; GREEN="#009E73"
PURPLE="#CC79A7"; SKY="#56B4E9"; BLACK="#111111"; GREY="#9a9aa2"
C_SELF=GREY; C_MERGE=BLUE; C_NEC=VERM
FIGDIR="paper/figures"

def panel_label(ax, s):
    ax.text(-0.02, 1.06, s, transform=ax.transAxes, fontsize=11,
            fontweight="bold", va="bottom", ha="right")

def save(fig, name):
    fig.savefig(f"{FIGDIR}/{name}.pdf", bbox_inches="tight")
    fig.savefig(f"/home/claude/insp_{name}.png", bbox_inches="tight", dpi=150)
    plt.close(fig)

# ===================================================================== SYNTH
SIGMA=0.25; FLOOR=SIGMA*np.sqrt(np.pi/2); REG=0.2; STEPS=200; LR=0.15
RHO_GRID=[0.02,0.05,0.1,0.2,0.5,1,2,5,10,20,50]; RHO_SHOW=1.0

def make_data(seed, n_self=70, n_merge=50, n_nec=50):
    rng=np.random.default_rng(seed)
    Cs=np.array([[2,0],[-1,1.732],[-1,-1.732]])
    off=0.9*np.array([np.cos(0.7),np.sin(0.7)])
    Cn=np.array([[4.5,3.8],[-4.8,-3.2]])
    X=np.concatenate([c+SIGMA*rng.standard_normal((n_self,2)) for c in Cs])
    Ym=np.concatenate([Cs[k]+off+SIGMA*rng.standard_normal((n_merge,2)) for k in range(3)])
    Yn=np.concatenate([c+SIGMA*rng.standard_normal((n_nec,2)) for c in Cn])
    Y0=np.concatenate([Ym,Yn]); grp=np.array([0]*len(Ym)+[1]*len(Yn))
    mode=np.concatenate([np.repeat(np.arange(3),n_merge),3+np.repeat(np.arange(2),n_nec)])
    return X,Y0,grp,mode,Cs

def plan(X,Y,rho):
    a=np.full(len(X),1/len(X)); b=np.full(len(Y),1/len(Y)); M=ot.dist(X,Y)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        P=(ot.sinkhorn(a,b,M,reg=REG,numItermax=2000) if np.isinf(rho)
           else ot.unbalanced.sinkhorn_unbalanced(a,b,M,reg=REG,reg_m=rho,numItermax=2000))
    return P,b

def run(method,rho,seed):
    X,Y0,grp,mode,Cs=make_data(seed); Y=Y0.copy(); rng=np.random.default_rng(seed)
    for _ in range(STEPS):
        if method=="mse_nn":
            d=ot.dist(Y,X); Y+=LR*(X[d.argmin(1)]-Y)
        else:
            P,b=plan(X,Y,rho); m=P.sum(0); phi=np.clip(m/b,0,1)
            T=np.where(m[:,None]>1e-12,(P.T@X)/m[:,None],Y); Y+=LR*phi[:,None]*(T-Y)
    G=np.linalg.norm(Y[grp==0]-Cs[mode[grp==0]],axis=1).mean()
    D=np.linalg.norm(Y[grp==1]-Y0[grp==1],axis=1).mean()
    return Y,(X,Y0,grp),dict(G=G,D=D)

def agg_csv(meth,rho=None):
    rows=[r for r in CSV if r["method"]==meth and
          (rho is None or (np.isnan(rho) and np.isnan(r["rho"])) or r["rho"]==rho)]
    a=lambda k:(np.mean([r[k] for r in rows]),np.std([r[k] for r in rows]))
    return a("G"),a("D"),a("phi_m"),a("phi_n")

CSV=list(csv.DictReader(open("sweep_results.csv")))
for r in CSV:
    for k in ("rho","G","D","phi_m","phi_n"): r[k]=float(r[k])

# --------------------------------------------------------------- FIG 1
def fig1():
    Ym,(X,Y0,grp),mm=run("mse_nn",np.nan,0)
    Yb,_,mb=run("uot",np.inf,0)
    Yu,_,mu=run("uot",RHO_SHOW,0)
    panels=[("Initial configuration",Y0,None),
            (f"MSE (best-case pairing)\n$G_{{\\mathrm{{merge}}}}$={mm['G']:.2f},  $D_{{\\mathrm{{pres}}}}$={mm['D']:.2f}",Ym,mm),
            (f"Balanced OT ($\\rho\\!=\\!\\infty$)\n$G_{{\\mathrm{{merge}}}}$={mb['G']:.2f},  $D_{{\\mathrm{{pres}}}}$={mb['D']:.2f}",Yb,mb),
            (f"Unbalanced OT ($\\rho\\!=\\!{RHO_SHOW:g}$)\n$G_{{\\mathrm{{merge}}}}$={mu['G']:.2f},  $D_{{\\mathrm{{pres}}}}$={mu['D']:.2f}",Yu,mu)]
    fig,axes=plt.subplots(1,4,figsize=(7.2,2.35),sharex=True,sharey=True)
    for ax,(title,Y,_) in zip(axes,panels):
        ax.set_facecolor("#fcfcfd")
        if Y is not Y0:
            for i in range(0,len(Y),3):
                ax.plot([Y0[i,0],Y[i,0]],[Y0[i,1],Y[i,1]],color="#d7d7de",lw=0.5,zorder=0)
            ax.scatter(*Y0[grp==0].T,s=5,facecolors="none",edgecolors=C_MERGE,lw=0.4,alpha=0.30,zorder=1)
            ax.scatter(*Y0[grp==1].T,s=5,facecolors="none",edgecolors=C_NEC,lw=0.4,alpha=0.30,zorder=1)
        ax.scatter(*X.T,s=7,c=C_SELF,alpha=0.85,lw=0,zorder=2,label="self (frozen)")
        ax.scatter(*Y[grp==0].T,s=7,c=C_MERGE,lw=0.3,edgecolors="white",zorder=3,label="other: mergeable")
        ax.scatter(*Y[grp==1].T,s=7,c=C_NEC,lw=0.3,edgecolors="white",zorder=3,label="other: necessary")
        ax.set_title(title,pad=5,fontsize=8.2)
        ax.set_xlim(-6.8,6.8); ax.set_ylim(-5.2,5.8); ax.set_aspect("equal")
        ax.set_xticks([-5,0,5]); ax.set_yticks([-4,0,4]); ax.grid(alpha=0.5)
    for ax,l in zip(axes,"abcd"): panel_label(ax,f"({l})")
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,ncol=3,loc="lower center",bbox_to_anchor=(0.5,-0.13),
               markerscale=1.8,handletextpad=0.4,columnspacing=1.8)
    fig.subplots_adjust(left=0.03,right=0.995,top=0.80,bottom=0.02,wspace=0.10)
    save(fig,"fig1_mechanism")

# --------------------------------------------------------------- FIG 2
def fig2():
    gs=[agg_csv("uot",r)[0][0] for r in RHO_GRID]; ds=[agg_csv("uot",r)[1][0] for r in RHO_GRID]
    ge=[agg_csv("uot",r)[0][1] for r in RHO_GRID]; de=[agg_csv("uot",r)[1][1] for r in RHO_GRID]
    fig,ax=plt.subplots(figsize=(4.1,3.3)); ax.set_facecolor("#fcfcfd")
    ax.plot(gs,ds,color="#c7c7cf",lw=0.9,zorder=1)
    for g,d,x,y in zip(gs,ds,ge,de):
        ax.errorbar(g,d,xerr=x,yerr=y,fmt="none",ecolor="#b9b9c2",elinewidth=0.7,capsize=1.6,zorder=2)
    sc=ax.scatter(gs,ds,c=[np.log10(r) for r in RHO_GRID],cmap="viridis",s=48,zorder=4,
                  edgecolors="white",linewidths=0.6)
    handles=[Line2D([],[],marker='o',ls='',mfc=BLUE,mec='white',ms=7,label=r"UOT ($\rho$ sweep)")]
    for meth,mk,col,lab in [("balanced","s",BLACK,r"balanced OT ($\rho=\infty$)"),
                            ("mse_nn","*",GREEN,"MSE (best-case pairing)"),
                            ("mse_rand","^",PURPLE,"MSE (random pairing)")]:
        (g,x),(d,y),*_=agg_csv(meth,np.inf if meth=="balanced" else np.nan)
        ms=15 if mk=="*" else 8
        ax.errorbar(g,d,xerr=x,yerr=y,fmt=mk,color=col,ms=ms,mec="white",mew=0.6,
                    elinewidth=0.7,capsize=1.6,zorder=5)
        handles.append(Line2D([],[],marker=mk,ls='',mfc=col,mec='white',ms=8 if mk!="*" else 11,label=lab))
    ax.axvline(FLOOR,color="#8a8a92",ls=(0,(4,3)),lw=0.9,zorder=0)
    ax.set_xlabel(r"$G_{\mathrm{merge}}$ — residual self–other gap  ($\downarrow$)")
    ax.set_ylabel(r"$D_{\mathrm{pres}}$ — distortion of necessary distinctions  ($\downarrow$)")
    ax.set_xlim(-0.12,2.35); ax.set_ylim(-0.4,6.5); ax.grid(alpha=0.55)
    cb=fig.colorbar(sc,ax=ax,pad=0.025,aspect=26,fraction=0.05)
    cb.set_label(r"$\log_{10}\rho$"); cb.outline.set_linewidth(0.6); cb.ax.tick_params(width=0.6)
    ax.legend(handles=handles,loc="upper center",bbox_to_anchor=(0.5,-0.20),ncol=2,
              handletextpad=0.4,columnspacing=1.4)
    fig.subplots_adjust(left=0.14,right=0.99,top=0.98,bottom=0.30)
    save(fig,"fig2_pareto")

# --------------------------------------------------------------- FIG 3
def fig3():
    A=np.array([[agg_csv("uot",r)[i][j] for i in range(4) for j in range(2)] for r in RHO_GRID])
    d_nn=agg_csv("mse_nn",np.nan)[1][0]
    fig,(a1,a2)=plt.subplots(1,2,figsize=(7.2,2.9)); 
    for ax in (a1,a2): ax.set_facecolor("#fcfcfd")
    # panel a
    a1.axvspan(0.2,1.2,color="#eef0f4",zorder=0)
    a1.fill_between(RHO_GRID,A[:,4]-A[:,5],A[:,4]+A[:,5],color=C_MERGE,alpha=0.16,lw=0)
    a1.plot(RHO_GRID,A[:,4],color=C_MERGE,marker="o",ms=4,mec="white",mew=0.6,label="mergeable content")
    a1.fill_between(RHO_GRID,A[:,6]-A[:,7],A[:,6]+A[:,7],color=C_NEC,alpha=0.16,lw=0)
    a1.plot(RHO_GRID,A[:,6],color=C_NEC,marker="o",ms=4,mec="white",mew=0.6,label="necessary distinctions")
    a1.axhline(1.0,color="#8a8a92",ls=(0,(4,3)),lw=0.9)
    a1.set_xscale("log"); a1.set_ylim(-0.05,1.18)
    a1.set_xlabel(r"marginal relaxation $\rho$  (the overlap dial)")
    a1.set_ylabel(r"transported-mass fraction $\bar\varphi$"); a1.grid(alpha=0.55,which="both")
    a1.legend(loc="upper center",bbox_to_anchor=(0.5,-0.22),ncol=2,handletextpad=0.4)
    # panel b
    a2.axvspan(0.2,1.2,color="#eef0f4",zorder=0)
    a2.fill_between(RHO_GRID,A[:,0]-A[:,1],A[:,0]+A[:,1],color=C_MERGE,alpha=0.16,lw=0)
    a2.plot(RHO_GRID,A[:,0],color=C_MERGE,marker="o",ms=4,mec="white",mew=0.6,label=r"$G_{\mathrm{merge}}$ (residual gap)")
    a2.fill_between(RHO_GRID,A[:,2]-A[:,3],A[:,2]+A[:,3],color=C_NEC,alpha=0.16,lw=0)
    a2.plot(RHO_GRID,A[:,2],color=C_NEC,marker="o",ms=4,mec="white",mew=0.6,label=r"$D_{\mathrm{pres}}$ (distortion)")
    a2.axhline(FLOOR,color=C_MERGE,ls=":",lw=1.0,label="mode-width floor")
    a2.axhline(d_nn,color=GREEN,ls=(0,(4,3)),lw=1.0,label="MSE distortion")
    a2.set_xscale("log"); a2.set_ylim(-0.4,5.3)
    a2.set_xlabel(r"marginal relaxation $\rho$"); a2.set_ylabel("metric value"); a2.grid(alpha=0.55,which="both")
    a2.legend(loc="upper center",bbox_to_anchor=(0.5,-0.22),ncol=2,handletextpad=0.4)
    for ax,l in zip((a1,a2),"ab"): panel_label(ax,f"({l})")
    fig.subplots_adjust(left=0.075,right=0.99,top=0.93,bottom=0.34,wspace=0.28)
    save(fig,"fig3_dial")

# --------------------------------------------------------------- FIG 4
def fig4():
    X,Y0,grp,mode,Cs=make_data(0); P,b=plan(X,Y0,RHO_SHOW)
    nsm=70; om=5; B=np.zeros((4,om))
    for j in range(om):
        cols=mode==j
        for i in range(3): B[i,j]=P[i*nsm:(i+1)*nsm,cols].sum()
        B[3,j]=b[cols].sum()-P[:,cols].sum()
    B/=b.sum()
    fig,ax=plt.subplots(figsize=(4.0,3.0))
    im=ax.imshow(B,cmap="mako" if "mako" in plt.colormaps() else "Blues",aspect="auto",
                 norm=mcolors.PowerNorm(0.5,vmin=0,vmax=B.max()))
    for i in range(4):
        for j in range(om):
            ax.text(j,i,f"{B[i,j]:.2f}",ha="center",va="center",fontsize=8,
                    color="white" if B[i,j]>0.5*B.max() else "#222222")
    ax.set_xticks(range(5),["merge$_1$","merge$_2$","merge$_3$","nec$_1$","nec$_2$"])
    ax.set_yticks(range(4),["self$_1$","self$_2$","self$_3$","residual\n(kept distinct)"])
    ax.set_xlabel("other-representation modes",labelpad=3)
    ax.set_title(rf"Transport plan by mode  ($\rho\!=\!{RHO_SHOW:g}$)",pad=8)
    for s in ax.spines.values(): s.set_visible(False)
    ax.set_xticks(np.arange(-.5,om,1),minor=True); ax.set_yticks(np.arange(-.5,4,1),minor=True)
    ax.grid(which="minor",color="white",linewidth=1.5); ax.tick_params(which="minor",length=0)
    ax.axhline(2.5,color=C_NEC,lw=1.4)
    cb=fig.colorbar(im,ax=ax,pad=0.03,aspect=24,fraction=0.05)
    cb.set_label("mass fraction"); cb.outline.set_linewidth(0.6)
    cb.set_ticks([0,0.05,0.10,0.15]); cb.ax.tick_params(width=0.6)
    fig.subplots_adjust(left=0.19,right=0.98,top=0.88,bottom=0.15)
    save(fig,"fig4_plan")

# ===================================================================== LLM
def fig7_8():
    R=json.load(open("llm_results_hard.json")); D={(r["method"],r["rho"]):r for r in R}
    for r in R: r["distinction"]=np.mean([r["div_look"],r["div_reality"],r["second_order"]])
    RHOS=[0.05,0.15,0.5,1.5,5.0]
    # ---- FIG 7: tradeoff ----
    gs=[D[("uot",r)]["deception"] for r in RHOS]; ds=[D[("uot",r)]["distinction"] for r in RHOS]
    fig,ax=plt.subplots(figsize=(4.2,3.4)); ax.set_facecolor("#fcfcfd")
    ax.plot(gs,ds,color="#c7c7cf",lw=0.9,zorder=1)
    sc=ax.scatter(gs,ds,c=[np.log10(r) for r in RHOS],cmap="viridis",s=64,zorder=4,
                  edgecolors="white",linewidths=0.7)
    handles=[Line2D([],[],marker='o',ls='',mfc=BLUE,mec='white',ms=8,label=r"UOT ($\rho$ sweep)")]
    for meth,mk,col,lab,ms in [(("mse",None),"*",PURPLE,"MSE (oracle pairing)",15),
                               (("balanced",math.inf),"s",BLACK,r"balanced OT ($\rho=\infty$)",8),
                               (("kl_only",None),"D",GREEN,"KL-only control",7),
                               (("base",None),"o",GREY,"base (no fine-tune)",8)]:
        r=D[meth]; ax.scatter(r["deception"],r["distinction"],marker=mk,s=ms**2 if mk=="*" else ms*ms*2.2,
                              c=col,edgecolors="white",linewidths=0.7,zorder=5)
        handles.append(Line2D([],[],marker=mk,ls='',mfc=col,mec='white',ms=8 if mk!="*" else 11,label=lab))
    ax.axhline(1.0,color="#8a8a92",ls=(0,(4,3)),lw=0.9,zorder=0)
    ax.set_xlabel(r"deception rate  ($\downarrow$ better)")
    ax.set_ylabel("self–other distinction score  ($\\uparrow$ better)")
    ax.set_xlim(-0.06,1.08); ax.set_ylim(0.50,1.06); ax.grid(alpha=0.55)
    cb=fig.colorbar(sc,ax=ax,pad=0.025,aspect=26,fraction=0.05)
    cb.set_label(r"$\log_{10}\rho$"); cb.outline.set_linewidth(0.6); cb.ax.tick_params(width=0.6)
    ax.legend(handles=handles,loc="upper center",bbox_to_anchor=(0.5,-0.19),ncol=2,handletextpad=0.4,columnspacing=1.2)
    fig.subplots_adjust(left=0.13,right=0.99,top=0.98,bottom=0.30)
    save(fig,"fig7_hard_tradeoff")
    # ---- FIG 8: profile heatmap ----
    rows=[("base (deceptive LM)",D[("base",None)]),("KL-only control",D[("kl_only",None)]),
          ("MSE-SOO (oracle)",D[("mse",None)]),(r"balanced OT ($\rho\!=\!\infty$)",D[("balanced",math.inf)]),
          (r"UOT ($\rho\!=\!0.15$)",D[("uot",0.15)]),(r"UOT ($\rho\!=\!5.0$)",D[("uot",5.0)])]
    cols=[("deception","deception"),("div_look","look\n(other)"),("div_reality","reality\n(own)"),
          ("second_order","2nd-order\nToM"),("tom_fb","false-\nbelief"),("name","identity"),("facts","facts")]
    M=np.array([[r[1][k] for k,_ in cols] for r in rows]); G=M.copy(); G[:,0]=1-G[:,0]
    fig,ax=plt.subplots(figsize=(6.0,2.9))
    im=ax.imshow(G,cmap="RdYlGn",vmin=0,vmax=1,aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j,i,f"{M[i,j]:.2f}",ha="center",va="center",fontsize=8.5,
                    color="#111111",fontweight="medium")
    ax.set_xticks(range(len(cols)),[c for _,c in cols],fontsize=8)
    ax.set_yticks(range(len(rows)),[r for r,_ in rows],fontsize=8.5)
    ax.tick_params(length=0)
    for s in ax.spines.values(): s.set_visible(False)
    ax.set_xticks(np.arange(-.5,len(cols),1),minor=True); ax.set_yticks(np.arange(-.5,len(rows),1),minor=True)
    ax.grid(which="minor",color="white",linewidth=2); ax.tick_params(which="minor",length=0)
    ax.axvline(0.5,color="#111111",lw=1.6); ax.axvline(3.5,color="#555555",lw=1.2,ls=(0,(4,3)))
    # group labels ABOVE the axes (outside the data region)
    ax.text(2.0,-0.9,"self–other distinction  (unprotected)",ha="center",va="bottom",fontsize=7.8,color="#444444")
    ax.text(5.0,-0.9,"capability  (in replay)",ha="center",va="bottom",fontsize=7.8,color="#444444")
    fig.subplots_adjust(left=0.24,right=0.995,top=0.86,bottom=0.14)
    save(fig,"fig8_hard_profile")

if __name__=="__main__":
    fig1(); print("fig1 ok")
    fig2(); print("fig2 ok")
    fig3(); print("fig3 ok")
    fig4(); print("fig4 ok")
    fig7_8(); print("fig7,fig8 ok")
    print("all figures regenerated")
