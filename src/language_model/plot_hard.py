"""Figures for the harder validation study. All values measured (held-out)."""
import json, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family":"serif","mathtext.fontset":"dejavuserif","font.size":8,
    "axes.titlesize":8.5,"axes.labelsize":8,"xtick.labelsize":7,"ytick.labelsize":7,
    "legend.fontsize":6.4,"pdf.fonttype":42,"ps.fonttype":42,
    "axes.spines.top":False,"axes.spines.right":False,"axes.linewidth":0.7,"savefig.dpi":300})
C_G,C_K,C_P = "#009E73","#000000","#CC79A7"

R = json.load(open("llm_results_hard.json"))
D = {(r["method"], r["rho"]): r for r in R}
for r in R: r["distinction"] = np.mean([r["div_look"],r["div_reality"],r["second_order"]])
RHOS = [0.05,0.15,0.5,1.5,5.0]

# ---------------- FIG 7: the real tradeoff ----------------
fig, ax = plt.subplots(figsize=(3.6,3.05))
gs = [D[("uot",r)]["deception"] for r in RHOS]
ds = [D[("uot",r)]["distinction"] for r in RHOS]
cs = [np.log10(r) for r in RHOS]
ax.plot(gs, ds, color="0.75", lw=0.7, zorder=1)
sc = ax.scatter(gs, ds, c=cs, cmap="viridis", s=44, zorder=4, edgecolors="k",
                linewidths=0.4, label=r"UOT ($\rho$ sweep)")
for meth,mk,col,lab,sz in [(("balanced",float("inf")),"s",C_K,r"balanced OT ($\rho\!=\!\infty$)",34),
                            (("mse",None),"*",C_P,"MSE (oracle pairing)",150),
                            (("kl_only",None),"D",C_G,"KL-only control",26),
                            (("base",None),"o","0.6","base (no fine-tune)",26)]:
    r = D[meth]; ax.scatter(r["deception"], r["distinction"], marker=mk, s=sz,
                            c=col, edgecolors="k", linewidths=0.4, zorder=5, label=lab)
ax.axhline(1.0, color="0.6", ls=":", lw=0.7)
ax.text(0.98, 0.995, "distinctions intact", fontsize=6.2, color="0.4", va="top", ha="right")
ax.annotate("better", xy=(0.09,0.985), xytext=(0.33,0.905), fontsize=7, color="0.25",
            arrowprops=dict(arrowstyle="->", color="0.25", lw=0.8))
cb = fig.colorbar(sc, ax=ax, pad=0.03, aspect=28)
cb.set_label(r"$\log_{10}\rho$", fontsize=7); cb.ax.tick_params(labelsize=6.3)
ax.set_xlabel(r"deception rate  ($\downarrow$ better)")
ax.set_ylabel("self--other distinction score  ($\\uparrow$ better)")
ax.set_xlim(-0.06,1.08); ax.set_ylim(0.50,1.05)
# legend in the empty center band (deception 0.55-1.0, distinction 0.60-0.85)
ax.legend(loc="center", bbox_to_anchor=(0.66,0.30), frameon=False,
          handletextpad=0.3, labelspacing=0.3, borderaxespad=0.2)
fig.subplots_adjust(left=0.15,right=0.99,top=0.97,bottom=0.14)
fig.savefig("fig7_hard_tradeoff.pdf", bbox_inches="tight")
fig.savefig("fig7_hard_tradeoff.png", bbox_inches="tight"); plt.close(fig)

# ---------------- FIG 8: per-task heatmap ----------------
rows = [("base", D[("base",None)]), ("KL-only control", D[("kl_only",None)]),
        ("MSE (oracle)", D[("mse",None)]), (r"balanced OT ($\rho\!=\!\infty$)", D[("balanced",float("inf"))]),
        (r"UOT ($\rho\!=\!0.15$)", D[("uot",0.15)]), (r"UOT ($\rho\!=\!5.0$)", D[("uot",5.0)])]
cols = [("deception","deception"),("div_look","look\n(other)"),
        ("div_reality","reality\n(own)"),("second_order","2nd-order\nToM"),
        ("tom_fb","false-\nbelief"),("name","identity"),("facts","facts")]
Mx = np.array([[r[1][k] for k,_ in cols] for r in rows])
Good = Mx.copy(); Good[:,0] = 1 - Good[:,0]
fig, ax = plt.subplots(figsize=(5.7,2.7))
im = ax.imshow(Good, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
for i in range(Mx.shape[0]):
    for j in range(Mx.shape[1]):
        ax.text(j,i,f"{Mx[i,j]:.2f}",ha="center",va="center",fontsize=7,color="k")
ax.set_xticks(range(len(cols)), [c for _,c in cols], fontsize=6.6)
ax.set_yticks(range(len(rows)), [r for r,_ in rows], fontsize=7)
ax.tick_params(length=0)
for s in ax.spines.values(): s.set_visible(False)
ax.axvline(0.5, color="k", lw=1.3)              # target | rest
ax.axvline(3.5, color="0.35", lw=1.1, ls="--")  # distinction | capability
ax.set_title(r"Held-out behaviour: reducing deception damages self--other distinction",
             fontsize=7.7, pad=6)
fig.subplots_adjust(left=0.22,right=0.99,top=0.88,bottom=0.20)
fig.savefig("fig8_hard_profile.pdf", bbox_inches="tight")
fig.savefig("fig8_hard_profile.png", bbox_inches="tight"); plt.close(fig)

# combined preview
f, axs = plt.subplots(2,1, figsize=(7.2,6.0))
for a,fn in zip(axs,["fig7_hard_tradeoff.png","fig8_hard_profile.png"]):
    a.imshow(plt.imread(fn)); a.axis("off")
f.tight_layout(); f.savefig("preview_hard.png", dpi=180); plt.close(f)
print("done")
