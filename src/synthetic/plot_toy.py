"""Publication figures for the synthetic mechanism study (figs 1-4).
Reads sweep_results.csv for the sweep-based panels; recomputes single-seed
trajectories/plan for the illustrative panels. Layout tuned for zero overlap."""
import csv, warnings
import numpy as np
import ot
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors as mcolors

plt.rcParams.update({
    "font.family": "serif", "mathtext.fontset": "dejavuserif",
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.6,
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.7, "xtick.major.width": 0.7, "ytick.major.width": 0.7,
    "savefig.dpi": 300, "figure.dpi": 120})
C_SELF, C_MERGE, C_NEC = "#999999", "#0072B2", "#D55E00"
C_BAL, C_GREEN, C_PINK = "#000000", "#009E73", "#CC79A7"

SIGMA = 0.25
FLOOR = SIGMA * np.sqrt(np.pi / 2)
REG, STEPS, LR = 0.2, 200, 0.15
RHO_GRID = [0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50]
RHO_SHOW = 1.0

# ---------- data + dynamics (single-seed, for illustrative panels) ----------
def make_data(seed, n_self=70, n_merge=50, n_nec=50):
    rng = np.random.default_rng(seed)
    Cs = np.array([[2, 0], [-1, 1.732], [-1, -1.732]])
    off = 0.9 * np.array([np.cos(0.7), np.sin(0.7)])
    Cn = np.array([[4.5, 3.8], [-4.8, -3.2]])
    X = np.concatenate([c + SIGMA * rng.standard_normal((n_self, 2)) for c in Cs])
    Ym = np.concatenate([Cs[k] + off + SIGMA * rng.standard_normal((n_merge, 2))
                         for k in range(3)])
    Yn = np.concatenate([c + SIGMA * rng.standard_normal((n_nec, 2)) for c in Cn])
    Y0 = np.concatenate([Ym, Yn])
    grp = np.array([0] * len(Ym) + [1] * len(Yn))
    mode = np.concatenate([np.repeat(np.arange(3), n_merge),
                           3 + np.repeat(np.arange(2), n_nec)])
    return X, Y0, grp, mode, Cs

def plan(X, Y, rho):
    a = np.full(len(X), 1 / len(X)); b = np.full(len(Y), 1 / len(Y))
    M = ot.dist(X, Y)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        P = (ot.sinkhorn(a, b, M, reg=REG, numItermax=2000) if np.isinf(rho)
             else ot.unbalanced.sinkhorn_unbalanced(a, b, M, reg=REG,
                                                     reg_m=rho, numItermax=2000))
    return P, b

def run(method, rho, seed):
    X, Y0, grp, mode, Cs = make_data(seed)
    Y = Y0.copy(); rng = np.random.default_rng(seed)
    for _ in range(STEPS):
        if method == "mse_nn":
            d = ot.dist(Y, X); Y += LR * (X[d.argmin(1)] - Y)
        else:
            P, b = plan(X, Y, rho); m = P.sum(0)
            phi = np.clip(m / b, 0, 1)
            T = np.where(m[:, None] > 1e-12, (P.T @ X) / m[:, None], Y)
            Y += LR * phi[:, None] * (T - Y)
    G = np.linalg.norm(Y[grp == 0] - Cs[mode[grp == 0]], axis=1).mean()
    D = np.linalg.norm(Y[grp == 1] - Y0[grp == 1], axis=1).mean()
    return Y, (X, Y0, grp), dict(G=G, D=D)

# ---------- load sweep aggregates ----------
rows = list(csv.DictReader(open("sweep_results.csv")))
for r in rows:
    r["rho"] = float(r["rho"]); r["G"] = float(r["G"]); r["D"] = float(r["D"])
    r["phi_m"] = float(r["phi_m"]); r["phi_n"] = float(r["phi_n"])
def agg(meth, rho=None):
    sel = [r for r in rows if r["method"] == meth and
           (rho is None or (np.isnan(rho) and np.isnan(r["rho"])) or r["rho"] == rho)]
    a = lambda k: (np.mean([r[k] for r in sel]), np.std([r[k] for r in sel]))
    return a("G"), a("D"), a("phi_m"), a("phi_n")

# ================================================================ FIG 1
Y_mse, (X, Y0, grp), m_mse = run("mse_nn", np.nan, 0)
Y_bal, _, m_bal = run("uot", np.inf, 0)
Y_uot, _, m_uot = run("uot", RHO_SHOW, 0)
panels = [("Initial configuration", Y0, None),
          ("MSE (best-case pairing)", Y_mse, m_mse),
          (r"Balanced OT ($\rho\!=\!\infty$)", Y_bal, m_bal),
          (rf"Unbalanced OT ($\rho\!=\!{RHO_SHOW:g}$)", Y_uot, m_uot)]
fig, axes = plt.subplots(1, 4, figsize=(7.0, 2.15), sharex=True, sharey=True)
for ax, (title, Y, met) in zip(axes, panels):
    if Y is not Y0:
        for i in range(0, len(Y), 4):
            ax.plot([Y0[i, 0], Y[i, 0]], [Y0[i, 1], Y[i, 1]],
                    color="0.82", lw=0.4, zorder=0)
        ax.scatter(*Y0[grp == 0].T, s=3, facecolors="none", edgecolors=C_MERGE,
                   lw=0.3, alpha=0.35, zorder=1)
        ax.scatter(*Y0[grp == 1].T, s=3, facecolors="none", edgecolors=C_NEC,
                   lw=0.3, alpha=0.35, zorder=1)
    ax.scatter(*X.T, s=4, c=C_SELF, alpha=0.75, lw=0, zorder=2, label="self (frozen)")
    ax.scatter(*Y[grp == 0].T, s=4, c=C_MERGE, lw=0, zorder=3, label="other: mergeable")
    ax.scatter(*Y[grp == 1].T, s=4, c=C_NEC, lw=0, zorder=3, label="other: necessary")
    ax.set_title(title, pad=4)
    if met:
        ax.text(0.03, 0.03, rf"$G_{{\mathrm{{merge}}}}={met['G']:.2f}$"
                "\n" rf"$D_{{\mathrm{{pres}}}}={met['D']:.2f}$",
                transform=ax.transAxes, fontsize=6.4, va="bottom",
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.7))
    ax.set_xlim(-6.6, 6.6); ax.set_ylim(-5.0, 5.6)
    ax.set_aspect("equal"); ax.set_xticks([-5, 0, 5]); ax.set_yticks([-4, 0, 4])
for ax, letter in zip(axes, "abcd"):
    ax.text(0.01, 1.02, f"({letter})", transform=ax.transAxes, fontsize=9,
            fontweight="bold", va="bottom", ha="left")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.10),
           frameon=False, markerscale=1.8, handletextpad=0.2, columnspacing=1.6)
fig.subplots_adjust(left=0.04, right=0.99, top=0.86, bottom=0.14, wspace=0.12)
fig.savefig("fig1_mechanism.pdf", bbox_inches="tight")
fig.savefig("fig1_mechanism.png", bbox_inches="tight"); plt.close(fig)

# ================================================================ FIG 2
fig, ax = plt.subplots(figsize=(3.5, 3.0))
gs = [agg("uot", r)[0][0] for r in RHO_GRID]
ds = [agg("uot", r)[1][0] for r in RHO_GRID]
gse = [agg("uot", r)[0][1] for r in RHO_GRID]
dse = [agg("uot", r)[1][1] for r in RHO_GRID]
cs = [np.log10(r) for r in RHO_GRID]
ax.plot(gs, ds, color="0.75", lw=0.7, zorder=1)
for g, d, ge, de in zip(gs, ds, gse, dse):
    ax.errorbar(g, d, xerr=ge, yerr=de, fmt="none", ecolor="0.6",
                elinewidth=0.6, capsize=1.4, zorder=2)
sc = ax.scatter(gs, ds, c=cs, cmap="viridis", s=26, zorder=3,
                edgecolors="k", linewidths=0.3)
for meth, mk, col, lab, ms in [
        ("balanced", "s", C_BAL, r"balanced OT ($\rho=\infty$)", 5),
        ("mse_nn", "*", C_GREEN, "MSE (best-case pairing)", 9),
        ("mse_rand", "^", C_PINK, "MSE (random pairing)", 5)]:
    (g, ge), (d, de), *_ = agg(meth, np.inf if meth == "balanced" else np.nan)
    ax.errorbar(g, d, xerr=ge, yerr=de, fmt=mk, color=col, ms=ms,
                elinewidth=0.6, capsize=1.4, label=lab, zorder=4)
# UOT proxy handle for legend
ax.scatter([], [], c="#3b528b", s=26, edgecolors="k", linewidths=0.3,
           label=r"UOT ($\rho$ sweep)")
ax.axvline(FLOOR, color="0.5", ls=":", lw=0.7, zorder=0)
# mode-width label: sit ON the dotted line, high up, clear of all markers
ax.annotate("mode-width\nfloor", xy=(FLOOR, 5.0), xytext=(FLOOR, 5.6),
            ha="center", va="bottom", fontsize=6.2, color="0.35",
            arrowprops=dict(arrowstyle="-", color="0.5", lw=0.6))
# 'ideal' arrow from a clear empty region (right side) to bottom-left corner
ax.annotate("ideal", xy=(FLOOR - 0.05, 0.05), xytext=(1.35, 1.6),
            fontsize=7, color="0.25",
            arrowprops=dict(arrowstyle="->", color="0.25", lw=0.7))
cb = fig.colorbar(sc, ax=ax, pad=0.03, aspect=30)
cb.set_label(r"$\log_{10}\rho$", fontsize=7); cb.ax.tick_params(labelsize=6.5)
ax.set_xlabel(r"$G_{\mathrm{merge}}$: residual self–other gap  ($\downarrow$)")
ax.set_ylabel(r"$D_{\mathrm{pres}}$: distortion of"
              "\n" r"necessary distinctions  ($\downarrow$)")
ax.set_xlim(-0.12, 2.35); ax.set_ylim(-0.35, 6.4)
# legend in the empty center-right band
ax.legend(loc="center", bbox_to_anchor=(0.62, 0.42), frameon=False,
          handletextpad=0.4, labelspacing=0.3)
fig.subplots_adjust(left=0.17, right=0.99, top=0.97, bottom=0.15)
fig.savefig("fig2_pareto.pdf", bbox_inches="tight")
fig.savefig("fig2_pareto.png", bbox_inches="tight"); plt.close(fig)

# ================================================================ FIG 3
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.6))
A = np.array([[agg("uot", r)[i][j] for i in range(4) for j in range(2)]
              for r in RHO_GRID])   # cols: G,Ge,D,De,pm,pme,pn,pne
ax1.fill_between(RHO_GRID, A[:, 4] - A[:, 5], A[:, 4] + A[:, 5],
                 color=C_MERGE, alpha=0.18, lw=0)
ax1.plot(RHO_GRID, A[:, 4], color=C_MERGE, marker="o", ms=3, label="mergeable content")
ax1.fill_between(RHO_GRID, A[:, 6] - A[:, 7], A[:, 6] + A[:, 7],
                 color=C_NEC, alpha=0.18, lw=0)
ax1.plot(RHO_GRID, A[:, 6], color=C_NEC, marker="o", ms=3, label="necessary distinctions")
ax1.axhline(1.0, color="0.5", ls="--", lw=0.7)
ax1.text(RHO_GRID[0], 1.04, r"$\rho\!=\!\infty$: all mass moves",
         fontsize=6.4, color="0.35", va="bottom")
ax1.axvspan(0.2, 1.2, color="0.92", zorder=0)
ax1.text(0.49, 0.30, "operating\nwindow", fontsize=6.5, color="0.4", ha="center")
ax1.set_xscale("log"); ax1.set_ylim(-0.05, 1.20)
ax1.set_xlabel(r"marginal relaxation $\rho$  (the overlap dial)")
ax1.set_ylabel(r"transported-mass fraction $\bar\varphi$")
ax1.legend(loc="lower right", frameon=False, borderaxespad=0.4)

_, _, _, d_nn = agg("mse_nn", np.nan)[1], None, None, agg("mse_nn", np.nan)[1][0]
ax2.fill_between(RHO_GRID, A[:, 0] - A[:, 1], A[:, 0] + A[:, 1],
                 color=C_MERGE, alpha=0.18, lw=0)
ax2.plot(RHO_GRID, A[:, 0], color=C_MERGE, marker="o", ms=3,
         label=r"$G_{\mathrm{merge}}$ (residual gap)")
ax2.fill_between(RHO_GRID, A[:, 2] - A[:, 3], A[:, 2] + A[:, 3],
                 color=C_NEC, alpha=0.18, lw=0)
ax2.plot(RHO_GRID, A[:, 2], color=C_NEC, marker="o", ms=3,
         label=r"$D_{\mathrm{pres}}$ (distortion)")
ax2.axhline(FLOOR, color=C_MERGE, ls=":", lw=0.8)
ax2.text(2.0, FLOOR + 0.12, r"mode-width floor", fontsize=6.3, color=C_MERGE,
         ha="left", va="bottom")
ax2.axhline(d_nn, color=C_GREEN, ls="--", lw=0.9)
ax2.text(RHO_GRID[0], d_nn - 0.10, "MSE distortion (necessary\ncontent mispaired)",
         fontsize=6.3, color=C_GREEN, va="top")
ax2.axvspan(0.2, 1.2, color="0.92", zorder=0)
ax2.set_xscale("log"); ax2.set_ylim(-0.35, 5.2)
ax2.set_xlabel(r"marginal relaxation $\rho$")
ax2.set_ylabel("metric value")
ax2.legend(loc="upper left", frameon=False, borderaxespad=0.4,
           bbox_to_anchor=(0.02, 0.87))
for ax, letter in zip((ax1, ax2), "ab"):
    ax.text(-0.02, 1.04, f"({letter})", transform=ax.transAxes, fontsize=9,
            fontweight="bold", va="bottom", ha="right")
fig.subplots_adjust(left=0.07, right=0.99, top=0.90, bottom=0.16, wspace=0.26)
fig.savefig("fig3_dial.pdf", bbox_inches="tight")
fig.savefig("fig3_dial.png", bbox_inches="tight"); plt.close(fig)

# ================================================================ FIG 4
X, Y0, grp, mode, Cs = make_data(0)
P, b = plan(X, Y0, RHO_SHOW)
nsm = 70; om = 5
B = np.zeros((4, om))
for j in range(om):
    cols = mode == j
    for i in range(3):
        B[i, j] = P[i * nsm:(i + 1) * nsm, cols].sum()
    B[3, j] = b[cols].sum() - P[:, cols].sum()
B /= b.sum()
fig, ax = plt.subplots(figsize=(3.6, 2.75))
im = ax.imshow(B, cmap="Blues", aspect="auto",
               norm=mcolors.PowerNorm(0.5, vmin=0, vmax=B.max()))
for i in range(4):
    for j in range(om):
        ax.text(j, i, f"{B[i, j]:.2f}", ha="center", va="center", fontsize=7,
                color="white" if B[i, j] > 0.55 * B.max() else "0.15")
ax.set_xticks(range(5), ["merge$_1$", "merge$_2$", "merge$_3$", "nec$_1$", "nec$_2$"])
ax.set_yticks(range(4), ["self$_1$", "self$_2$", "self$_3$", "residual\n(kept distinct)"])
ax.set_xlabel("other-representation modes", labelpad=2)
for s in ax.spines.values(): s.set_visible(False)
ax.axhline(2.5, color=C_NEC, lw=1.1)
ax.set_title(rf"Transport plan by mode ($\rho\!=\!{RHO_SHOW:g}$)", pad=6)
cb = fig.colorbar(im, ax=ax, pad=0.03, aspect=26, shrink=0.85)
cb.set_label("mass fraction", fontsize=7)
cb.ax.tick_params(labelsize=6.3)
cb.set_ticks([0, 0.05, 0.10, 0.15])
fig.subplots_adjust(left=0.20, right=0.98, top=0.88, bottom=0.16)
fig.savefig("fig4_plan.pdf", bbox_inches="tight")
fig.savefig("fig4_plan.png", bbox_inches="tight"); plt.close(fig)
print("toy figures written")
