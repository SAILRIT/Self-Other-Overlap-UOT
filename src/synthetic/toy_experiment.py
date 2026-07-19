"""
Synthetic mechanism study for UOT-SOO (partial self-other overlap).

Self representations: 3 Gaussian modes. Other representations: 3 "mergeable"
modes (displaced copies of self modes; stand-in for deception-relevant
self-other gaps that SHOULD close) + 2 far "necessary-distinction" modes
(stand-in for perspective-taking / indexical content that must be preserved).

We gradient-descend the other-cloud under four objectives:
  * MSE, random pairing      (pointwise loss, no correspondence available)
  * MSE, nearest-neighbour   (best-case pointwise pairing; Chamfer/ICP-like)
  * Balanced entropic OT     (rho = inf)
  * Unbalanced entropic OT   (rho sweep -- the partial-overlap dial)

OT/UOT updates use the barycentric-projection descent: each point moves
toward its transport-plan barycentre, scaled by its transported-mass
fraction phi_j = m_j / b_j (clipped to [0,1]).

Metrics
  G_merge : mean distance of mergeable points to their designated self-mode
            centre (lower = overlap achieved; floor ~ sigma*sqrt(pi/2)=0.313)
  D_pres  : mean displacement of necessary-distinction points from their
            initial positions (lower = distinctions preserved)

All numbers in the figures are computed by this script. SYNTHETIC DATA --
label as such in the paper.
"""
import warnings
import numpy as np
import ot
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors as mcolors

# ---------------------------------------------------------------- styling
plt.rcParams.update({
    "font.family": "serif", "mathtext.fontset": "dejavuserif",
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.8,
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.7, "xtick.major.width": 0.7, "ytick.major.width": 0.7,
    "savefig.dpi": 300, "figure.dpi": 120,
})
C_SELF, C_MERGE, C_NEC = "#999999", "#0072B2", "#D55E00"
C_BAL, C_GREEN = "#000000", "#009E73"

SIGMA = 0.25
FLOOR = SIGMA * np.sqrt(np.pi / 2)          # ~0.313, mode-width floor
REG = 0.2                                   # entropic scale (absolute)
STEPS, LR = 200, 0.15
RHO_GRID = [0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50]
RHO_SHOW = 1.0
SEEDS = range(5)

# ---------------------------------------------------------------- data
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
    grp = np.array([0] * len(Ym) + [1] * len(Yn))          # 0 merge, 1 necessary
    mode = np.concatenate([np.repeat(np.arange(3), n_merge),
                           3 + np.repeat(np.arange(2), n_nec)])
    return X, Y0, grp, mode, Cs, rng

def plan(X, Y, rho):
    a = np.full(len(X), 1 / len(X)); b = np.full(len(Y), 1 / len(Y))
    M = ot.dist(X, Y)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if np.isinf(rho):
            P = ot.sinkhorn(a, b, M, reg=REG, numItermax=2000)
        else:
            P = ot.unbalanced.sinkhorn_unbalanced(a, b, M, reg=REG,
                                                  reg_m=rho, numItermax=2000)
    return P, b

# ---------------------------------------------------------------- dynamics
def run(method, rho, seed):
    X, Y0, grp, mode, Cs, rng = make_data(seed)
    Y = Y0.copy()
    phi = np.zeros(len(Y))
    for _ in range(STEPS):
        if method == "mse_rand":
            tgt = X[rng.integers(0, len(X), len(Y))]
            Y += LR * (tgt - Y)
        elif method == "mse_nn":
            d = ot.dist(Y, X)
            Y += LR * (X[d.argmin(1)] - Y)
        else:                                   # "uot" (incl. rho = inf)
            P, b = plan(X, Y, rho)
            m = P.sum(0)
            phi = np.clip(m / b, 0, 1)
            T = np.where(m[:, None] > 1e-12, (P.T @ X) / m[:, None], Y)
            Y += LR * phi[:, None] * (T - Y)
    G = np.linalg.norm(Y[grp == 0] - Cs[mode[grp == 0]], axis=1).mean()
    D = np.linalg.norm(Y[grp == 1] - Y0[grp == 1], axis=1).mean()
    out = dict(G=G, D=D, phi_m=phi[grp == 0].mean(), phi_n=phi[grp == 1].mean())
    return Y, (X, Y0, grp), out

# ---------------------------------------------------------------- sweep
rows = []
for s in SEEDS:
    for meth, rho in ([("mse_rand", np.nan), ("mse_nn", np.nan),
                       ("uot", np.inf)] + [("uot", r) for r in RHO_GRID]):
        _, _, m = run(meth, rho, s)
        rows.append(dict(method=("balanced" if np.isinf(rho) else meth),
                         rho=rho, seed=s, **m))
        print(f"seed {s} {meth:8s} rho={rho:>6}: G={m['G']:.3f} D={m['D']:.3f} "
              f"phi_m={m['phi_m']:.2f} phi_n={m['phi_n']:.2f}", flush=True)

import csv
with open("sweep_results.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)

def agg(meth, rho=None):
    sel = [r for r in rows if r["method"] == meth and
           (rho is None or (np.isnan(rho) and np.isnan(r["rho"])) or r["rho"] == rho)]
    g = np.array([r["G"] for r in sel]); d = np.array([r["D"] for r in sel])
    pm = np.array([r["phi_m"] for r in sel]); pn = np.array([r["phi_n"] for r in sel])
    return (g.mean(), g.std(), d.mean(), d.std(), pm.mean(), pm.std(),
            pn.mean(), pn.std())

# ================================================================ FIG 1
Y_mse, (X, Y0, grp), m_mse = run("mse_nn", np.nan, 0)
Y_bal, _, m_bal = run("uot", np.inf, 0)
Y_uot, _, m_uot = run("uot", RHO_SHOW, 0)

panels = [("Initial configuration", Y0, None),
          ("MSE (best-case pairing)", Y_mse, m_mse),
          (r"Balanced OT ($\rho=\infty$)", Y_bal, m_bal),
          (rf"Unbalanced OT ($\rho={RHO_SHOW:g}$)", Y_uot, m_uot)]

fig, axes = plt.subplots(1, 4, figsize=(7.0, 2.05), sharex=True, sharey=True)
for ax, (title, Y, met) in zip(axes, panels):
    if Y is not Y0:
        for i in range(0, len(Y), 4):
            ax.plot([Y0[i, 0], Y[i, 0]], [Y0[i, 1], Y[i, 1]],
                    color="0.82", lw=0.4, zorder=0)
        ax.scatter(*Y0[grp == 0].T, s=3, facecolors="none",
                   edgecolors=C_MERGE, lw=0.3, alpha=0.35, zorder=1)
        ax.scatter(*Y0[grp == 1].T, s=3, facecolors="none",
                   edgecolors=C_NEC, lw=0.3, alpha=0.35, zorder=1)
    ax.scatter(*X.T, s=4, c=C_SELF, alpha=0.75, lw=0, zorder=2,
               label="self (frozen)")
    ax.scatter(*Y[grp == 0].T, s=4, c=C_MERGE, lw=0, zorder=3,
               label="other: mergeable")
    ax.scatter(*Y[grp == 1].T, s=4, c=C_NEC, lw=0, zorder=3,
               label="other: necessary")
    ax.set_title(title, pad=3)
    if met:
        ax.text(0.03, 0.02, rf"$G_{{\mathrm{{merge}}}}={met['G']:.2f}$"
                            "\n" rf"$D_{{\mathrm{{pres}}}}={met['D']:.2f}$",
                transform=ax.transAxes, fontsize=6.6, va="bottom")
    ax.set_xlim(-6.6, 6.6); ax.set_ylim(-4.9, 5.4)
    ax.set_aspect("equal"); ax.set_xticks([-5, 0, 5]); ax.set_yticks([-4, 0, 4])
for ax, letter in zip(axes, "abcd"):
    ax.text(-0.06, 1.13, f"({letter})", transform=ax.transAxes,
            fontsize=9, fontweight="bold", va="top")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.075),
           frameon=False, markerscale=1.8, handletextpad=0.2, columnspacing=1.4)
fig.tight_layout(w_pad=0.4)
fig.savefig("fig1_mechanism.pdf", bbox_inches="tight")
fig.savefig("fig1_mechanism.png", bbox_inches="tight"); plt.close(fig)

# ================================================================ FIG 2
fig, ax = plt.subplots(figsize=(3.4, 2.9))
gs, ds, cs = [], [], []
for r in RHO_GRID:
    g, gs_, d, ds_, *_ = agg("uot", r)
    ax.errorbar(g, d, xerr=gs_, yerr=ds_, fmt="none", ecolor="0.6",
                elinewidth=0.6, capsize=1.4, zorder=2)
    gs.append(g); ds.append(d); cs.append(np.log10(r))
ax.plot(gs, ds, color="0.75", lw=0.7, zorder=1)
sc = ax.scatter(gs, ds, c=cs, cmap="viridis", s=26, zorder=3,
                edgecolors="k", linewidths=0.3, label=r"UOT ($\rho$ sweep)")
for meth, mk, col, lab in [("balanced", "s", C_BAL, r"balanced OT ($\rho=\infty$)"),
                           ("mse_nn", "*", C_GREEN, "MSE (best-case pairing)"),
                           ("mse_rand", "^", "#CC79A7", "MSE (random pairing)")]:
    g, gs_, d, ds_, *_ = agg(meth, None if meth != "balanced" else np.inf)
    ax.errorbar(g, d, xerr=gs_, yerr=ds_, fmt=mk, color=col, ms=8 if mk == "*" else 5,
                elinewidth=0.6, capsize=1.4, label=lab, zorder=4)
ax.axvline(FLOOR, color="0.5", ls=":", lw=0.7)
ax.text(FLOOR + 0.03, ax.get_ylim()[1] * 0.55, "mode width\n$\\sigma\\sqrt{\\pi/2}$",
        fontsize=6.3, color="0.35")
ax.annotate("ideal", xy=(FLOOR + 0.02, 0.06), xytext=(0.95, 1.15),
            fontsize=7, color="0.25",
            arrowprops=dict(arrowstyle="->", color="0.25", lw=0.7))
cb = fig.colorbar(sc, ax=ax, pad=0.02, aspect=28)
cb.set_label(r"$\log_{10}\rho$", fontsize=7); cb.ax.tick_params(labelsize=6.5)
ax.set_xlabel(r"$G_{\mathrm{merge}}$: residual self$-$other gap  ($\downarrow$ better)")
ax.set_ylabel(r"$D_{\mathrm{pres}}$: distortion of necessary"
              "\n" r"distinctions  ($\downarrow$ better)")
ax.legend(loc="center right", frameon=False)
fig.tight_layout()
fig.savefig("fig2_pareto.pdf", bbox_inches="tight")
fig.savefig("fig2_pareto.png", bbox_inches="tight"); plt.close(fig)

# ================================================================ FIG 3
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.5))
A = np.array([agg("uot", r) for r in RHO_GRID])
_, _, _, _, PBm, _, PBn, _ = agg("balanced", np.inf)
ax1.fill_between(RHO_GRID, A[:, 4] - A[:, 5], A[:, 4] + A[:, 5],
                 color=C_MERGE, alpha=0.18, lw=0)
ax1.plot(RHO_GRID, A[:, 4], color=C_MERGE, marker="o", ms=3,
         label="mergeable content")
ax1.fill_between(RHO_GRID, A[:, 6] - A[:, 7], A[:, 6] + A[:, 7],
                 color=C_NEC, alpha=0.18, lw=0)
ax1.plot(RHO_GRID, A[:, 6], color=C_NEC, marker="o", ms=3,
         label="necessary distinctions")
ax1.axhline(1.0, color="0.5", ls="--", lw=0.7)
ax1.text(RHO_GRID[0], 1.03, r"balanced OT ($\rho=\infty$): all mass moves",
         fontsize=6.3, color="0.35")
ax1.axvspan(0.2, 1.2, color="0.92", zorder=0)
ax1.text(0.5, 0.45, "operating\nwindow", fontsize=6.5, color="0.35",
         ha="center")
ax1.set_xscale("log"); ax1.set_ylim(-0.05, 1.12)
ax1.set_xlabel(r"marginal relaxation $\rho$  (the overlap dial)")
ax1.set_ylabel(r"transported-mass fraction $\bar\varphi$")
ax1.legend(loc="lower right", frameon=False)

g_nn, _, d_nn, _, *_ = agg("mse_nn")
ax2.fill_between(RHO_GRID, A[:, 0] - A[:, 1], A[:, 0] + A[:, 1],
                 color=C_MERGE, alpha=0.18, lw=0)
ax2.plot(RHO_GRID, A[:, 0], color=C_MERGE, marker="o", ms=3,
         label=r"$G_{\mathrm{merge}}$ (residual gap)")
ax2.fill_between(RHO_GRID, A[:, 2] - A[:, 3], A[:, 2] + A[:, 3],
                 color=C_NEC, alpha=0.18, lw=0)
ax2.plot(RHO_GRID, A[:, 2], color=C_NEC, marker="o", ms=3,
         label=r"$D_{\mathrm{pres}}$ (distortion)")
ax2.axhline(FLOOR, color=C_MERGE, ls=":", lw=0.7)
ax2.text(1.3, FLOOR + 0.09, "mode width $\\sigma\\sqrt{\\pi/2}$", fontsize=6.3,
         color=C_MERGE)
ax2.axhline(d_nn, color=C_GREEN, ls="--", lw=0.8)
ax2.text(RHO_GRID[0], d_nn + 0.08, "MSE distortion (any pairing of\n"
         "necessary content is wrong)", fontsize=6.3, color=C_GREEN)
ax2.axvspan(0.2, 1.2, color="0.92", zorder=0)
ax2.set_xscale("log"); ax2.set_ylim(-0.15, 5.1)
ax2.set_xlabel(r"marginal relaxation $\rho$")
ax2.set_ylabel("metric value")
ax2.legend(loc="center right", frameon=False)
for ax, letter in zip((ax1, ax2), "ab"):
    ax.text(-0.1, 1.1, f"({letter})", transform=ax.transAxes,
            fontsize=9, fontweight="bold", va="top")
fig.tight_layout(w_pad=1.5)
fig.savefig("fig3_dial.pdf", bbox_inches="tight")
fig.savefig("fig3_dial.png", bbox_inches="tight"); plt.close(fig)

# ================================================================ FIG 4
X, Y0, grp, mode, Cs, _ = make_data(0)
P, b = plan(X, Y0, RHO_SHOW)
n_self_mode, other_modes = 70, 5
B = np.zeros((4, other_modes))
for j in range(other_modes):
    cols = mode == j
    for i in range(3):
        B[i, j] = P[i * n_self_mode:(i + 1) * n_self_mode, cols].sum()
    B[3, j] = b[cols].sum() - P[:, cols].sum()          # untransported residual
B /= b.sum()                                            # normalise to fractions

fig, ax = plt.subplots(figsize=(3.4, 2.55))
im = ax.imshow(B, cmap="Blues", norm=mcolors.PowerNorm(0.5, vmin=0, vmax=B.max()))
for i in range(4):
    for j in range(other_modes):
        ax.text(j, i, f"{B[i, j]:.2f}", ha="center", va="center", fontsize=7,
                color="white" if B[i, j] > 0.55 * B.max() else "0.15")
ax.set_xticks(range(5), ["merge$_1$", "merge$_2$", "merge$_3$",
                         "nec$_1$", "nec$_2$"])
ax.set_yticks(range(4), ["self$_1$", "self$_2$", "self$_3$",
                         "residual\n(kept distinct)"])
ax.set_xlabel("other-representation modes")
for s in ax.spines.values(): s.set_visible(False)
ax.axhline(2.5, color=C_NEC, lw=1.0)
ax.set_title(rf"Transport plan, aggregated by mode  ($\rho={RHO_SHOW:g}$)", pad=4)
cb = fig.colorbar(im, ax=ax, pad=0.02, aspect=28)
cb.set_label("mass fraction", fontsize=7); cb.ax.tick_params(labelsize=6.5)
fig.tight_layout()
fig.savefig("fig4_plan.pdf", bbox_inches="tight")
fig.savefig("fig4_plan.png", bbox_inches="tight"); plt.close(fig)

print("done.")
