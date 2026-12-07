"""Build the paper figures from results/cases.pkl and results/summary.json.

Usage:  python scripts/make_figures.py   (writes paper/figures/*.pdf and *.png)
"""
from __future__ import annotations

import json
import math
import os
import pickle
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from tetherscale import Table  # noqa: E402

FIG = os.path.join(ROOT, "paper", "figures")
os.makedirs(FIG, exist_ok=True)

# validated categorical order (blue, orange, aqua, violet) + ink colours
C1, C2, C3, C4 = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#d9d8d4"

plt.rcParams.update({
    "font.family": "serif", "font.size": 9.5, "axes.labelsize": 9.5, "axes.titlesize": 10,
    "legend.fontsize": 8.5, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.3,
    "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight",
    "mathtext.fontset": "cm",
})
W1, W2 = 3.5, 7.2  # single / double column width [in]


def save(fig, name):
    fig.savefig(os.path.join(FIG, name + ".pdf"))
    fig.savefig(os.path.join(FIG, name + ".png"))
    plt.close(fig)


def panel(ax, s):
    ax.text(-0.13, 1.04, s, transform=ax.transAxes, fontweight="bold", va="bottom")


res = pickle.load(open(os.path.join(ROOT, "results", "cases.pkl"), "rb"))
S = json.load(open(os.path.join(ROOT, "results", "summary.json")))
deg = np.degrees


# ------------------------------------------------------------------ Fig. 1 saddle surface
def _schematic(ax):
    """Panel (a): lumped-mass model in the Hill frame (illustrative, n = 6)."""
    from matplotlib.patches import Arc, Circle, FancyArrowPatch
    ax.set_aspect("equal")
    ax.axis("off")
    n, th = 6, math.radians(20.0)
    ex = np.array([math.sin(th), math.cos(th)])    # chord direction (plot: y right, x up)
    nx = np.array([math.cos(th), -math.sin(th)])   # normal, to the right
    P = np.array([k * ex for k in range(n + 1)], float)
    P[5] += 0.28 * nx                               # small bend to show phi
    P[6] += 0.10 * nx
    rot = math.degrees(math.atan2(ex[1], ex[0]))

    def arrow(a, b, c=INK, lw=0.9, ms=7, style="-|>"):
        ax.add_patch(FancyArrowPatch(tuple(a), tuple(b), arrowstyle=style, mutation_scale=ms,
                                     color=c, lw=lw, shrinkA=0, shrinkB=0, zorder=4))

    def txt(p, t, **kw):
        kw.setdefault("fontsize", 8.5)
        ax.text(p[0], p[1], t, **kw)

    # Hill frame (top left)
    o = np.array([-6.2, 5.0])
    arrow(o, o + (0, 1.2)); arrow(o, o + (1.2, 0))
    txt(o + (0, 1.3), "$x$ (radial)", ha="center", va="bottom")
    txt(o + (1.3, 0), "$y$ (along-track)", va="center")
    ax.add_patch(Circle(o, 0.1, fill=False, color=INK, lw=0.8))
    ax.plot(*o, marker=".", color=INK, ms=2.5)
    txt(o + (-0.15, -0.15), r"$\Omega$", ha="right", va="top", fontsize=9)
    arrow(o + (0.0, -0.6), o + (0.0, -1.3), c=INK2, lw=0.8)
    txt(o + (0.15, -0.95), "to Earth", fontsize=8, color=INK2, va="center")

    # local vertical and libration angle
    ax.plot([0, 0], [0, 2.9], color=INK2, lw=0.7, ls=(0, (3, 2)))
    ax.add_patch(Arc((0, 0), 4.6, 4.6, theta1=90 - math.degrees(th), theta2=90, color=C1, lw=0.9))
    txt((0.18, 2.45), r"$\theta$", color=C1, fontsize=10)

    # tether, nodes and end bodies
    ax.plot(P[:, 0], P[:, 1], color=C1, lw=1.5, zorder=2)
    for k in range(1, n):
        ax.add_patch(Circle(P[k], 0.1, color=C1, zorder=3))
    ax.add_patch(Circle(P[0], 0.32, color=INK, zorder=3))
    ax.add_patch(Circle(P[-1], 0.22, color=C2, zorder=3))
    txt(P[0] + (-0.45, -0.05), "A: $m_A$ + reel ($L_d$)", ha="right", va="center")
    txt(P[-1] + (0.32, 0.05), "B: $m_B$", va="center")

    # node j = 2: mass
    j = 2
    txt(P[j] + 0.3 * nx, r"$j$: $m_j=\lambda l_0$", va="center")

    # segment 3-4: tension pair on the left
    a_, b_ = P[3], P[4]
    t = (b_ - a_) / np.linalg.norm(b_ - a_)
    sh = -0.32 * nx
    arrow(a_ + sh, a_ + sh + 0.4 * t, c=C2, lw=1.1)
    arrow(b_ + sh, b_ + sh - 0.4 * t, c=C2, lw=1.1)
    for p_ in (a_, b_):
        ax.plot(*np.array([p_, p_ + sh]).T, color=C2, lw=0.5)
    txt(0.5 * (a_ + b_) - 0.55 * nx, r"$T_j\,\mathbf{t}_j$", color=C2, ha="right", va="center")

    # bending angle at node 5
    k = 5
    ta = (P[k] - P[k - 1]) / np.linalg.norm(P[k] - P[k - 1])
    tb_ = (P[k + 1] - P[k]) / np.linalg.norm(P[k + 1] - P[k])
    ax.plot(*np.array([P[k], P[k] + 0.9 * ta]).T, color=C4, lw=0.7, ls=(0, (2, 1.2)))
    a1, a2 = (math.degrees(math.atan2(v[1], v[0])) for v in (ta, tb_))
    ax.add_patch(Arc(P[k], 1.5, 1.5, theta1=min(a1, a2), theta2=max(a1, a2), color=C4, lw=1.2))
    txt(P[k] + 0.45 * nx - 0.1 * ex, r"$\phi_k$; $EI/l_0$", color=C4, ha="left", va="center")

    # Kelvin-Voigt symbol beside segment 0-1 (right side)
    a = P[0] + 0.12 * ex + 0.7 * nx
    L0 = 0.85
    u, v = ex, -nx

    def q(sx, sy):
        return a + sx * L0 * u + sy * v
    zz = [q(0, 0.16), q(0.25, 0.16)] + [q(0.25 + 0.5 * m / 8, 0.16 + (0.11 if m % 2 else -0.11))
                                        for m in range(1, 8)] + [q(0.75, 0.16), q(1, 0.16)]
    zz = np.array(zz)
    ax.plot(zz[:, 0], zz[:, 1], color=INK, lw=0.7)
    for seg in [(q(0, -0.16), q(0.42, -0.16)), (q(0.58, -0.16), q(1, -0.16)),
                (q(0.42, -0.28), q(0.42, -0.04)), (q(0.58, -0.25), q(0.58, -0.07)),
                (q(0.42, -0.28), q(0.66, -0.28)), (q(0.42, -0.04), q(0.66, -0.04)),
                (q(0, -0.16), q(0, 0.16)), (q(1, -0.16), q(1, 0.16))]:
        g_ = np.array(seg)
        ax.plot(g_[:, 0], g_[:, 1], color=INK, lw=0.7)
    txt(q(1.0, 0.0) + 0.45 * nx + 0.1 * ex, "$EA$, $C_A$\n(tension only)", fontsize=8, va="center")

    # unstretched segment and total lengths (right side)
    off = 4.6 * nx
    q0, q1 = P[0] + off, P[6] - 0.10 * nx + off
    ax.add_patch(FancyArrowPatch(tuple(q0), tuple(q1), arrowstyle="<|-|>", mutation_scale=6,
                                 color=INK2, lw=0.7))
    txt(0.5 * (q0 + q1) + 0.2 * nx, r"$L=n\,l_0$", color=INK2, ha="left", va="center")
    r0, r1 = P[3] + 1.1 * nx, P[4] + 1.1 * nx
    ax.add_patch(FancyArrowPatch(tuple(r0), tuple(r1), arrowstyle="<|-|>", mutation_scale=5,
                                 color=INK2, lw=0.6))
    txt(0.5 * (r0 + r1) - 0.3 * nx, r"$l_0$", color=INK2, ha="center", va="center")
    ax.set_xlim(-7.3, 6.9)
    ax.set_ylim(-1.7, 6.9)


def fig_saddle(Lb=3.0):
    from matplotlib.colors import TwoSlopeNorm
    g = 9.80665
    w = math.sqrt(0.153 * g / Lb)          # same slope number as the 6 m design point
    tb = Table.saddle(w, g)
    fig = plt.figure(figsize=(W2, 2.9))
    ax0 = fig.add_axes([0.0, 0.0, 0.47, 1.0])
    _schematic(ax0)
    fig.text(0.01, 0.97, "(a)", fontsize=10, fontweight="bold", va="top")
    ax = fig.add_axes([0.43, -0.04, 0.6, 1.08], projection="3d")
    ax.computed_zorder = False
    x = np.linspace(-1.0, 1.4, 97) * Lb
    y = np.linspace(-1.1, 1.1, 89) * Lb
    X, Y = np.meshgrid(x, y)
    Z = tb.h(X, Y)
    norm = TwoSlopeNorm(vmin=Z.min(), vcenter=0.0, vmax=Z.max())
    fc = plt.get_cmap("RdBu_r")(norm(Z) * 0.8 + 0.1)          # blue below, red above the centre
    ax.plot_surface(X, Y, Z, facecolors=fc, linewidth=0, antialiased=True, rstride=1, cstride=1,
                    shade=False, alpha=0.95, zorder=1)
    # level curves h = const (hyperbolas of the saddle), drawn on the surface
    for lev in np.arange(-1.4, 0.81, 0.2):
        cs = plt.figure().add_subplot().contour(X, Y, Z, levels=[lev])
        for path in cs.allsegs[0]:
            ax.plot(path[:, 0], path[:, 1], np.full(len(path), lev) + 0.005,
                    color="#000000" if abs(lev) < 1e-9 else "#555555",
                    lw=0.9 if abs(lev) < 1e-9 else 0.45, alpha=0.8, zorder=3)
        plt.close(cs.axes.figure)
    # principal sections through the axis: falls along x, rises along y
    ax.plot(x, 0 * x, tb.h(x, 0 * x) + 0.01, color="#1f3f8f", lw=2.0, zorder=5)
    ax.plot(0 * y, y, tb.h(0 * y, y) + 0.01, color="#a11d1d", lw=2.0, zorder=5)
    nodes = pickle.load(open(os.path.join(ROOT, "results", "fig1_nodes.pkl"), "rb"))
    for key in ("Q0", "Q133"):
        Q = nodes[key] * Lb                           # node positions of the simulation
        zq = tb.h(Q[:, 0], Q[:, 1]) + 0.03
        ax.plot(Q[:, 0], Q[:, 1], zq, color="#111111", lw=1.6, marker="o", ms=2.6, zorder=10)
        ax.scatter([Q[0, 0]], [Q[0, 1]], [zq[0]], color="#111111", s=30, depthshade=False, zorder=11)
        ax.scatter([Q[-1, 0]], [Q[-1, 1]], [zq[-1]], color="#ffffff", edgecolor="#111111", s=24,
                   depthshade=False, zorder=11)
    ax.plot([0, 0], [0, 0], [0, 0.9], color=INK, lw=1.0, zorder=12)   # rotation axis
    ax.text(0, 0, 1.0, r"$\omega$", fontsize=9, ha="center", zorder=12)
    ax.text2D(0.62, 0.95, "section $y=0$: falls along $x$", color="#1f3f8f", fontsize=8,
              transform=ax.transAxes)
    ax.text2D(0.62, 0.88, "section $x=0$: rises along $y$", color="#a11d1d", fontsize=8,
              transform=ax.transAxes)
    ax.set_xlabel("$x$ (radial) [m]", labelpad=-3, fontsize=8.5)
    ax.set_ylabel("$y$ (along-track) [m]", labelpad=-3, fontsize=8.5)
    ax.set_zlabel("$h$ [m]", labelpad=-4, fontsize=8.5)
    ax.set_zticks([-1.0, 0.0])
    ax.tick_params(pad=-2, labelsize=7.5)
    ax.view_init(elev=28, azim=-50)
    ax.set_box_aspect((np.ptp(x), np.ptp(y), np.ptp(Z)))   # true scale
    ax.text2D(0.02, 0.93, "(b)", transform=ax.transAxes, fontsize=10, fontweight="bold")
    save(fig, "fig1_saddle")


# ------------------------------------------------------------------ Fig. 2 complete similarity
def fig_complete():
    fig, axs = plt.subplots(1, 2, figsize=(W2, 2.6))
    p = res["A_proto"]
    styles = [("A_2km", "#a11d1d", (0, (4, 2)), "$L=2$ km, LEO"),
              ("A_200m", "#1b6e2f", (0, (1, 1.5)), "$L=200$ m, LEO"),
              ("A_6m", "#1f5fbf", (0, (6, 2, 1, 2)), r"$L=6$ m, $\Omega=0.5$ rad/s")]
    seg = -1
    axs[0].plot(p["tau"] / (2 * np.pi), deg(p["theta"]), color="#9a9a9a", lw=3.6, alpha=0.6,
                label="prototype, $L=20$ km, LEO")
    axs[1].plot(p["tau"] / (2 * np.pi), p["T"][:, seg], color="#9a9a9a", lw=3.6, alpha=0.6)
    mk = ["s", "^", "o"]
    for i, (k, c, ls, lab) in enumerate(styles):
        r = res[k]
        me = (20 + 25 * i, 75)        # staggered markers, so that coincident curves stay visible
        axs[0].plot(r["tau"] / (2 * np.pi), deg(r["theta"]), color=c, ls=ls, lw=1.3, label=lab,
                    marker=mk[i], ms=3.2, markevery=me, mfc="white", mew=1.0)
        axs[1].plot(r["tau"] / (2 * np.pi), r["T"][:, seg], color=c, ls=ls, lw=1.3,
                    marker=mk[i], ms=3.2, markevery=me, mfc="white", mew=1.0)
    axs[0].set_xlabel(r"$\tau/2\pi$ (orbits)")
    axs[0].set_ylabel(r"libration angle $\theta$ [deg]")
    axs[1].set_xlabel(r"$\tau/2\pi$ (orbits)")
    axs[1].set_ylabel(r"$\hat T$ at end-body B")
    panel(axs[0], "(a)")
    panel(axs[1], "(b)")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, handlelength=2.6, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    save(fig, "fig2_complete_similarity")


# ------------------------------------------------------------------ Fig. 3 Pi_e distortion
def fig_pie():
    B = S["B"]
    f = np.array([float(k.split("_")[-1]) for k in B])
    o = np.argsort(f)
    f = f[o]
    et = np.array([B[k]["e_theta"] for k in B])[o]
    eT = np.array([B[k]["e_T"] for k in B])[o]
    fig, ax = plt.subplots(figsize=(W1, 2.5))
    ff = np.logspace(math.log10(f.min()), math.log10(f.max()), 4001)
    law = 1.7e-4 * np.abs(1 / ff - 1)
    ax.loglog(ff, law, color="#9a9a9a", lw=3.0, alpha=0.6, solid_capstyle="butt",
              label=r"$1.7\times10^{-4}\,|\Pi_{e,p}/\Pi_{e,m}-1|$")
    gap = np.where(f < 1.0)[0][-1] + 1                 # deviation vanishes at f = 1
    fx = np.insert(f, gap, np.nan)
    ax.loglog(fx, np.insert(et, gap, np.nan), "o-", color="#1f5fbf", ms=4.5, lw=1.0,
              label=r"libration, $e_\theta$")
    ax.loglog(fx, np.insert(eT, gap, np.nan), "s-", color="#a11d1d", ms=4.5, lw=1.0,
              label=r"tension, $e_T$")
    E = S.get("E", {})
    for k, mk, lab in [("taut", "^", "Dyneema in LEO, taut"), ("mild", "v", "Dyneema in LEO, mild slack")]:
        ks = [q for q in E if q.endswith("_" + k)]
        if ks:
            x = [E[q]["Pi_e_ratio"] for q in ks]
            ax.loglog(x, [E[q]["e_theta"] for q in ks], mk, mfc="none", mec="#1b6e2f", ms=6, mew=1.3,
                      label=lab + r" ($e_\theta$)")
            ax.loglog(x, [E[q]["e_T"] for q in ks], mk, mfc="none", mec="#222222", ms=6, mew=1.3,
                      label=lab + r" ($e_T$)")
    ax.axvline(1.0, color="#222222", lw=1.0, ls=(0, (2, 2)), zorder=1)
    ax.text(1.15, 0.97, "complete\nsimilarity", transform=ax.get_xaxis_transform(), fontsize=8,
            color="#222222", va="top", ha="left")
    ax.set_ylim(5e-6, None)                        # the law dips to zero at f = 1
    ax.set_xlabel(r"distortion $\Pi_e^{model}/\Pi_e^{proto}$")
    ax.set_ylabel("normalised RMS deviation")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=1, fontsize=8,
              handlelength=1.8)
    save(fig, "fig3_Pie_distortion")


# ------------------------------------------------------------------ Fig. 4 bending distortion
def fig_bending():
    fig, axs = plt.subplots(1, 2, figsize=(W2, 2.95))
    ref = res["C_severe_ref"]
    fb = S["fb_steel"]
    kst = [k for k in res if k.startswith("C_severe_") and k != "C_severe_ref"
           and abs(float(k.rsplit("_", 1)[1]) / fb - 1) < 1e-2][0]
    st = res[kst]
    axs[0].plot(ref["tau"] / (2 * np.pi), ref["D"], color="#222222", lw=0.9,
                label=r"$\Pi_b$ matched")
    axs[0].plot(st["tau"] / (2 * np.pi), st["D"], color="#a11d1d", lw=1.1, ls=(0, (4, 2)),
                label=r"$\Pi_b \times 7.2\cdot10^{6}$ (steel wire)")
    axs[0].set_xlabel(r"$\tau/2\pi$ (orbits)")
    axs[0].set_ylabel(r"distance A$-$B, $|\mathbf{r}_B-\mathbf{r}_A|/L$")
    axs[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.31), ncol=2, fontsize=8,
                  handlelength=2.2, columnspacing=1.2)
    panel(axs[0], "(a)")

    ax = axs[1]
    for lvl, c, mk, lab in [("taut", "#1b6e2f", "^", "taut"), ("mild", "#1f5fbf", "o", "mild slack"),
                            ("severe", "#a11d1d", "s", "severe slack")]:
        D = S[f"C_{lvl}"]
        ks = [k for k in D if k.startswith("C_")]
        f = np.array([float(k.rsplit("_", 1)[1]) for k in ks])
        e = np.array([max(D[k]["e_T"], 1e-9) for k in ks])
        o = np.argsort(f)
        ax.loglog(f[o], e[o], marker=mk, color=c, ms=4.5, lw=1.0, label=lab)
    ax.axvline(fb, color=INK2, lw=0.8, ls=":")
    ax.text(fb / 1.5, 3e-6, "steel\nwire", color=INK2, fontsize=8, ha="right")
    ax.set_xlabel(r"distortion $\Pi_b^{model}/\Pi_b^{proto}$")
    ax.set_ylabel(r"tension deviation $e_T$")
    ax.set_ylim(1e-8, 1)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.31), ncol=3, fontsize=8,
              handlelength=1.8, columnspacing=1.2)
    panel(ax, "(b)")
    fig.tight_layout()
    save(fig, "fig4_bending_distortion")


# ------------------------------------------------------------------ Fig. 5 testbed
def fig_testbed():
    fig, axs = plt.subplots(1, 3, figsize=(W2, 3.2), gridspec_kw={"width_ratios": [1.1, 0.95, 1.45]})
    o = res["D_orbit_w0.5"]
    sd = res["D_saddle_w0.5_pf0"]
    fl = res["D_flat"]
    ax = axs[0]
    ax.plot(o["tau"] / (2 * np.pi), deg(o["theta"]), color="#222222", lw=0.9, label="Hill field")
    ax.plot(sd["tau"] / (2 * np.pi), deg(sd["theta"]), color="#a11d1d", lw=1.1, ls=(0, (4, 2)),
            label=r"saddle, $\Pi_s=0.15$")
    ax.plot(fl["tau"] / (2 * np.pi), deg(fl["theta"]), color="#1b6e2f", lw=1.1, label="flat table")
    ax.set_xlabel(r"$\tau/2\pi$")
    ax.set_ylabel(r"$\theta$ [deg]")
    ax.set_ylim(-24, 24)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.38), fontsize=8, ncol=2,
              handlelength=2.0, columnspacing=0.8)
    panel(ax, "(a)")

    D = {k: v for k, v in S["D"].items() if k.startswith("D_saddle_w")}
    ax = axs[1]
    pts = sorted([(v["Pi_s"], v["e_theta"], abs(1 - v["freq_ratio"])) for v in D.values()
                  if v["mu"] == 0.0])
    ps, et, ef = map(np.array, zip(*pts))
    xx = np.logspace(np.log10(ps.min()), np.log10(0.15), 50)
    ax.loglog(xx, 8 * xx**2, color="#9a9a9a", lw=3.0, alpha=0.6, solid_capstyle="butt",
              label=r"$8\,\Pi_s^2$ and $1.1\,\Pi_s^2$")
    ax.loglog(xx, 1.1 * xx**2, color="#9a9a9a", lw=3.0, alpha=0.6, solid_capstyle="butt")
    ax.loglog(ps, et, "o-", color="#1f5fbf", ms=4, lw=1.0, label=r"libration, $e_\theta$")
    ax.loglog(ps, ef, "s-", color="#a11d1d", ms=4, lw=1.0,
              label=r"frequency, $1-\omega_{lib}/\omega_{lib}^{\rm Hill}$")
    ax.set_xlabel(r"$\Pi_s=\omega^2L/g$")
    ax.set_ylabel("deviation")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.38), fontsize=8, ncol=1,
              handlelength=2.0)
    panel(ax, "(b)")

    ax = axs[2]
    from matplotlib.colors import Normalize
    from matplotlib.patches import Rectangle
    ws = sorted({float(k.split("_w")[1].split("_")[0]) for k in D})
    pfs = [0.0, 0.001, 0.01, 0.03, 0.1]
    ps_of = {w: D[f"D_saddle_w{w:g}_pf0"]["Pi_s"] for w in ws}
    cmap, norm = plt.get_cmap("Reds"), Normalize(vmin=-3, vmax=0)
    for ix, w in enumerate(ws):
        for iy, pf in enumerate(pfs):
            k = f"D_saddle_w{w:g}_pf{pf:g}"
            if k in D:
                e = D[k]["e_theta"]
                c = cmap(norm(np.log10(e)))
                ax.add_patch(Rectangle((ix, iy), 1, 1, facecolor=c, edgecolor="white", lw=1.0))
                txt = f"{100 * e:.0f}" if e >= 0.01 else f"{100 * e:.1g}"
                ax.text(ix + 0.5, iy + 0.5, txt, ha="center", va="center", fontsize=7.5 if len(txt) <= 2 else 6.2,
                        color="white" if np.log10(e) > -1.2 else INK)
            else:
                ax.add_patch(Rectangle((ix, iy), 1, 1, facecolor="white", edgecolor="#bbbbbb",
                                       lw=0.6, hatch="////"))
                ax.text(ix + 0.5, iy + 0.5, "n.c.", ha="center", va="center", fontsize=6.5,
                        color=INK2, bbox=dict(fc="white", ec="none", pad=0.5))
    # window of Eq. (window): Pi_s <~ 0.08 and Pi_f <~ 1e-2, deviations of about 5 %
    nwx = sum(ps_of[w] < 0.08 for w in ws)
    ax.add_patch(Rectangle((0, 0), nwx, 3, fill=False, edgecolor="#111111", lw=2.0, zorder=5))
    ax.set_xlim(0, len(ws))
    ax.set_ylim(0, len(pfs))
    ax.set_xticks(np.arange(len(ws)) + 0.5)
    ax.set_xticklabels([f"{ps_of[w]:.1g}" if ps_of[w] < 0.01 else f"{ps_of[w]:.2g}" for w in ws], rotation=45, ha="right", rotation_mode="anchor")
    ax.set_yticks(np.arange(len(pfs)) + 0.5)
    ax.set_yticklabels(["0", r"$10^{-3}$", r"$10^{-2}$", "0.03", "0.1"])
    ax.tick_params(length=0)
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xlabel(r"$\Pi_s$")
    ax.set_ylabel(r"$\Pi_f=\mu g/(\omega^2L)$")
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    cb = fig.colorbar(sm, ax=ax, pad=0.03)
    cb.set_label(r"$\log_{10} e_\theta$")
    cb.outline.set_linewidth(0.4)
    panel(ax, "(c)")
    fig.tight_layout()
    save(fig, "fig5_testbed")


# ------------------------------------------------------------------ Fig. 6 manoeuvres
def fig_manoeuvres():
    f = os.path.join(ROOT, "results", "manoeuvres.pkl")
    if not os.path.exists(f):
        return
    M = pickle.load(open(f, "rb"))
    fig, axs = plt.subplots(1, 3, figsize=(W2, 2.55), sharey=False)
    lines = [("proto", "20 km prototype in orbit", "#222222", "-", 0.9),
             ("saddle_w0.5", r"saddle, $\Pi_s=0.15$", "#a11d1d", (0, (4, 2)), 1.1),
             ("saddle_w0.25_pf0.01", r"saddle, $\Pi_s=0.038$, $\Pi_f=0.01$", "#1f5fbf", "-", 1.1)]
    titles = {"dep": "deployment", "ret": "retrieval", "cap": "capture"}
    hl = None
    for k, (kind, ax) in enumerate(zip(("dep", "ret", "cap"), axs)):
        r = M[f"{kind}_proto"]
        if kind != "cap":
            a2 = ax.twinx()
            hl, = a2.plot(r["tau"] / (2 * np.pi), r["ell"], color="#222222", lw=0.9, ls="-.",
                          label=r"deployed length $L_d/L$ (right axis)")
            a2.set_ylim(0, 1.6)
            a2.set_yticks([0.25, 1.0])
            a2.tick_params(labelsize=8, colors=INK2)
            a2.spines["right"].set_visible(True)
            a2.grid(False)
            a2.set_ylabel(r"$L_d/L$", fontsize=8.5, color=INK2, labelpad=1)
            ax.set_zorder(a2.get_zorder() + 1)
            ax.patch.set_visible(False)
        else:
            ax.axvline(3.2 / (2 * np.pi), color=INK2, lw=0.8, ls=":")
            ax.text(3.2 / (2 * np.pi) + 0.03, 0.96, "capture", transform=ax.get_xaxis_transform(),
                    fontsize=6.5, color=INK2, va="top")
        for tag, lab, c, ls, lw in lines:
            r = M[f"{kind}_{tag}"]
            ax.plot(r["tau"] / (2 * np.pi), deg(r["theta"]), color=c, ls=ls, lw=lw, label=lab)
        ax.set_xlabel(r"$\tau/2\pi$ (orbits)")
        ax.set_title(titles[kind])
        panel(ax, "(" + "abc"[k] + ")")
    axs[0].set_ylabel(r"libration angle $\theta$ (deg)")
    axs[2].set_ylim(-26, 14)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h + [hl], l + [hl.get_label()], loc="lower center", ncol=2,
               bbox_to_anchor=(0.5, -0.02), fontsize=8.5)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    save(fig, "fig6_manoeuvres")


# ------------------------------------------------------------------ Fig. S2 release (supplementary)
def fig_release():
    f = os.path.join(ROOT, "results", "hook.pkl")
    if not os.path.exists(f):
        return
    H = pickle.load(open(f, "rb"))
    envs = [("proto", "20 km prototype in orbit", "#222222", "-", 0.9),
            ("saddle0.153", r"saddle, $\Pi_s=0.15$", "#a11d1d", (0, (4, 2)), 1.1),
            ("saddle0.038", r"saddle, $\Pi_s=0.038$", "#1f5fbf", "-", 1.1),
            ("flat", "flat table", "#1b6e2f", "-.", 1.0)]
    fig, axs = plt.subplots(1, 3, figsize=(W2, 3.0))
    # (a) pendular hook before and after release
    ax = axs[0]
    for tag, lab, c, ls, lw in envs:
        r = H[f"pend_{tag}"]
        th = r.get("theta", r["theta_norelease"])
        ax.plot(r["tau"] / (2 * np.pi), deg(th), color=c, ls=ls, lw=lw, label=lab)
    ax.axvline(H["pend_proto"]["tau_r"] / (2 * np.pi), color=INK2, lw=0.8, ls=":")
    ax.set_xlabel(r"$\tau/2\pi$ (orbits)")
    ax.set_ylabel(r"$\theta$ (deg)")
    ax.set_title("pendular hook")
    # (b) rotovator spin rate in the Hill frame until release
    ax = axs[1]
    for sig, c0 in ((3, 0), (8, 1)):
        for tag, lab, c, ls, lw in envs:
            r = H[f"rot{sig}_{tag}"]
            k = r["tau"] <= r["tau_r"]
            rate = np.gradient(r["theta_norelease"], r["tau"])
            ax.plot(r["tau"][k] / (2 * np.pi), rate[k] / (sig - 1), color=c, ls=ls, lw=lw)
        ax.text(r["tau_r"] / (2 * np.pi), 1.0, rf"  $\sigma={sig}$", fontsize=8, color=INK2,
                va="bottom")
    ax.set_xlabel(r"$\tau/2\pi$ (orbits)")
    ax.set_ylabel(r"$\dot\theta/[(\sigma-1)W]$")
    ax.set_title("rotovator, until release")
    # (c) payload free flight after release
    ax = axs[2]
    for mode in ("pend", "rot3", "rot8"):
        for tag, lab, c, ls, lw in envs:
            r = H[f"{mode}_{tag}"]
            if "pay_r" not in r:
                continue
            ref = H[f"{mode}_proto"]
            n = int(np.searchsorted(r["pay_tau"] - r["pay_tau"][0],
                                    H_exit(ref) + 1e-12)) + 1
            p = r["pay_r"][:n]
            ax.plot(p[:, 1], p[:, 0], color=c, ls=ls, lw=lw)
        p0 = H[f"{mode}_proto"]["pay_r"][0]
        ax.plot(p0[1], p0[0], "o", color=INK, ms=2.5)
        lab = "pendular" if mode == "pend" else rf"$\sigma={mode[3:]}$"
        pe = H[f"{mode}_proto"]["pay_r"][min(n, len(ref["pay_r"])) - 1]
        ax.annotate(lab, (pe[1], pe[0]), fontsize=8, color=INK2,
                    xytext=(-4, 2) if mode == "pend" else (3, 0), ha="right" if mode == "pend" else "left",
                    textcoords="offset points")
    ax.set_xlabel(r"$y/L$ (along-track)")
    ax.set_ylabel(r"$x/L$ (radial)")
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_title("payload after release")
    for k, ax in enumerate(axs):
        t = ax.get_title()
        ax.set_title("")
        ax.set_title(t, loc="right")
        panel(ax, "(" + "abc"[k] + ")")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.01), fontsize=8.5)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    save(fig, "figS1_release")


def H_exit(ref, r_exit=1.5):
    """Flight time of the reference payload until it is r_exit L from the centre."""
    tr = ref["pay_tau"] - ref["pay_tau"][0]
    inside = np.linalg.norm(ref["pay_r"], axis=1) <= r_exit
    return float(tr[np.where(inside)[0][-1]])


if __name__ == "__main__":
    fig_saddle()
    fig_complete()
    fig_pie()
    fig_bending()
    fig_testbed()
    fig_manoeuvres()
    fig_release()
    print("figures written to", FIG)
