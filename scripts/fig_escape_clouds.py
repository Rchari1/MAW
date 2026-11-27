"""
GR escape figure of the Letter.

  (a) percentage of evaporated ions that escape against launch radius (output/spallation/summary.json,
      written by scripts/repro_escape.py): exact Schwarzschild and Newtonian classification, and SERPENS
      integrations with Newtonian gravity and the REBOUNDx 1PN force.
  (b, c) the same 2000 ions launched at 10 r_s, integrated with Newtonian gravity (b) and with the 1PN force
      (c), sampled for constant launching over 300 r_s/c (scripts/serpens_clouds.ion_cloud), coloured by
      their SERPENS DTFE projected density, with the Delaunay tessellation and the radial field lines of
      the black hole.

    PYTHONPATH=. .venv/bin/python scripts/fig_escape_clouds.py
"""
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.patches import Circle

from src.paperstyle import column_figsize, PALETTE
from scripts.paper_figures import style
from scripts.serpens_clouds import ion_cloud, dtfe_2d

OUT = "output/spallation/summary.json"
FIG = "Paper/BlackHole_Paper/Figures/spallation_escape.png"


def curve(ax):
    summ = json.load(open(OUT))["outcomes"]
    r0 = np.array([r["r0"] for r in summ])
    ax.plot(r0, [100 * r["schwarzschild"]["escaped"] for r in summ], "-", color="black", lw=1.2,
            label="exact Schwarzschild (analytic)")
    ax.plot(r0, [100 * r["newtonian"]["escaped"] for r in summ], "--", color="0.6", lw=1.0,
            label="Newtonian (analytic)")
    mc = [r for r in summ if "mc_newtonian" in r]
    ax.errorbar([r["r0"] for r in mc], [100 * r["mc_newtonian"]["escaped"] for r in mc],
                yerr=[100 * r["mc_newtonian_esc_err"] for r in mc], fmt="o", ms=3.2, color=PALETTE["blue"],
                label="SERPENS, Newtonian")
    mc = [r for r in summ if "mc_1pn" in r]
    ax.errorbar([r["r0"] for r in mc], [100 * r["mc_1pn"]["escaped"] for r in mc],
                yerr=[100 * r["mc_1pn_esc_err"] for r in mc], fmt="s", ms=3.2, color=PALETTE["red"],
                label="SERPENS, REBOUNDx 1PN")
    ax.set_xscale("log")
    ax.set_xticks([4, 5, 10, 20, 50]); ax.set_xticklabels(["4", "5", "10", "20", "50"])
    ax.minorticks_off()
    ax.set_ylim(0, 7.5)
    ax.set_xlabel(r"launch radius $r_0\ [r_s]$", labelpad=1)
    ax.set_ylabel("ions escaping [%]")
    ax.legend(loc="upper right", frameon=False, fontsize=5.8)
    ax.text(0.02, 0.95, "(a)", transform=ax.transAxes, va="top")


def cloud(ax, gr, norm=None, L=40):
    pts, vel, fate = ion_cloud(gr)
    xy = pts[:, :2]
    rho, tri = dtfe_2d(xy, vel[:, :2])
    for phi in np.linspace(0, 2 * np.pi, 12, endpoint=False):
        c, s = np.cos(phi), np.sin(phi)
        ax.plot([3.2 * c, 60 * c], [3.2 * s, 60 * s], color="0.62", lw=0.4, zorder=0.5)
        ax.annotate("", xy=(30 * c, 30 * s), xytext=(36 * c, 36 * s), zorder=0.6,
                    arrowprops=dict(arrowstyle="-|>", lw=0.4, color="0.62", mutation_scale=5))
    ax.triplot(xy[:, 0], xy[:, 1], tri.simplices, color="0.35", lw=0.07, alpha=0.45, zorder=1)
    if norm is None:
        norm = LogNorm(np.percentile(rho, 2), np.percentile(rho, 99.8))
    o = np.argsort(rho)
    sc = ax.scatter(xy[o, 0], xy[o, 1], c=rho[o], s=0.6, lw=0, cmap="PuBu", norm=norm, zorder=2, rasterized=True)
    ax.add_patch(Circle((0, 0), 1.0, color="black", zorder=5))
    ax.add_patch(Circle((0, 0), 3.0, fill=False, ls="--", lw=0.7, ec="black", zorder=5))
    ax.add_patch(Circle((0, 0), 10.0, fill=False, ls=":", lw=0.8, ec="black", zorder=5))
    ax.set_xlim(-L, L); ax.set_ylim(-L, L); ax.set_aspect("equal")
    ax.set_xticks([-30, 0, 30]); ax.set_yticks([-30, 0, 30])
    r = np.linalg.norm(pts, axis=1)
    ax.text(0.96, 0.04, rf"$r>20\,r_s$: {100 * np.mean(r > 20):.0f}%", transform=ax.transAxes, ha="right",
            va="bottom", fontsize=5.8, zorder=10, bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85))
    stats = {"n_launched": int(fate.size), "escaped_frac_T": float(np.mean(fate == 1)),
             "plunged_frac": float(np.mean(fate == 0)), "frac_samples_beyond_20rs": float(np.mean(r > 20))}
    return sc, norm, stats


def main():
    style()
    fig = plt.figure(figsize=column_figsize(0.98))
    gs = fig.add_gridspec(2, 2, height_ratios=[0.8, 1.0], hspace=0.3, wspace=0.08,
                          left=0.14, right=0.86, bottom=0.075, top=0.985)
    ax = fig.add_subplot(gs[0, :])
    curve(ax)
    bx, cx = fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])
    sc, norm, s_n = cloud(bx, False)
    _, _, s_1 = cloud(cx, True, norm)
    bx.set_xlabel(r"$x\ [r_s]$", labelpad=1); cx.set_xlabel(r"$x\ [r_s]$", labelpad=1)
    bx.set_ylabel(r"$y\ [r_s]$", labelpad=0); cx.set_yticklabels([])
    for a, t in ((bx, "(b) Newtonian"), (cx, "(c) 1PN")):
        a.text(0.04, 0.96, t, transform=a.transAxes, va="top", fontsize=6.5, zorder=10,
               bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85))
    pos = cx.get_position()
    cax = fig.add_axes([pos.x1 + 0.015, pos.y0, 0.025, pos.height])
    cb = fig.colorbar(sc, cax=cax)
    cb.set_label("ion density (DTFE)", fontsize=6); cb.ax.tick_params(labelsize=5.5)
    fig.savefig(FIG, dpi=300)
    print({"newtonian": s_n, "1pn": s_1})


if __name__ == "__main__":
    main()
