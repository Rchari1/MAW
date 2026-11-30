"""
GR escape figure of the Letter.

  (a) percentage of evaporated ions that escape against launch radius (output/spallation/summary.json,
      written by scripts/repro_escape.py): exact Schwarzschild and Newtonian classification, and SERPENS
      integrations with Newtonian gravity and the REBOUNDx 1PN force.
  (b) the exact-GR energy regimes: 20 000 ions launched at 10 r_s in the plane of specific angular momentum and
      energy, coloured by outcome, with the escape threshold E = 1 and the barrier between the ISCO and r0.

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
from src import bh_spallation as bs
from src.bh_spallation import SpallationConfig, classify_central, ESCAPED

OUT = "output/spallation/summary.json"
FIG = "Paper/BlackHole_Paper/Figures/spallation_escape.png"


def curve(ax):
    summ = json.load(open(OUT))["outcomes"]
    r0 = np.array([r["r0"] for r in summ])
    ax.plot(r0, [100 * r["schwarzschild"]["escaped"] for r in summ], "-", color="black", lw=1.2,
            label="exact GR (Schwarzschild geodesics)")
    ax.plot(r0, [100 * r["newtonian"]["escaped"] for r in summ], "--", color="0.6", lw=1.0,
            label="Newtonian (analytic)")
    mc = [r for r in summ if "mc_newtonian" in r]
    ax.errorbar([r["r0"] for r in mc], [100 * r["mc_newtonian"]["escaped"] for r in mc],
                yerr=[100 * r["mc_newtonian_esc_err"] for r in mc], fmt="o", ms=3.2, color=PALETTE["blue"],
                label="SERPENS, Newtonian")
    mc = [r for r in summ if "mc_1pn" in r]
    ax.errorbar([r["r0"] for r in mc], [100 * r["mc_1pn"]["escaped"] for r in mc],
                yerr=[100 * r["mc_1pn_esc_err"] for r in mc], fmt="s", ms=3.2, color=PALETTE["red"],
                label="SERPENS, 1PN approximation")
    ax.set_xscale("log")
    ax.set_xticks([4, 5, 10, 20, 50]); ax.set_xticklabels(["4", "5", "10", "20", "50"])
    ax.minorticks_off()
    ax.set_ylim(0, 7.5)
    ax.set_xlabel(r"launch radius $r_0\ [r_s]$", labelpad=1)
    ax.set_ylabel("ions escaping [%]")
    ax.legend(loc="upper right", frameon=False, fontsize=5.8)
    ax.text(0.02, 0.95, "(a)", transform=ax.transAxes, va="top")


def energy_regimes(ax, r0=10.0, n=20000, seed=31):
    """
    Exact Schwarzschild classification of ions launched at r0 in the (L, E) plane (c = r_s = 1; speeds measured
    by a static observer): E = gamma (1 - 1/x)^1/2, L = gamma x v_t. Ions with E >= 1 escape; ions with E above the
    potential barrier V(L) between the ISCO and r0 reach the ISCO; the rest stay bound and fall back into the flow.
    """
    cfg = SpallationConfig(r0=r0, n_particles=n, seed=seed)
    pos, vel = bs._launch(cfg, np.random.default_rng(seed))
    fate = classify_central(pos, vel, "schwarzschild")
    x = np.linalg.norm(pos, axis=1)
    rhat = pos / x[:, None]
    v_r = np.sum(vel * rhat, axis=1)
    v_t = np.linalg.norm(vel - v_r[:, None] * rhat, axis=1)
    g = 1 / np.sqrt(1 - np.sum(vel ** 2, axis=1))
    E, L = g * np.sqrt(1 - 1 / x), g * x * v_t
    cols = {bs.PLUNGE: "0.55", bs.RETAINED: PALETTE["blue"], ESCAPED: PALETTE["red"]}
    names = {bs.PLUNGE: r"bound ($\mathcal{E}<1$): crosses the ISCO", bs.RETAINED: "bound, stays out",
             ESCAPED: r"unbound ($\mathcal{E}\geq1$): escapes"}
    for k in (bs.PLUNGE, bs.RETAINED, ESCAPED):
        m = fate == k
        if not m.any():
            continue
        ax.scatter(L[m], E[m], s=0.6 if k != ESCAPED else 1.4, lw=0, color=cols[k], rasterized=True,
                   label=f"{names[k]} ({100 * m.mean():.1f}%)", zorder=2 if k != ESCAPED else 3)
    Lg = np.linspace(0, 2.3, 400)
    y_in = np.linspace(3.0, r0, 400)
    barrier = np.sqrt(np.max((1 - 1 / y_in[None, :]) * (1 + Lg[:, None] ** 2 / y_in[None, :] ** 2), axis=1))
    E_launch = np.sqrt((1 - 1 / r0) * (1 + Lg ** 2 / r0 ** 2))
    ax.axhline(1.0, color="black", lw=0.8, zorder=4)
    ax.plot(Lg, E_launch, color="0.3", lw=0.6, ls=":", zorder=4)
    ax.text(0.05, 1.002, r"$\mathcal{E}=1$", fontsize=5.6, va="bottom", zorder=5)
    ax.text(2.0, np.interp(2.0, Lg, E_launch) + 0.0015, "launched at rest", fontsize=5.4, ha="center", va="bottom",
            color="0.3", rotation=8, zorder=5)
    L_isco = np.sqrt(3.0)                              # circular orbit at the ISCO; no barrier below this
    ax.axvline(L_isco, color="0.2", lw=0.7, ls="--", zorder=4)
    ax.text(L_isco + 0.03, 1.024, "ISCO orbit,\n" r"$\mathcal{L}=\sqrt{3}\,r_sc$:" "\nno barrier below", fontsize=5.4,
            ha="left", va="top", zorder=5)
    ax.set_xlim(0, 2.3); ax.set_ylim(0.945, 1.03)
    ax.set_xlabel(r"specific angular momentum $\mathcal{L}\ [r_s c]$", labelpad=1)
    ax.set_ylabel(r"specific energy $\mathcal{E}$")
    ax.legend(loc="center right", bbox_to_anchor=(0.995, 0.56), frameon=True, framealpha=0.92, edgecolor="none", fontsize=5.6, markerscale=4, handletextpad=0.3)
    ax.text(0.02, 0.95, "(b)", transform=ax.transAxes, va="top")
    return {k: float(np.mean(fate == v)) for k, v in (("plunge", bs.PLUNGE), ("retained", bs.RETAINED),
                                                       ("escaped", ESCAPED))}


def main():
    style()
    fig = plt.figure(figsize=column_figsize(1.0))
    gs = fig.add_gridspec(2, 1, height_ratios=[0.8, 1.0], hspace=0.3, left=0.15, right=0.97, bottom=0.075, top=0.985)
    ax = fig.add_subplot(gs[0])
    curve(ax)
    st = energy_regimes(fig.add_subplot(gs[1]))
    fig.savefig(FIG, dpi=300)
    print(st)


if __name__ == "__main__":
    main()
