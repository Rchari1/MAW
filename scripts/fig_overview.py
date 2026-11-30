"""
Figure 0 of the Letter: mass regimes and the histories of the two polluted systems.

  (a) The bodies of the two systems by mass and by the gravitational energy per proton at their surface,
      G M m_p / R (for the black hole, at the ISCO and at the 10 r_s launch radius), with the spallation
      thresholds: 10 MeV for 16O(p,x)9Be (Doyle et al. 2021) and 34.7 MeV for alpha + alpha -> 7Li + p.
      Only gas near a black hole is bound deeply enough for its ions to reach them; around the white dwarf
      the MeV protons must come from a planet's radiation belt.
        moon        4e23 g, R = 419 km (Doyle et al.: 1.3 g cm^-3)
        planet      Jupiter, 1.898e30 g, 71 492 km
        companion   A0620-00 K dwarf: M = 0.060 x 6.6 Msun, R = Eggleton R_L for q = 0.060, P = 7.75 h
        Sun         1 Msun, 1 Rsun
        WD          GALEX J2339-0424: 0.548 Msun, 0.0133 Rsun (Klein et al. 2021)
        black hole  A0620-00: 6.6 Msun
  (b) The two histories as stages (not to time scale), with the numbers used in the Letter.

    PYTHONPATH=. .venv/bin/python scripts/fig_overview.py
"""
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

from src.paperstyle import fullpage_figsize, PALETTE
from scripts.paper_figures import style
from scripts.bh_spallation_systems import roche_lobe_over_a

FIG = "Paper/BlackHole_Paper/Figures/overview.png"
G, MSUN, RSUN, MP, C, MEV = 6.674e-8, 1.989e33, 6.957e10, 1.6726e-24, 2.998e10, 1.602176634e-6


def bodies():
    M_bh = 6.6 * MSUN
    q = 0.060
    P = 7.75 * 3600.0
    a = (G * M_bh * (1 + q) * P ** 2 / (4 * np.pi ** 2)) ** (1 / 3)
    r_s = 2 * G * M_bh / C ** 2
    R_b = (3 * 4e23 / (4 * np.pi * 1.3)) ** (1 / 3)
    return [  # name, mass [g], radius [cm], colour, marker
        ("icy moon", 4e23, R_b, "#9DB4C0", "o"),
        ("giant planet", 1.898e30, 7.1492e9, "#D8B98A", "o"),
        ("K-dwarf companion\n(A0620$-$00)", q * M_bh, roche_lobe_over_a(q) * a, "#F2A65A", "*"),
        ("Sun", MSUN, RSUN, "#E8C547", "*"),
        ("white dwarf\n(GALEX J2339)", 0.548 * MSUN, 0.0133 * RSUN, "#7A4FA0", "o"),
        ("black hole, ISCO", M_bh, 3 * r_s, "black", "o"),
        ("black hole, $10\\,r_s$", M_bh, 10 * r_s, "0.35", "o"),
    ]


def ladder(ax):
    out = {}
    for name, M, R, col, mk in bodies():
        E = G * M * MP / R / MEV                        # MeV per proton
        out[name.replace("\n", " ")] = {"M_Msun": M / MSUN, "R_cm": R, "E_MeV": E}
        ax.plot(M / MSUN, E, mk, color=col, mec="0.2", mew=0.5, ms=7 if mk == "*" else 5, zorder=4)
    lab = {"icy moon": (2.5, 0.0, "left"), "giant planet": (2.5, 0.0, "left"),
           "K-dwarf companion\n(A0620$-$00)": (0.45, 0.0, "right"), "Sun": (1.8, 0.0, "left"),
           "white dwarf\n(GALEX J2339)": (0.45, 0.0, "right"), "black hole, ISCO": (0.42, 0.0, "right"),
           "black hole, $10\\,r_s$": (0.42, 0.0, "right")}
    yoff = {"black hole, ISCO": 1.9, "black hole, $10\\,r_s$": 0.5}
    for name, M, R, col, mk in bodies():
        f, _, ha = lab[name]
        ax.text(M / MSUN * f, G * M * MP / R / MEV * yoff.get(name, 1.0), name, fontsize=5.8, ha=ha, va="center",
                zorder=5)
    for E, txt, f, va in ((10.0, r"10 MeV: $^{16}$O$(p,x)^9$Be", 0.75, "top"),
                          (34.7, r"34.7 MeV: $\alpha+\alpha\to{}^7$Li", 1.3, "bottom")):
        ax.axhline(E, color=PALETTE["red"], lw=0.7, ls="--", zorder=2)
        ax.text(8e-11, E * f, txt, fontsize=5.6, color=PALETTE["red"], va=va)
    ax.axvspan(20, 200, color="0.85", lw=0, zorder=0)
    ax.text(75, 3e-9, "black hole\nprogenitors", fontsize=5.4, ha="center", va="bottom",
            color="0.3", rotation=90)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(5e-11, 300); ax.set_ylim(1e-10, 3e3)
    ax.set_xlabel(r"mass $[M_\odot]$", labelpad=1)
    ax.set_ylabel(r"$GMm_p/R$ at the surface [MeV]")
    ax.text(0.03, 0.97, "(a)", transform=ax.transAxes, va="top")
    return out


def stages(ax):
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    tracks = [
        ("Black hole binary (A0620$-$00)", 0.74, "#3B6E8F", [
            "massive star",
            "core collapse\n(supernova or\ndirect collapse):\n6.6 $M_\\odot$ black hole",
            "companion fills its\nRoche lobe: hot flow,\noutbursts 1917, 1975",
            "each infall spalls\nthe gas in 13 s;\n$1.5\\times10^{-4}$ reaches\nthe companion",
            "Li mixed in, depleted\nover $3\\times10^{8}$$-$$10^{9}$ yr:\nLi observed,\nBe predicted"]),
        ("White dwarf (GALEX J2339$-$0424)", 0.24, "#7A4FA0", [
            "young system:\nring ice irradiated\n$\\sim10^{7}$ yr, Be/O\n$=1.4\\times10^{-5}$",
            "1$-$1.5 $M_\\odot$ star,\nmain sequence",
            "giant phases:\nmass loss, orbits\nwiden $\\times$1.8$-$2.7",
            "0.55 $M_\\odot$ white\ndwarf, cooling\nfor 241 Myr",
            "icy moon scattered,\ndisrupted at 0.84 $R_\\odot$,\naccreted over 2$-$4 Myr:\nBe observed"]),
    ]
    w, h, gap = 0.172, 0.36, 0.0275
    for title, yc, col, boxes in tracks:
        ax.text(0.045, yc + h / 2 + 0.03, title, fontsize=6.6, color=col, ha="left", va="bottom", fontweight="bold")
        for k, txt in enumerate(boxes):
            x0 = 0.008 + k * (w + gap)
            ax.add_patch(FancyBboxPatch((x0, yc - h / 2), w, h, boxstyle="round,pad=0.006,rounding_size=0.015",
                                        fc="white", ec=col, lw=0.8))
            ax.text(x0 + w / 2, yc, txt, fontsize=5.3, ha="center", va="center")
            if k < len(boxes) - 1:
                ax.add_patch(FancyArrowPatch((x0 + w + 0.002, yc), (x0 + w + gap - 0.002, yc), arrowstyle="-|>",
                                             mutation_scale=6, lw=0.7, color=col))
    ax.text(1.0, 0.0, "stages, not to time scale", fontsize=5.4, ha="right", va="bottom", color="0.4")
    ax.text(0.0, 1.0, "(b)", va="top", fontsize=7)


def main():
    style()
    fig = plt.figure(figsize=fullpage_figsize(0.33))
    gs = fig.add_gridspec(1, 2, width_ratios=[0.9, 2.1], wspace=0.08, left=0.065, right=0.995, bottom=0.15,
                          top=0.97)
    out = ladder(fig.add_subplot(gs[0]))
    stages(fig.add_subplot(gs[1]))
    fig.savefig(FIG, dpi=300)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
