"""
Benchmark against Doyle, Desch & Young (2021, ApJL 907, L35; arXiv:2102.01835).

  (a) Metal pattern of the polluted white dwarf GALEX J2339-0424 (Doyle et al. Table 1, from
      Klein et al. 2021), as photospheric z/Fe number ratios relative to CI chondrite, with the
      irradiated-ice model: CI rock + water ice (O fixed to the observed O/Fe) + spallogenic Be
      from a Jovian ring exposure (Doyle eq. 8).
  (b) Be/O against exposure time for the environments of Doyle et al. (Galactic cosmic rays,
      Saturn, J1407b and Jupiter ring ice) and for gas falling through the hot accretion flow of
      A0620-00 and V404 Cyg, all with the same production/destruction equation (paper eq. yields).

    PYTHONPATH=. .venv/bin/python scripts/fig_benchmark.py
"""
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src import bh_spallation as bs
from src.paperstyle import fullpage_figsize, PALETTE
from scripts.paper_figures import style

FIGDIR = "Paper/BlackHole_Paper/Figures"
YR = 3.156e7

# Doyle et al. (2021) Table 1, GALEX J2339-0424, number ratios (from Klein et al. 2021)
OBS_FE = {  # z/Fe, 1-sigma
    "Be": (3.98e-4, 1.40e-4), "O": (29.02, 7.74), "Mg": (2.56, 0.75), "Si": (2.49, 0.75),
    "Ca": (9.13e-2, 3.56e-2), "Ti": (2.62e-3, 9.49e-4), "Cr": (1.85e-2, 5.49e-3), "Mn": (9.13e-3, 2.38e-3),
}
BE_O_OBS = 0.0041 / 298.9                         # Be/He / O/He  = 1.37e-5
BE_O_ERR = BE_O_OBS * np.hypot(0.0010 / 0.0041, 25.7 / 298.9)

# CI-chondrite abundances, log eps (Asplund et al. 2009, arXiv:0909.0948, Table 1 meteoritic column;
# checked against the arXiv source)
CI = {"Li": 3.26, "Be": 1.30, "B": 2.79, "O": 8.40, "Mg": 7.53, "Si": 7.51, "Ca": 6.29,
      "Ti": 4.91, "Cr": 5.64, "Mn": 5.48, "Fe": 7.45}
# Solar photosphere, log eps with 1-sigma (Asplund et al. 2009, Table 1 photospheric column; arXiv source)
SUN = {"Li": (1.05, 0.10), "Be": (1.38, 0.09), "B": (2.70, 0.20), "O": (8.69, 0.05), "Mg": (7.60, 0.04),
       "Si": (7.51, 0.03), "Ca": (6.34, 0.04), "Ti": (4.95, 0.05), "Cr": (5.64, 0.04), "Mn": (5.43, 0.05),
       "Fe": (7.50, 0.04)}
CI_ERR = {"Li": 0.05, "Be": 0.03, "B": 0.04, "O": 0.04, "Mg": 0.01, "Si": 0.01, "Ca": 0.02, "Ti": 0.03,
          "Cr": 0.01, "Mn": 0.01, "Fe": 0.01}
ORDER = ["Li", "Be", "B", "O", "Mg", "Si", "Ca", "Ti", "Cr", "Mn"]

# Proton environments of Doyle et al.: (label, flux >~10 MeV [cm^-2 s^-1], ring dilution)
ENVS = [
    ("Galactic cosmic rays", (1.0, 10.0), 1.0),
    ("Saturn's rings", 6e4, 1 / 3),
    ("J1407b rings", 1e6, 1 / 3),
    ("Jovian rings", 1e7, 1 / 3),
]


def ci_fe(z):
    return 10 ** (CI[z] - CI["Fe"])


def be_over_o(fluence):
    """Be per initial O with destruction (paper eq. yields, Be/O rows)."""
    # Production and destruction share the rate sigma_d dF, so Be/O0 = sigma_Be F exp(-sigma_d F).
    return bs.SIGMA_BE * fluence * np.exp(-bs.SIGMA_DESTROY * fluence)


def hot_flow_track(mdot, M_bh, x0=3.0, x_max=1e3, n=6000):
    """Time since entering at x_max and cumulative Be/O of a parcel falling to x0."""
    x = np.geomspace(x_max, x0, n)
    dt_dx = 2.953e5 * M_bh / (bs.inflow_speed(x) * bs.C_CGS)         # s per unit x
    flux = mdot * bs.fast_flux(x, 1.0, 1.0, "p") / M_bh * 1.0         # n ∝ mdot / M
    dx = np.abs(np.diff(x))
    dt = 0.5 * (dt_dx[1:] + dt_dx[:-1]) * dx
    dF = 0.5 * (flux[1:] + flux[:-1]) * dt
    be, o = [0.0], 1.0
    for f in dF:
        decay = np.exp(-bs.SIGMA_DESTROY * f)
        be.append(be[-1] * decay + bs.SIGMA_BE * o * f)
        o *= decay
    t = np.concatenate([[0.0], np.cumsum(dt)])
    return x, t, np.array(be), np.concatenate([[0.0], np.cumsum(dF)])


def main():
    style()
    nums = {"Be_O_obs": BE_O_OBS, "Be_O_err": BE_O_ERR}
    from src.paperstyle import column_figsize
    fig, ax = plt.subplots(figsize=column_figsize(0.72))
    fig.subplots_adjust(bottom=0.11, top=0.98, left=0.16, right=0.98)
    fig2, bx = plt.subplots(figsize=column_figsize(0.82))
    fig2.subplots_adjust(bottom=0.15, top=0.98, left=0.17, right=0.97)

    # ---------------- (a) metal pattern ----------------
    t_jup = 1e7 * YR
    be_o_model = 1e-26 * 1e7 * t_jup / 3                    # Doyle eq. (8), Jovian ring, 10 Myr
    o_fe = OBS_FE["O"][0]
    xs = np.arange(len(ORDER))
    model = []
    for z in ORDER:
        if z == "O":
            m = o_fe
        elif z == "Be":
            m = ci_fe("Be") + be_o_model * o_fe
        elif z in ("Li", "B"):                              # Doyle: similar Li/O, B/O to Be/O
            m = ci_fe(z) + be_o_model * o_fe
        else:
            m = ci_fe(z)
        model.append(m / ci_fe(z))
    nums["model_Be_O_jovian_10Myr"] = be_o_model
    nums["model_rel_CI"] = dict(zip(ORDER, model))
    ax.axhline(1.0, color="0.6", lw=0.7, ls="--", zorder=0)
    for i, (z, m) in enumerate(zip(ORDER, model)):
        pred = z in ("Li", "B")
        ax.plot([i - 0.32, i + 0.32], [m, m], color=PALETTE["blue"], lw=2.2,
                ls=(0, (2, 1)) if pred else "-", solid_capstyle="butt", zorder=2)
    for z, (v, e) in OBS_FE.items():
        i = ORDER.index(z)
        r = v / ci_fe(z)
        yerr = None if e is None else [[r - (v - e) / ci_fe(z)], [(v + e) / ci_fe(z) - r]]
        ax.errorbar(i, r, yerr=yerr, fmt="o", ms=4, mfc="white", mec="black", mew=0.9,
                    ecolor="black", elinewidth=0.8, capsize=2, zorder=4)
    # solar photosphere relative to CI, both normalised to Fe
    sun_rel = {}
    for z in ORDER:
        d = (SUN[z][0] - SUN["Fe"][0]) - (CI[z] - CI["Fe"])
        e = np.sqrt(SUN[z][1] ** 2 + SUN["Fe"][1] ** 2 + CI_ERR[z] ** 2 + CI_ERR["Fe"] ** 2)
        sun_rel[z] = (10 ** d, e)
        i = ORDER.index(z) + 0.22
        ax.errorbar(i, 10 ** d, yerr=[[10 ** d - 10 ** (d - e)], [10 ** (d + e) - 10 ** d]], fmt="s", ms=3,
                    mfc=PALETTE["orange"], mec="0.2", mew=0.5, ecolor="0.3", elinewidth=0.7, capsize=1.5, zorder=3)
    nums["sun_rel_CI"] = sun_rel
    ax.set_yscale("log")
    ax.set_xticks(xs, ORDER)
    ax.set_xlim(-0.6, len(ORDER) - 0.4)
    ax.set_ylim(2e-3, 3e3)
    ax.set_ylabel(r"$(z/{\rm Fe})\,/\,(z/{\rm Fe})_{\rm CI}$")
    ax.plot([], [], "o", ms=4, mfc="white", mec="black", label="GALEX J2339$-$0424 (observed)")
    ax.plot([], [], color=PALETTE["blue"], lw=2.2, label=r"CI + ice + $10^7$ yr in a Jovian ring")
    ax.plot([], [], color=PALETTE["blue"], lw=2.2, ls=(0, (2, 1)), label="predicted (Li, B)")
    ax.plot([], [], "s", ms=3, mfc=PALETTE["orange"], mec="0.2", mew=0.5, label="solar photosphere")
    ax.legend(loc="upper right", frameon=False, fontsize=6)

    # ---------------- (b) Be/O versus exposure time ----------------
    t = np.geomspace(1e-9, 1e15, 600) * YR                 # s
    cols = [PALETTE["sky"], PALETTE["orange"], PALETTE["purple"], PALETTE["red"]]
    crossings = {}
    for (lab, f, dil), col in zip(ENVS, cols):
        if isinstance(f, tuple):
            lo, hi = (be_over_o(fi * t) * dil for fi in f)
            bx.fill_between(t / YR, lo, hi, color=col, alpha=0.35, lw=0, label=lab)
            crossings[lab] = [BE_O_OBS / (bs.SIGMA_BE * fi * dil) / YR for fi in f]
        else:
            bx.plot(t / YR, be_over_o(f * t) * dil, color=col, lw=1.3, label=lab)
            crossings[lab] = BE_O_OBS / (bs.SIGMA_BE * f * dil) / YR
    from scripts.bh_spallation_dutycycle import MDOT_A0620_FIT, MDOT_V404_FIT
    for name, mdot, M, mk in (("A0620$-$00 hot flow", MDOT_A0620_FIT, 6.6, "o"),
                              ("V404 Cyg hot flow", MDOT_V404_FIT, 9.0, "D")):
        x, tt, be, F = hot_flow_track(mdot, M)
        i10 = np.argmin(np.abs(x - 10.0))
        crossings[name] = {"t_cross_s": float(np.interp(BE_O_OBS, be, tt)),
                           "t_to_10rs_s": float(tt[i10]), "BeO_10rs": float(be[i10]),
                           "Fp_10rs": float(F[i10]), "BeO_isco": float(be[-1])}
        # Nearly all of the dose arrives in the final fraction of a second, so the track is a
        # vertical line on this axis: show the state of the parcel on reaching 10 r_s.
        bx.plot(tt[i10] / YR, be[i10], mk, ms=4.5, mfc="black", mec="black", zorder=5,
                label=name)
    nums["crossings_yr"] = crossings
    bx.annotate("one infall\n(13\u201318 s)", xy=(8e-7, 6e-4), xytext=(1e-2, 5e-2), fontsize=5.8,
                ha="center", arrowprops=dict(arrowstyle="->", lw=0.6, color="0.2"))
    bx.axhspan(BE_O_OBS - BE_O_ERR, BE_O_OBS + BE_O_ERR, color="0.8", lw=0, zorder=0)
    bx.axhline(BE_O_OBS, color="0.35", lw=0.7, zorder=0)
    bx.text(1e-3, BE_O_OBS * 2.0, "GALEX J2339$-$0424", fontsize=6, color="0.25", va="bottom")
    bx.axvline(1.38e10, ymax=0.8, color="0.5", lw=0.7, ls=":")
    bx.text(1.38e10 * 1.6, 3e-12, "Hubble time", rotation=90, fontsize=5.5, color="0.35", va="bottom")
    bx.set_xscale("log"); bx.set_yscale("log")
    bx.set_xlim(1e-8, 1e14); bx.set_ylim(1e-12, 10)
    bx.set_xticks(10.0 ** np.arange(-8, 15, 2))
    bx.set_xlabel("exposure time [yr]")
    bx.set_ylabel(r"Be/O (per initial O nucleus)")
    bx.legend(loc="lower left", ncol=1, frameon=False, fontsize=5.6, borderaxespad=0.3)
    fig.savefig(f"{FIGDIR}/spallation_metals.png", dpi=300)
    fig2.savefig(f"{FIGDIR}/spallation_beo.png", dpi=300)
    plt.close(fig); plt.close(fig2)
    with open("output/spallation/benchmark_numbers.json", "w") as fh:
        json.dump(nums, fh, indent=1, default=float)
    print(json.dumps(nums, indent=1, default=float))


if __name__ == "__main__":
    main()
