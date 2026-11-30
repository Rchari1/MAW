"""
Electromagnetic view of the two radiation sources (Letter, Discussion).

  (a) Field strength: the equipartition (beta = 0.5) field of the ADAF of A0620-00 from the self-similar
      scaling of Narayan, Mahadevan & Quataert (1998, eq. in Sec. 2.3):
          B = 7.8e8 alpha^-1/2 m^-1/2 mdot^1/2 r^-5/4 G,   r = R / r_s,
      with alpha = 0.3, m = 6.6, mdot = 9.7e-4; and the equatorial field of the planet's dipole,
      B = 4.3 G (R / R_p)^-3 (as in Fig. 1d).
  (b) Gyroradius of 10 and 100 MeV protons, r_g = p c / (e B), relative to the distance from the centre.
      Both are << 1: in both systems the MeV protons are tied to the field.

    PYTHONPATH=. .venv/bin/python scripts/fig_em.py
"""
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.paperstyle import column_figsize, PALETTE
from scripts.paper_figures import style
from scripts.bh_spallation_dutycycle import MDOT_A0620_FIT

FIG = "Paper/BlackHole_Paper/Figures/em_fields.png"
E_ESU, MP_MEV, MEV = 4.803e-10, 938.272, 1.602176634e-6
ALPHA, M_BH = 0.3, 6.6
R_S = 2.953e5 * M_BH                        # cm
R_P = 7.1492e9                              # cm (Jupiter)


def B_adaf(x):
    return 7.8e8 * ALPHA ** -0.5 * M_BH ** -0.5 * MDOT_A0620_FIT ** 0.5 * x ** -1.25


def B_dipole(L):
    return 4.3 * L ** -3.0


def r_gyro(T_mev, B):
    pc = np.sqrt(T_mev * (T_mev + 2 * MP_MEV)) * MEV
    return pc / (E_ESU * B)


def main():
    style()
    fig, (ax, bx) = plt.subplots(2, 1, figsize=column_figsize(1.0), sharex=True,
                                 gridspec_kw={"hspace": 0.08})
    fig.subplots_adjust(left=0.17, right=0.97, top=0.985, bottom=0.11)
    x = np.geomspace(1, 1e3, 400)
    xb, xp = x[x >= 3], x[(x >= 1) & (x <= 60)]
    cb, cp = "black", PALETTE["green"] if "green" in PALETTE else "#2E8B57"
    ax.plot(xb, B_adaf(xb), color=cb, lw=1.2, label=r"black hole hot flow, $r/r_s$ (A0620$-$00)")
    ax.plot(xp, B_dipole(xp), color=cp, lw=1.2, label=r"planet dipole, $r/R_p$")
    ax.axvspan(5, 20, color="0.85", lw=0, zorder=0)
    ax.text(10, 3e-3, "spallation\nzone, 5$-$20 $r_s$", fontsize=5.4, ha="center", va="bottom", color="0.3")
    ax.axvspan(1.24, 2.27, color="#E4D9C6", lw=0, zorder=0)
    ax.axvline(5.0, color="#A0896B", lw=0.7, ls=":")
    ax.text(1.68, 1e2, "ring", fontsize=5.4, ha="center", va="center", color="#7A6648", rotation=90)
    ax.text(5.4, 1e2, "icy moon", fontsize=5.4, ha="left", va="center", color="#7A6648", rotation=90)
    ax.set_yscale("log"); ax.set_xscale("log")
    ax.set_ylim(1e-3, 3e7)
    ax.set_ylabel(r"$|B|$ [G]")
    ax.legend(loc="upper right", frameon=False, fontsize=5.8)
    ax.text(0.02, 0.05, "(a)", transform=ax.transAxes)
    nums = {"B_adaf_10rs_G": float(B_adaf(10.0)), "B_dipole_5Rp_G": float(B_dipole(5.0))}
    for T, ls in ((10.0, "-"), (100.0, "--")):
        bx.plot(xb, r_gyro(T, B_adaf(xb)) / (xb * R_S), color=cb, lw=1.1, ls=ls)
        bx.plot(xp, r_gyro(T, B_dipole(xp)) / (xp * R_P), color=cp, lw=1.1, ls=ls)
        nums[f"rg_over_r_BH_10rs_{T:g}MeV"] = float(r_gyro(T, B_adaf(10.0)) / (10 * R_S))
        nums[f"rg_over_r_planet_5Rp_{T:g}MeV"] = float(r_gyro(T, B_dipole(5.0)) / (5 * R_P))
        nums[f"rg_cm_BH_10rs_{T:g}MeV"] = float(r_gyro(T, B_adaf(10.0)))
        nums[f"rg_km_planet_5Rp_{T:g}MeV"] = float(r_gyro(T, B_dipole(5.0)) / 1e5)
    bx.plot([], [], color="0.3", ls="-", label="10 MeV protons")
    bx.plot([], [], color="0.3", ls="--", label="100 MeV protons")
    bx.axvspan(5, 20, color="0.85", lw=0, zorder=0)
    bx.axvspan(1.24, 2.27, color="#E4D9C6", lw=0, zorder=0)
    bx.axvline(5.0, color="#A0896B", lw=0.7, ls=":")
    bx.axhline(1.0, color="0.5", lw=0.6, ls=":")
    bx.text(1.1, 1.4, "unmagnetized", fontsize=5.4, color="0.4", va="bottom")
    bx.set_yscale("log")
    bx.set_ylim(1e-10, 10)
    bx.set_xlim(1, 1e3)
    bx.set_xlabel(r"distance from the centre, $r/r_s$ or $r/R_p$", labelpad=1)
    bx.set_ylabel(r"gyroradius / distance, $r_g/r$")
    bx.legend(loc="center right", frameon=False, fontsize=5.8)
    bx.text(0.02, 0.05, "(b)", transform=bx.transAxes)
    fig.savefig(FIG, dpi=300)
    print(json.dumps(nums, indent=1))


if __name__ == "__main__":
    main()
