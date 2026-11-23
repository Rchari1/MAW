"""
Li delivery with published quiescent accretion rates and the outburst duty cycle,
plus a sensitivity sweep over the uncertain inputs.

Replaces the single-mdot estimate of scripts/bh_spallation_systems.py:
  * quiescent mdot from published ADAF spectral fits (A0620-00: Yi & Narayan 1997 reanalysis of
    Narayan, McClintock & Yi 1996, mdot = 9.7e-4; V404 Cyg: Narayan, Barret & McClintock 1997,
    Mdot = 1.22e-9 Msun/yr -> mdot = 4.6e-3; both alpha = 0.3),
    or, where no fit exists, from L_X with an ADAF efficiency calibrated on those fits;
  * hard-state phases of the outburst cycle (hot flow below ~2% L_Edd; Maccarone 2003),
    built from each system's observed outburst history.
Li production per unit time scales as Mdot * y(mdot) with y ~ mdot, so the duty cycle
enters through <mdot y(mdot)>.

Run after scripts/bh_spallation_systems.py:
    PYTHONPATH=. .venv/bin/python scripts/bh_spallation_dutycycle.py
"""
import json
import warnings

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src import bh_spallation as bs
from src.bh_spallation import inflow_yields, classify_central, SpallationConfig, ESCAPED
from src.paperstyle import apply_paper_style, column_figsize, PALETTE
from scripts.bh_spallation_systems import (SYSTEMS, MDOT_EDD_SUN_PER_YR, L_EDD_PER_SUN, TAU_DEP,
                                           R0_FID, R0_RANGE, roche_lobe_over_a, R_SUN_AU)

warnings.filterwarnings("ignore")
OUT = "output/spallation"
FIG = "Paper/BlackHole_Paper/Figures/spallation_lithium.png"
DAY_YR = 1 / 365.25

# ---------------------------------------------------------------------------------------------
# Inputs (each checked against the arXiv source of the cited paper).
#
# Quiescent ADAF fits, both with alpha = 0.3, beta = 0.5:
#   A0620-00: mdot = 9.7e-4 (Yi & Narayan 1997, astro-ph/9611008, reanalysis of the Narayan,
#             McClintock & Yi 1996 fit with M = 6.1 Msun). NMY96 itself gives 6.5e-5 for alpha = 0.1
#             and M = 4.4 (2e-4 for alpha = 0.3, as quoted by Yi & Narayan).
#   V404 Cyg: Mdot = 1.22e-9 Msun/yr for M = 12 Msun, D = 3.5 kpc (Narayan, Barret & McClintock 1997,
#             astro-ph/9610014, Table 2 model 1) -> mdot = 4.6e-3. Not rescaled to the modern M, D.
# Calibration of L(mdot) used for XTE J1118+480 and for the outburst decays:
#     L / L_Edd = L_TR (mdot / MDOT_TR)^P,
# through (i) the A0620-00 fit, mdot = 9.7e-4 at the luminosity it was fitted to, L_X = 4e30 erg/s
# (ROSAT 0.4-2.4 keV, D = 1 kpc; NMY96 Sec. 3.1) with M = 6.1 Msun, and (ii) the hard-to-soft
# transition at 2% L_Edd (Maccarone 2003, astro-ph/0308036), where we ASSUME mdot = 0.02
# (radiative efficiency reaching 0.1 at the transition).
# Check: this predicts L/L_Edd ~ 4e-6 for the V404 fit, vs "~1e-6" in NBM97 (Sec. 5).
MDOT_TR, L_TR = 0.02, 0.02
MDOT_A0620_FIT, M_A0620_FIT, LX_A0620_FIT = 9.7e-4, 6.1, 4e30
L_ANCHOR = LX_A0620_FIT / (L_EDD_PER_SUN * M_A0620_FIT)
P_ADAF = np.log(L_ANCHOR / L_TR) / np.log(MDOT_A0620_FIT / MDOT_TR)
MDOT_V404_FIT = 1.22e-9 / (MDOT_EDD_SUN_PER_YR * 12.0)


def mdot_of_L(l_edd):
    return MDOT_TR * np.minimum(np.asarray(l_edd) / L_TR, 1.0) ** (1 / P_ADAF)


def L_of_mdot(mdot):
    return L_TR * (np.asarray(mdot) / MDOT_TR) ** P_ADAF


# XTE J1118+480 quiescence: L_X ~ 4e-9 L_Edd (McClintock et al. 2003, astro-ph/0304535).
# Its hard-state outbursts: peaks ~45 mCrab (2000) and ~25 mCrab (2005) (Zurita et al. 2006,
# astro-ph/0602222), converted with 1 mCrab = 2.4e-11 erg/cm^2/s (2-10 keV) at D = 1.72 kpc
# (Gelino et al. 2006, as tabulated by Yang 2016) and M = 7.5 Msun (midpoint of 6.9-8.2,
# Khargharia et al. 2013).
_KPC = 3.0857e21
_L_MCRAB_XTE = 2.4e-11 * 4 * np.pi * (1.72 * _KPC) ** 2 / (L_EDD_PER_SUN * 7.5)

# Outburst segments: (peak L/L_Edd, plateau [d], e-folding decay [d]); each decays until mdot returns
# to its quiescent value. Only the hard-state part (L < 2% L_Edd) is counted.
DUTY = {
    # Outbursts at the end of 1917 and in 1975 (Kuulkers 1998, astro-ph/9805031): 57.7 yr apart.
    # 1975 X-ray decline "approximately exponential with a decay time scale of ~29 days" (Kuulkers 1998).
    "A0620-00": dict(mdot_q=MDOT_A0620_FIT, T_rec_yr=57.7, segments=[(L_TR, 0.0, 29.0)]),
    # Outbursts 2000 and 2005 (both hard state), counted over 2000-2025; decays use the typical
    # ~30 d e-folding time of X-ray novae (Chen, Shrader & Livio 1997, astro-ph/9707138).
    "XTE J1118+480": dict(mdot_q=float(MDOT_TR * (4e-9 / L_TR) ** (1 / P_ADAF)), T_rec_yr=25.0,
                          segments=[(45 * _L_MCRAB_XTE, 0.0, 30.0), (25 * _L_MCRAB_XTE, 0.0, 30.0)]),
    # Outbursts 1938, 1956, 1989, 2015 (Oates et al. 2019, 1809.03237): mean interval 25.7 yr;
    # typical 30 d decay (Chen et al. 1997).
    "V404 Cyg": dict(mdot_q=MDOT_V404_FIT, T_rec_yr=25.7, segments=[(L_TR, 0.0, 30.0)]),
}


def yield_table(r0, mdots):
    return np.array([inflow_yields(r0, m)["Li_H"] for m in mdots])


def mean_mdot_y(name, r0, grid, table, quiescent_only=False):
    """Time average of mdot * y_Li(mdot): quiescence plus the excess during hard-state outburst decays."""
    d = DUTY[name]
    mdot_q = d["mdot_q"]
    y = lambda m: np.exp(np.interp(np.log(m), np.log(grid), np.log(table)))
    base = mdot_q * y(mdot_q)
    avg = base
    if quiescent_only:
        return avg, mdot_q
    l_q = float(L_of_mdot(mdot_q))
    for l0, plateau, efold in d["segments"]:
        if l0 <= l_q:
            continue
        t_dec = efold * np.log(l0 / l_q)
        t = np.linspace(0, t_dec, 4000)
        m = mdot_of_L(l0 * np.exp(-t / efold))
        integral = plateau * (mdot_of_L(l0) * y(mdot_of_L(l0)) - base) + np.trapz(m * y(m) - base, t)
        avg += integral * DAY_YR / d["T_rec_yr"]
    return avg, mdot_q


def predict(name, r0, f_esc, g, grid, table, quiescent_only=False):
    s = SYSTEMS[name]
    theta = roche_lobe_over_a(s["M2"] / s["M_bh"])
    f_int = f_esc * g * theta ** 2 / 4
    avg, mdot_q = mean_mdot_y(name, r0, grid, table, quiescent_only)
    Mdot_edd = MDOT_EDD_SUN_PER_YR * s["M_bh"]
    return [12 + np.log10(Mdot_edd * avg * f_int * tau / s["M_conv"]) for tau in TAU_DEP], mdot_q, f_int


_ESC_CACHE = {}


def escape_and_g(r0, n=1_000_000, seed=3):
    key = (r0, bs.THETA_ION)
    if key in _ESC_CACHE:
        return _ESC_CACHE[key]
    cfg = SpallationConfig(r0=r0, n_particles=n, seed=seed)
    pos, vel = bs._launch(cfg, np.random.default_rng(seed))
    o = classify_central(pos, vel, "schwarzschild")
    e = o == ESCAPED
    s_lat = vel[e, 2] / np.linalg.norm(vel[e], axis=1)
    _ESC_CACHE[key] = (np.mean(e), np.mean(np.abs(s_lat) < 0.3) / 0.3)
    return _ESC_CACHE[key]


def run_case(label, r0s=(R0_RANGE[0], R0_FID, R0_RANGE[1]), quiescent_only=False):
    grid = np.geomspace(1e-7, MDOT_TR, 40)
    out = {}
    for name in DUTY:
        vals = []
        for r0 in r0s:
            f_esc, g = escape_and_g(r0)
            table = yield_table(r0, grid)
            a, mdot_q, f_int = predict(name, r0, f_esc, g, grid, table, quiescent_only)
            vals.append((r0, a, mdot_q, f_int))
        out[name] = vals
    return out


if __name__ == "__main__":
    print(f"ADAF calibration P = {P_ADAF:.3f} (anchor L/L_Edd = {L_ANCHOR:.2e} at mdot = {MDOT_A0620_FIT})")
    print(f"  check: V404 fit mdot = {MDOT_V404_FIT:.2e} -> L/L_Edd = {float(L_of_mdot(MDOT_V404_FIT)):.1e} (NBM97: ~1e-6)")
    print(f"  XTE: quiescent mdot = {DUTY['XTE J1118+480']['mdot_q']:.2e}; outburst peaks L/L_Edd = "
          f"{45 * _L_MCRAB_XTE:.2e}, {25 * _L_MCRAB_XTE:.2e}")
    results = {}
    for label, q in (("quiescent (ADAF fit)", True), ("quiescent + outbursts", False)):
        res = run_case(label, quiescent_only=q)
        results[label] = res
        print(f"\n== {label}")
        for name, vals in res.items():
            fid = [v for v in vals if v[0] == R0_FID][0]
            lo = min(min(v[1]) for v in vals)
            hi = max(max(v[1]) for v in vals)
            print(f"  {name:14s} mdot_q={fid[2]:.1e}  f_int={fid[3]:.1e}  A(Li) r0=10: {fid[1][0]:.2f}..{fid[1][1]:.2f}"
                  f"  full [{lo:.2f}, {hi:.2f}]   observed {SYSTEMS[name]['ALi']} +/- {SYSTEMS[name]['ALi_err']}")

    # Sensitivity sweep at r0 = 10, quiescent + outbursts, tau = 1e8 yr (geometric middle).
    print("\n== Sensitivity (r0 = 10 r_s, quiescent + outbursts, tau_dep = 1e8 yr): change in A(Li) [dex]")
    base = run_case("base", r0s=(R0_FID,))
    def mid(res, name):
        return 0.5 * sum(res[name][0][1])
    sweeps = {}
    saved = (bs.THETA_ION, bs.SIGMA_LI)
    bs.THETA_ION = 1.0 / 6.0
    sweeps["ion temperature 0.55 -> 1.0 T_vir"] = run_case("Ti", r0s=(R0_FID,))
    bs.THETA_ION = saved[0]
    bs.SIGMA_LI = 2 * saved[1]
    sweeps["alpha+alpha cross section x2"] = run_case("sig", r0s=(R0_FID,))
    bs.SIGMA_LI = saved[1]
    for name in DUTY:
        line = f"  {name:14s} base A(Li) = {mid(base, name):.2f}"
        for k, res in sweeps.items():
            line += f" | {k}: {mid(res, name) - mid(base, name):+.2f}"
        print(line)
    print("  escape x10 (hot-flow winds instead of one thermal attempt): +1.00 by construction")

    json.dump({k: {n: [[v[0], v[1], v[2], v[3]] for v in vals] for n, vals in r.items()}
               for k, r in results.items()}, open(f"{OUT}/dutycycle_summary.json", "w"), indent=1, default=float)

    # Updated lithium figure.
    summ = json.load(open(f"{OUT}/summary.json"))
    gaia = summ["systems"]["Gaia BH1"]["cases"]["quiescent"]
    apply_paper_style(use_tex=False)
    fig, ax = plt.subplots(figsize=column_figsize(0.75))
    names = list(DUTY) + ["Gaia BH1"]
    for i, name in enumerate(names):
        if name == "Gaia BH1":
            ax.annotate(rf"predicted $A({{\rm Li}}) \approx {gaia['ALi_fid'][1]:.0f}$ (off scale)",
                        (-4, i), xytext=(-3.9, i), fontsize=6, color=PALETTE["blue"], va="center")
            continue
        for j, (label, col) in enumerate((("quiescent (ADAF fit)", PALETTE["blue"]),
                                          ("quiescent + outbursts", PALETTE["green"]))):
            vals = results[label][name]
            lo = min(min(v[1]) for v in vals)
            hi = max(max(v[1]) for v in vals)
            ax.plot([max(lo, -4), hi], [i + 0.14 * (j - 0.5)] * 2, color=col, lw=4, solid_capstyle="butt",
                    label=("predicted, quiescent ADAF" if j == 0 else "predicted, + outburst hard states")
                    if i == 0 else None)
        ax.errorbar(SYSTEMS[name]["ALi"], i, xerr=SYSTEMS[name]["ALi_err"], fmt="*", ms=9, color="k",
                    label="observed" if i == 0 else None, zorder=4)
    ax.axvspan(-4, 0.35, color="0.92", zorder=0)
    ax.text(-3.9, -1.05, "depleted field-star level", fontsize=6, color="0.4")
    ax.set_yticks(range(len(names))); ax.set_yticklabels(names)
    ax.set_xlim(-4, 6)
    ax.set_ylim(len(names) - 0.5, -1.3)
    ax.set_xlabel(r"Companion surface $A({\rm Li}) = 12 + \log({\rm Li/H})$")
    ax.legend(frameon=False, fontsize=6, loc="upper right", ncol=1)
    fig.tight_layout(); fig.savefig(FIG, dpi=300); plt.close(fig)
    print("saved", FIG)
