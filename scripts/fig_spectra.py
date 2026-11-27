"""
Observable spectra implied by the SERPENS spallation model.

(1) spallation_li_spectra.png -- Li I 6707.8 A absorption in the companions.
    Minnaert line-depth model of the 7Li resonance doublet (6707.76, 6707.91 A; gf ratio 2:1)
    with a Voigt profile (thermal + 1.5 km/s microturbulence), rotationally broadened with the
    measured v sin i. The line opacity is anchored so that the published abundance of each star
    reproduces its published equivalent width (Casares+2007, Table 5); the
    model therefore converts SERPENS abundances into line strengths on the observers' own scale.

(2) spallation_gamma_spectrum.png -- 7Li* (478 keV) and 7Be* (429 keV) de-excitation lines from
    the hot flow. Li production along the inflow (to the ISCO) from the same fluences as the
    yields; each nucleus is allowed at most one line photon (upper bound). Lines are Doppler
    broadened by the local ion temperature and gravitationally redshifted by sqrt(1 - r_s/r).

Run after scripts/paper_figures.py:
    PYTHONPATH=. .venv/bin/python scripts/fig_spectra.py
"""
import json
import warnings

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.optimize import brentq
from scipy.special import voigt_profile

from src import bh_spallation as bs
from src.bh_spallation import fast_flux, inflow_speed, ion_kT, C_CGS
from src.paperstyle import fullpage_figsize, PALETTE
from scripts.bh_spallation_systems import log_chi
from scripts.paper_figures import style

warnings.filterwarnings("ignore")
OUT = "output/spallation"
FIGDIR = "Paper/BlackHole_Paper/Figures"
C_KMS = 2.99792458e5

# ---------------------------------------------------------------------------
# (1) Li I 6708 in the companions
# ---------------------------------------------------------------------------
LI_LINES = ((6707.761, 2 / 3), (6707.912, 1 / 3))          # 7Li doublet, gf ratio 2:1
STARS = {
    # A(Li), EW [A] and v sin i [km/s] as paired in Casares et al. 2007 (arXiv:0705.3350) Table 5
    # (A0620-00 is listed there as V616 Mon); Teff from the spectroscopic abundance analyses:
    # 4900 K (Gonzalez Hernandez+2004), 4800 K (Gonzalez Hernandez+2011), 4700 K (Gonzalez Hernandez+2008).
    "A0620-00":      dict(ALi=2.31, EW=0.245, vsini=93.0, Teff=4900, upper=False),
    "V404 Cyg":      dict(ALi=2.70, EW=0.290, vsini=41.0, Teff=4800, upper=False),
    "XTE J1118+480": dict(ALi=1.8, EW=0.160, vsini=114.0, Teff=4700, upper=True),
}
A_DEPLETED = 0.35          # template K star of Gonzalez Hernandez+2004 (log eps(Li) <= 0.35)
D_MAX, XI = 0.9, 1.5       # Minnaert saturation depth; microturbulence [km/s]


def line_profile(wl, A, eta0, A_ref, Teff):
    """Normalised flux of the Li doublet before rotation (Minnaert law)."""
    m_li = 7 * 1.6605e-27
    sig_v = np.sqrt(1.380649e-23 * Teff / m_li / 1e6 + XI ** 2 / 2)          # km/s
    depth_opacity = np.zeros_like(wl)
    for lam, w in LI_LINES:
        sig = lam * sig_v / C_KMS
        depth_opacity += w * voigt_profile(wl - lam, sig, 0.02 * sig)
    eta = eta0 * 10 ** (A - A_ref) * depth_opacity
    return 1 - D_MAX * eta / (1 + eta)


def rotate(wl, flux, vsini, eps=0.6):
    """Convolve with the rotational broadening kernel (Gray 2005)."""
    dl = wl[1] - wl[0]
    dl_max = np.mean(wl) * vsini / C_KMS
    x = np.arange(-dl_max, dl_max + dl, dl)
    u = np.clip(1 - (x / dl_max) ** 2, 0, None)
    k = 2 * (1 - eps) * np.sqrt(u) + 0.5 * np.pi * eps * u
    k /= k.sum()
    pad = len(x)
    f = np.concatenate([np.ones(pad), flux, np.ones(pad)])
    return np.convolve(f, k, mode="same")[pad:-pad]


def equivalent_width(wl, flux):
    return np.trapz(1 - flux, wl)


def anchor(star, wl):
    s = STARS[star]
    f = lambda le: equivalent_width(wl, line_profile(wl, s["ALi"], 10 ** le, s["ALi"], s["Teff"])) - s["EW"]
    return 10 ** brentq(f, -6, 3)


def li_figure(nums):
    wl = np.arange(6702.0, 6714.0, 0.002)
    fig, axes = plt.subplots(1, 4, figsize=fullpage_figsize(0.29),
                             gridspec_kw={"width_ratios": [1, 1, 1, 1.05], "wspace": 0.42})
    fig.subplots_adjust(left=0.065, right=0.99, bottom=0.39, top=0.91)
    summary = {}
    for ax, (name, s) in zip(axes[:3], STARS.items()):
        eta0 = anchor(name, wl)
        spec = lambda A: rotate(wl, line_profile(wl, A, eta0, s["ALi"], s["Teff"]), s["vsini"])
        a_lo, a_hi = nums[name]["cases"]["outbursts"]["10.0"]["ALi"]          # tau_dep = 1e7, 1e9
        a_mid = 0.5 * (a_lo + a_hi)
        lo, hi = spec(a_lo), spec(a_hi)
        ax.fill_between(wl, np.minimum(lo, hi), np.maximum(lo, hi), color=PALETTE["green"], alpha=0.25, lw=0)
        ax.plot(wl, spec(a_mid), color=PALETTE["green"], lw=1.3)
        ax.plot(wl, spec(s["ALi"]), color="black", lw=1.0, ls="--")
        ax.plot(wl, spec(A_DEPLETED), color="0.55", lw=1.0, ls=":")
        ax.set_xlim(6703.5, 6712.0)
        ymin = min(lo.min(), hi.min(), spec(s["ALi"]).min())
        ax.set_ylim(1 - 1.12 * (1 - ymin), 1 + 0.08 * (1 - ymin))
        ax.set_xlabel("wavelength [Å]")
        ax.set_title(name, fontsize=7, pad=3)
        ax.set_xticks([6704, 6708, 6712])
        summary[name] = {"EW_model_tau1e8": equivalent_width(wl, spec(a_mid)),
                         "EW_model_range": [equivalent_width(wl, lo), equivalent_width(wl, spec(a_hi))],
                         "EW_depleted": equivalent_width(wl, spec(A_DEPLETED)), "EW_obs": s["EW"]}
    axes[0].set_ylabel("normalised flux")

    # Curve of growth: equivalent width against A(Li) with the predicted range and the measurement.
    cx = axes[3]
    A = np.linspace(-0.5, 3.6, 60)
    for (name, s), col, mk in zip(STARS.items(), (PALETTE["blue"], PALETTE["red"], PALETTE["purple"]), ("o", "D", "s")):
        eta0 = anchor(name, wl)
        ew = [1e3 * equivalent_width(wl, line_profile(wl, a, eta0, s["ALi"], s["Teff"])) for a in A]
        cx.plot(log_chi(A), ew, color=col, lw=1.0)
        a_lo, a_hi = nums[name]["cases"]["outbursts"]["10.0"]["ALi"]
        sel = (A >= a_lo) & (A <= a_hi)
        cx.plot(log_chi(A[sel]), np.array(ew)[sel], color=col, lw=4, alpha=0.45, solid_capstyle="butt")
        if s["upper"]:
            cx.errorbar(log_chi(s["ALi"]), 1e3 * s["EW"], yerr=40, uplims=True, fmt=mk, ms=4, mfc="white", mec=col,
                        color=col, capsize=2)
        else:
            cx.errorbar(log_chi(s["ALi"]), 1e3 * s["EW"], yerr=30, fmt=mk, ms=4, mfc="white", mec=col, color=col, capsize=2)
    cx.set_xlabel(r"$\log\chi_{\rm Li}$")
    cx.set_ylabel("EW(Li I 6708) [mÅ]")
    cx.set_xlim(log_chi(-0.5), log_chi(3.6))
    cx.set_ylim(0, 420)

    h = [Line2D([], [], color=PALETTE["green"], lw=1.3), Patch(color=PALETTE["green"], alpha=0.25),
         Line2D([], [], color="black", lw=1.0, ls="--"), Line2D([], [], color="0.55", lw=1.0, ls=":"),
         Line2D([], [], color="0.3", lw=1.0), Line2D([], [], color="0.3", lw=4, alpha=0.45),
         Line2D([], [], color=PALETTE["blue"], marker="o", mfc="white", ms=4),
         Line2D([], [], color=PALETTE["red"], marker="D", mfc="white", ms=4),
         Line2D([], [], color=PALETTE["purple"], marker="s", mfc="white", ms=4)]
    l = [r"SERPENS, $\tau_{\rm dep}=10^8$ yr", "SERPENS, $\\tau_{\\rm dep}=10^7$\u2013$10^9$ yr",
         "measured equivalent width", r"depleted template star, $\log\chi_{\rm Li}=-11.7$",
         "curve of growth (right panel)", "SERPENS range (right panel)",
         "A0620$-$00 (right panel)", "V404 Cyg (right panel)", "XTE J1118+480 (right panel, limit)"]
    fig.legend(h, l, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 0.0), fontsize=6.0,
               columnspacing=1.0)
    fig.savefig(f"{FIGDIR}/spallation_li_spectra.png", dpi=300)
    plt.close(fig)
    return summary


# ---------------------------------------------------------------------------
# (2) gamma-ray lines from the hot flow
# ---------------------------------------------------------------------------
LINES_KEV = (477.6, 429.1)                     # 7Li*, 7Be*
SOURCES = {   # M_BH [Msun], d [kpc], quiescent mdot (paper), label
    "V404 Cyg": dict(M=9.0, d=2.39, mdot=5.0e-3),
    "A0620-00": dict(M=6.6, d=1.06, mdot=4.0e-4),
}
COSI_NARROW = 1.0e-5   # 3 sigma, 2 yr, 511 keV (Tomsick et al. 2021)


def li_production_profile(mdot, x_in=3.0, x_out=1e3, n=3000):
    """Li nuclei produced per second per unit x (for M = 1 Msun; scales as M), no destruction."""
    x = np.geomspace(x_in, x_out, n)
    t_per_x = 2.953e5 / (inflow_speed(x) * C_CGS)                      # s per unit x, M = 1 Msun
    # per H nucleus: dLi/dx = He/H sigma_Li dF_a/dx + CNO/H sigma_CNO dF_p/dx
    dli_dx = mdot * t_per_x * (bs.HE_TO_H * bs.SIGMA_LI * fast_flux(x, 1.0, 1.0, "alpha")
                               + bs.CNO_TO_H * bs.SIGMA_LI_CNO * fast_flux(x, 1.0, 1.0, "p"))
    h_rate = 0.7 * mdot * 1.399e18 / 1.6726e-24                         # H nuclei per s, M = 1 Msun
    return x, h_rate * dli_dx


def gamma_spectrum(E, mdot, M, d_kpc):
    x, dR = li_production_profile(mdot)
    dx = np.gradient(x)
    w = dR * dx * M                                                     # nuclei per s per shell
    g = np.sqrt(1 - 1 / x)                                              # gravitational redshift
    beta = np.sqrt(ion_kT(x) / (4 * bs.M_P_MEV))                        # 1D velocity dispersion of alphas
    spec = np.zeros_like(E)
    for E0 in LINES_KEV:
        mu = E0 * g
        sig = mu * beta
        spec += (0.5 * w[None, :] * np.exp(-0.5 * ((E[:, None] - mu) / sig) ** 2)
                 / (np.sqrt(2 * np.pi) * sig)).sum(axis=1)
    area = 4 * np.pi * (d_kpc * 3.0857e21) ** 2
    return spec / area, w.sum() / area, float(np.average(g, weights=w)), float(np.average(beta, weights=w))


def gamma_figure():
    E = np.linspace(330, 540, 900)
    fig, (ax, bx) = plt.subplots(1, 2, figsize=fullpage_figsize(0.33), gridspec_kw={"wspace": 0.28})
    fig.subplots_adjust(left=0.08, right=0.99, bottom=0.3, top=0.95)
    out = {}
    cols = {"V404 Cyg": PALETTE["red"], "A0620-00": PALETTE["blue"]}
    for name, s in SOURCES.items():
        for mdot, ls in ((s["mdot"], "-"), (0.02, "--")):
            spec, F, gbar, bbar = gamma_spectrum(E, mdot, s["M"], s["d"])
            ax.plot(E, spec, color=cols[name], ls=ls, lw=1.2)
            out[f"{name} mdot={mdot:g}"] = {"line_flux_upper": F, "mean_redshift_factor": gbar, "mean_beta": bbar}
    for E0 in LINES_KEV:
        ax.axvline(E0, color="0.6", lw=0.6, ls=":")
    ax.set_yscale("log")
    ax.set_ylim(1e-14, 1e-7)
    ax.set_xlim(330, 540)
    ax.set_xlabel("photon energy [keV]")
    ax.set_ylabel(r"$F_E$ [ph cm$^{-2}$ s$^{-1}$ keV$^{-1}$]")
    ax.text(0.03, 0.95, "(a)", transform=ax.transAxes, va="top", fontsize=7.5)

    m = np.geomspace(1e-6, 2e-2, 60)
    for name, s in SOURCES.items():
        F = [gamma_spectrum(E, mm, s["M"], s["d"])[1] for mm in m]
        bx.plot(m, F, color=cols[name], lw=1.2)
        bx.plot(s["mdot"], gamma_spectrum(E, s["mdot"], s["M"], s["d"])[1], "o", color=cols[name], ms=4)
    bx.axhline(COSI_NARROW, color="black", lw=0.9)
    bx.axhline(3 * COSI_NARROW, color="black", lw=0.9, ls="--")
    bx.set_xscale("log"); bx.set_yscale("log")
    bx.set_xlim(1e-6, 2e-2); bx.set_ylim(1e-16, 1e-4)
    bx.set_xlabel(r"accretion rate $\dot m$")
    bx.set_ylabel(r"line flux, 429 + 478 keV [ph cm$^{-2}$ s$^{-1}$]")
    bx.text(0.97, 0.05, "(b)", transform=bx.transAxes, va="bottom", ha="right", fontsize=7.5)

    h = [Line2D([], [], color=PALETTE["red"], lw=1.2), Line2D([], [], color=PALETTE["blue"], lw=1.2),
         Line2D([], [], color="0.3", lw=1.2), Line2D([], [], color="0.3", lw=1.2, ls="--"),
         Line2D([], [], color="0.3", marker="o", ls="none", ms=4),
         Line2D([], [], color="black", lw=0.9), Line2D([], [], color="black", lw=0.9, ls="--"),
         Line2D([], [], color="0.6", lw=0.6, ls=":")]
    l = ["V404 Cyg (2.39 kpc)", "A0620$-$00 (1.06 kpc)", r"(a) quiescent $\dot m$", r"(a) hard state, $\dot m = 0.02$",
         r"(b) quiescent $\dot m$", "COSI 2-yr 3$\\sigma$, narrow line", "COSI, broadened line (estimate)",
         "(a) rest energies 429, 478 keV"]
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.0), fontsize=6.2,
               columnspacing=1.2)
    fig.savefig(f"{FIGDIR}/spallation_gamma_spectrum.png", dpi=300)
    plt.close(fig)
    return out


if __name__ == "__main__":
    style()
    nums = json.load(open(f"{OUT}/paper_numbers.json"))
    li = li_figure(nums)
    gam = gamma_figure()
    for k, v in li.items():
        print(k, {kk: (round(1e3 * vv) if not isinstance(vv, list) else [round(1e3 * q) for q in vv]) for kk, vv in v.items()}, "(mA)")
    for k, v in gam.items():
        print(k, {kk: f"{vv:.3g}" for kk, vv in v.items()})
    json.dump({"li": li, "gamma": gam}, open(f"{OUT}/spectra_numbers.json", "w"), indent=1, default=float)
