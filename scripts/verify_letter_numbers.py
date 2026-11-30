"""
Reproduce every computed number in the Letter (Paper/BlackHole_Paper/main.tex).

Two layers:
  1. the paper pipeline (scripts/bh_spallation_dutycycle.py, scripts/paper_figures.compute_numbers,
     scripts/fig_benchmark.py, scripts/fig_spectra.py), re-run here;
  2. independent re-implementations written in this file (own launch sampler, own Schwarzschild escape
     test, own fluence integral, own yield integration, own Roche-lobe and Bondi-Hoyle-Lyttleton
     arithmetic) that do not call the paper code, and are compared with layer 1.

Literature inputs are listed with the arXiv source they were checked against.

    PYTHONPATH=. .venv/bin/python scripts/verify_letter_numbers.py
"""
import json

import numpy as np
from scipy.special import gammaincc, gamma

# ------------------------------------------------------------------------------------------
# Constants (cgs) used by the independent layer
# ------------------------------------------------------------------------------------------
C = 2.99792458e10
G = 6.674e-8
MSUN = 1.989e33
MP_G = 1.6726e-24
MP_MEV = 938.272
YR = 3.156e7
AU = 1.496e13
RSUN = 6.957e10
KPC = 3.0857e21
L_EDD_SUN = 1.26e38                       # erg/s per Msun (kappa_es = 0.4 cm^2/g convention)
MDOT_EDD_SUN = 1.39e18                    # g/s per Msun = L_Edd / (0.1 c^2), as in NMY96 eq. (2.14)
ROWS = []


def row(label, letter, value, fmt="{:.3g}", note=""):
    ROWS.append((label, letter, fmt.format(value) if not isinstance(value, str) else value, note))


# ------------------------------------------------------------------------------------------
# Section II: benchmark against Doyle et al. (2021)
# ------------------------------------------------------------------------------------------
# Doyle et al. Table 1 (from Klein et al. 2021), checked in arXiv:2102.01835 source:
be_he, be_he_e = 0.0041, 0.0010            # x 1e-8
o_he, o_he_e = 298.9, 25.7
be_fe, be_fe_e = 3.98e-4, 1.40e-4
o_fe = 29.02
# Asplund et al. 2009 Table 1 meteoritic (arXiv:0909.0948 source):
ci = {"Li": 3.26, "Be": 1.30, "B": 2.79, "O": 8.40, "Fe": 7.45}
ci_fe = lambda z: 10 ** (ci[z] - ci["Fe"])
be_o = be_he / o_he
be_o_err = be_o * np.hypot(be_he_e / be_he, o_he_e / o_he)
row("Be/O observed", "1.37e-5 (abstract 1.4e-5)", be_o)
row("Be/O error (sigma_spread)", "0.35e-5", be_o_err)
row("Be/Fe excess over CI (observed)", "560 +/- 200", be_fe / ci_fe("Be"), "{:.0f}",
    note=f"+/- {be_fe_e / ci_fe('Be'):.0f}; Doyle quote >~500x with Lodders CI")
sigma_be, dil = 1e-26, 1 / 3
for lab, f, d, letter in (("Jovian rings", 1e7, dil, "1.3e7"), ("J1407b rings", 1e6, dil, "1.3e8"),
                          ("Saturn rings", 6e4, dil, "2.2e9"), ("GCR f=10", 10.0, 1.0, "4e12"),
                          ("GCR f=1", 1.0, 1.0, "4e13")):
    t = be_o / (sigma_be * f * d) / YR
    row(f"time to Be/O_obs, {lab} [yr]", letter, t)
be_o_model = sigma_be * 1e7 * 1e7 * YR * dil
row("model Be/O after 1e7 yr Jovian ring", "1.05e-5", be_o_model)
row("O/Fe observed / CI", "3.3", o_fe / ci_fe("O"), "{:.2f}")
row("model Be/Fe / CI", "430", (ci_fe("Be") + be_o_model * o_fe) / ci_fe("Be"), "{:.0f}")
row("model Li/Fe / CI", "6", (ci_fe("Li") + be_o_model * o_fe) / ci_fe("Li"), "{:.1f}")
row("model B/Fe / CI", "15", (ci_fe("B") + be_o_model * o_fe) / ci_fe("B"), "{:.1f}")
row("destruction negligible below Be/O ~", "(not in letter)", 1e-26 / 2e-25 * np.exp(-1), "{:.1e}",
    note="peak Be/O = (s_Be/s_d)/e; e-fold of growth at F = 1/s_d")

# ------------------------------------------------------------------------------------------
# Section III: hot flow (independent implementation)
# ------------------------------------------------------------------------------------------
ALPHA, C1, THETA = 0.3, 0.5, 0.55 / 6
row("kT_i at x [MeV]", "86/x", THETA * MP_MEV, "{:.1f}")
# alpha + alpha -> 7Li + p threshold from atomic masses (u): Q and lab threshold
u = 931.494
q_val = (2 * 4.002602 - 7.016003 - 1.007825) * u
row("alpha+alpha->7Li+p lab threshold [MeV]", "35", -q_val * 2, "{:.1f}", note=f"Q = {q_val:.2f} MeV")


def own_fast_flux(x, mdot, M, e_th, m_mev, abund):
    r = x * 2 * G * M * MSUN / C ** 2
    vr = C1 * ALPHA * C / np.sqrt(2 * x)
    n = mdot * MDOT_EDD_SUN * M / (4 * np.pi * r ** 2 * vr * MP_G)
    kT = THETA * MP_MEV / x
    y = e_th / kT
    frac = gammaincc(1.5, y)
    e_mean = kT * gammaincc(2.5, y) * gamma(2.5) / np.maximum(frac * gamma(1.5), 1e-300)
    v = C * np.sqrt(2 * e_mean / m_mev)                 # rms speed of the ions above threshold
    return abund * n * frac * v, r, vr


def own_inflow(mdot, M, x0=10.0, x1=1e3, n=20000):
    x = np.geomspace(x1, x0, n)
    fp, r, vr = own_fast_flux(x, mdot, M, 10.0, MP_MEV, 1.0)
    fa, _, _ = own_fast_flux(x, mdot, M, 35.0, 4 * MP_MEV, 0.085)
    dt = np.abs(np.diff(r)) / (0.5 * (vr[1:] + vr[:-1]))
    dFp = 0.5 * (fp[1:] + fp[:-1]) * dt
    dFa = 0.5 * (fa[1:] + fa[:-1]) * dt
    li = be = 0.0
    o = 1.0
    for a, b in zip(dFp, dFa):
        k = np.exp(-2e-25 * a)
        li = li * k + 0.085 * 5e-26 * b + 8.3e-4 * o * 1e-26 * a
        be = be * k + 1e-26 * o * a
        o *= k
    return {"t": dt.sum(), "Fp": dFp.sum(), "Fa": dFa.sum(), "Li_H": li, "Be_O": be}


a0620 = own_inflow(9.7e-4, 6.6)
v404 = own_inflow(1.22e-9 / (MDOT_EDD_SUN * 12 * YR / MSUN), 9.0)
row("A0620 infall 1e3->10 r_s time [s]", "13 s", a0620["t"], "{:.1f}")
row("A0620 F_p to 10 r_s [cm^-2]", "3.8e22", a0620["Fp"])
row("A0620 Be/O at 10 r_s", "3.8e-4", a0620["Be_O"])
row("  ratio to WD Be/O", "28", a0620["Be_O"] / be_o, "{:.0f}")
row("V404 infall time [s]", "<20 s (abstract)", v404["t"], "{:.1f}")
row("NBM97 V404 mdot (M=12)", "4.6e-3", 1.22e-9 / (MDOT_EDD_SUN * 12 * YR / MSUN))

# 1PN cancellation for an outgoing radial ion, x = 10, v = 0.35c: bracket (4GM/r + 3 v^2)/c^2
row("1PN outward term / Newtonian at 10 r_s, v=0.35c", "57%", 100 * (4 * 0.5 / 10 + 3 * 0.35 ** 2), "{:.1f}")

# Independent launch + exact Schwarzschild escape test (2e6 launches per radius, chunked)
def own_escape(x0, n_tot=2_000_000, seed=2024, chunk=100_000):
    rng = np.random.default_rng(seed)
    yg = np.geomspace(x0, 1e5, 400)
    ne = nn = neq = 0
    for _ in range(n_tot // chunk):
        z = rng.uniform(-1, 1, chunk)
        lat = np.arcsin(z)
        sp = np.sqrt(THETA / x0) * np.sqrt(rng.chisquare(3, chunk))     # Maxwellian speed, radial
        vt = 0.4 * np.cos(lat) / np.sqrt(2 * x0)                          # rotation 0.4 v_K
        v2 = sp ** 2 + vt ** 2
        gm = 1 / np.sqrt(1 - v2)
        E2 = gm ** 2 * (1 - 1 / x0)
        L = gm * x0 * vt
        Vm = np.max((1 - 1 / yg)[None, :] * (1 + (L[:, None] / yg[None, :]) ** 2), axis=1)
        esc = (E2 >= 1) & (E2 >= Vm)
        En = 0.5 * v2 - 0.5 / x0
        Vn = np.max(-0.5 / yg[None, :] + 0.5 * (x0 * vt[:, None]) ** 2 / yg[None, :] ** 2, axis=1)
        nn += np.sum((En >= 0) & (En >= Vn))
        ne += esc.sum()
        neq += np.sum(np.abs(sp[esc] * np.sin(lat[esc]) / np.sqrt(v2[esc])) < 0.3)
    return ne / n_tot, nn / n_tot, neq / ne / 0.3, np.sqrt(ne) / n_tot


f_esc_own, f_esc_newt, g_own, f_err = own_escape(10.0)
row("f_esc exact Schwarzschild, r0=10 (own, 2e6)", "1.6%", 100 * f_esc_own, "{:.2f}%",
    note=f"+/- {100 * f_err:.2f}%")
row("f_esc Newtonian, r0=10 (own, same ions)", "= exact", 100 * f_esc_newt, "{:.2f}%")
row("equatorial enhancement g (own)", "1.17", g_own, "{:.2f}")
for xx in (5.0, 20.0, 50.0):
    fe, fn, gg, _ = own_escape(xx, n_tot=500_000, seed=int(xx))
    row(f"f_esc exact / Newtonian, r0={xx:.0f} (own)", "1.5-1.7%", f"{100 * fe:.2f}% / {100 * fn:.2f}%")
mc = json.load(open("output/spallation/summary.json"))["outcomes"]
for r in mc:
    if "mc_1pn" in r:
        row(f"SERPENS MC r0={r['r0']}: 1PN / Newtonian (12000 each)", "5.4+/-0.15% pooled; 3.3x; 1.7x; 1.2x",
            f"{100 * r['mc_1pn']['escaped']:.2f}% / {100 * r['mc_newtonian']['escaped']:.2f}%",
            note=f"1PN/exact = {r['mc_1pn']['escaped'] / f_esc_own:.2f}; err {100 * r['mc_1pn_esc_err']:.2f}%")
big = json.load(open("output/spallation/repro_mc_big.json"))
row("SERPENS MC (seed 202) r0=10 1PN", "", f"{big['1PN_10'][2]:.2f}% +/- {big['1PN_10'][3]:.2f}%")
rep = json.load(open("output/spallation/repro_mc.json"))
row("SERPENS Newtonian vs analytic, same 3000 ions", "99.7% of 3000", 100 * rep["newtonian"]["agreement_with_analytic"],
    "{:.1f}%")


# ------------------------------------------------------------------------------------------
# Delivery geometry
# ------------------------------------------------------------------------------------------
def eggleton(q):
    return 0.49 * q ** (2 / 3) / (0.6 * q ** (2 / 3) + np.log(1 + q ** (1 / 3)))


f_esc_fid, g_fid = f_esc_own, g_own
for name, M, M2, letter in (("A0620-00", 6.6, 0.40, "1.5e-4"), ("V404 Cyg", 9.0, 0.54, "1.5e-4"),
                            ("XTE J1118+480", 7.5, 0.20, "0.9e-4")):
    th = eggleton(M2 / M)
    row(f"theta=R_L/a {name}", "", th, "{:.3f}")
    row(f"f_int {name}", letter, f_esc_fid * g_fid * th ** 2 / 4)
for name, R, a, letter_th, letter_f in (("Gaia BH1", 0.99, 1.40, "3.3e-3", "5e-8"),
                                        ("Gaia BH2", 7.77, 4.96, "7.3e-3", "2.5e-7"),
                                        ("Gaia BH3", 4.936, 16.17 * (32.70 + 0.76) / 32.70, "1.4e-3", "9e-9")):
    th = R * RSUN / (a * AU)
    row(f"theta=R2/a {name}", letter_th, th)
    row(f"f_int {name}", letter_f, f_esc_fid * g_fid * th ** 2 / 4)
# A0620 separation in r_s
P = 0.32301405 * 86400
a = (G * (6.6 + 0.40) * MSUN * P ** 2 / (4 * np.pi ** 2)) ** (1 / 3)
row("A0620 separation [r_s]", "~1e5", a / (2 * G * 6.6 * MSUN / C ** 2))

# Gaia BH1 Bondi-Hoyle-Lyttleton (solar-like wind 2e-14 Msun/yr; wind speed range)
for vw in (400e5, 830e5):
    vorb = np.sqrt(G * (9.62 + 0.93) * MSUN / (1.40 * AU))
    vrel = np.hypot(vw, vorb)
    rho = 2e-14 * MSUN / YR / (4 * np.pi * (1.40 * AU) ** 2 * vw)
    mdot_bhl = np.pi * (2 * G * 9.62 * MSUN / vrel ** 2) ** 2 * rho * vrel
    row(f"Gaia BH1 BHL mdot (v_w={vw / 1e5:.0f} km/s)", "1e-11 .. 1e-10", mdot_bhl / (MDOT_EDD_SUN * 9.62))
row("Gaia BH3 mdot in our convention (Cappelluti f_Edd x 7.3e-6/7.27e-7)", "1e-7",
    1e-8 * 7.3e-6 / (MDOT_EDD_SUN * 33 * YR / MSUN))
row("Gaia BH2 mdot (El-Badry: 4e-16 Msun/yr)", "2e-9", 4e-16 / (MDOT_EDD_SUN * 8.94 * YR / MSUN))

# ------------------------------------------------------------------------------------------
# Pipeline (layer 1) and cross-checks against layer 2
# ------------------------------------------------------------------------------------------
from src import bh_spallation as bs                                   # noqa: E402
import scripts.bh_spallation_dutycycle as dc                         # noqa: E402
from scripts.paper_figures import compute_numbers                    # noqa: E402

assert bs.ALPHA_VISC == ALPHA
pipe = bs.inflow_yields(10.0, 9.7e-4)
row("CHECK pipeline F_p vs own (A0620)", "ratio ~1", pipe["F_p"] / a0620["Fp"], "{:.4f}")
row("CHECK pipeline Li/H vs own (A0620)", "ratio ~1", pipe["Li_H"] / a0620["Li_H"], "{:.4f}")
row("CHECK pipeline Be/O vs own (A0620)", "ratio ~1", pipe["Be_O0"] / a0620["Be_O"], "{:.4f}")
f_pipe, g_pipe = dc.escape_and_g(10.0)
row("CHECK pipeline f_esc (2e4, seed 3)", "1.6%", 100 * f_pipe, "{:.2f}%")
row("CHECK pipeline g", "1.17", g_pipe, "{:.2f}")
row("calibration slope P", "", dc.P_ADAF, "{:.2f}")
row("calibration check: V404 fit -> L/L_Edd", "1e-5 (NBM97 ~1e-6)", float(dc.L_of_mdot(dc.MDOT_V404_FIT)), "{:.1e}")
row("XTE quiescent mdot", "", dc.DUTY["XTE J1118+480"]["mdot_q"])
row("XTE 2000 peak L/L_Edd (45 mCrab)", "", 45 * dc._L_MCRAB_XTE, "{:.1e}")

nums = compute_numbers()
for name in ("A0620-00", "XTE J1118+480", "V404 Cyg"):
    c = nums[name]["cases"]
    q = c["quiescent"][10.0]["ALi"]
    o = c["outbursts"][10.0]["ALi"]
    full = [v for r0 in (5.0, 10.0, 20.0) for v in c["outbursts"][r0]["ALi"]]
    row(f"A(Li) {name} quiescent (tau 1e7..1e9)", "", f"{q[0]:.2f} .. {q[1]:.2f}")
    row(f"A(Li) {name} + outbursts (tau 1e7..1e9)", "table", f"{o[0]:.2f} .. {o[1]:.2f}",
        note=f"r0 5-20: {min(full):.2f} .. {max(full):.2f}; outburst boost {o[0] - q[0]:+.2f} dex")
    obs = {"A0620-00": 2.31, "XTE J1118+480": 1.78, "V404 Cyg": 2.70}[name]
    tau = 10 ** (7 + (obs - o[0]) * 2 / (o[1] - o[0]))
    row(f"tau_dep implied by observed A(Li) {name} [yr]", "", tau, "{:.1e}")
    be = nums[name]["beryllium"]
    row(f"A(Be) - A(Li) {name}", "0.55 dex below", be["ABe_minus_ALi"], "{:.2f}")
    row(f"A(Be) at observed Li {name}", "table", be["ABe_at_observed_Li"], "{:.2f}",
        note=f"= {10 ** (be['ABe_at_observed_Li'] - 1.38):.1f}x solar (A_Be,sun = 1.38)")
    row(f"f_int pipeline {name}", "", c["outbursts"][10.0]["f_int"])
for name in ("Gaia BH1", "Gaia BH2", "Gaia BH3"):
    row(f"A(Li) {name} (tau 1e7..1e9)", "table", f"{nums[name]['ALi'][0]:.1f} .. {nums[name]['ALi'][1]:.1f}")
    row(f"f_int pipeline {name}", "", nums[name]["f_int"])
json.dump(nums, open("output/spallation/paper_numbers.json", "w"), indent=1, default=float)

# Sensitivities at r0 = 10, outbursts, tau = 1e8 (geometric middle)
saved = bs.THETA_ION
base = compute_numbers()
bs.THETA_ION = 1.0 / 6.0
hot = compute_numbers()
bs.THETA_ION = saved
for name in ("A0620-00", "V404 Cyg"):
    d = np.mean(hot[name]["cases"]["outbursts"][10.0]["ALi"]) - np.mean(base[name]["cases"]["outbursts"][10.0]["ALi"])
    row(f"T_i 55%->100% virial, {name} [dex]", "+1.6", d, "{:+.2f}")

# Mixing ratios chi_X = n_X / n_tot (Arras et al. 2022), Section I and Table I
from scripts.bh_spallation_systems import log_chi, LOG_H_PER_TOT       # noqa: E402
row("log10(n_H/n_tot), Asplund photosphere", "-0.036 (n_tot = 1.086 n_H)", LOG_H_PER_TOT, "{:.4f}")
row("GALEX J2339 log chi_Be (Be/He, H/He = 10^-3.51)", "-10.39",
    np.log10(be_he * 1e-8 / (1 + 10 ** -3.51)), "{:.2f}")
for lab, A, letter in (("A0620 obs", 2.31, "-9.73"), ("V404 obs", 2.70, "-9.34"), ("XTE obs limit", 1.78, "-10.26"),
                       ("Gaia BH1 obs", 2.3, "-9.74"), ("template star", 0.35, "-11.69"), ("solar Be", 1.38, "-10.66")):
    row(f"log chi {lab}", letter, log_chi(A), "{:.2f}")
for name, letter in (("A0620-00", "-11.7 to -9.7; Be -10.3"), ("XTE J1118+480", "-12.0 to -10.0; Be <=-10.8"),
                     ("V404 Cyg", "-10.8 to -8.8; Be -9.9")):
    o = nums[name]["cases"]["outbursts"][10.0]["ALi"]
    row(f"log chi_Li pred {name}", letter,
        f"{log_chi(o[0]):.2f} .. {log_chi(o[1]):.2f}; Be {log_chi(nums[name]['beryllium']['ABe_at_observed_Li']):.2f}")
for name, letter in (("Gaia BH1", "<-26"), ("Gaia BH2", "<-24"), ("Gaia BH3", "<-22")):
    row(f"log chi_Li pred {name} (max)", letter, log_chi(nums[name]["ALi"][1]), "{:.1f}",
        note="BH1 with mdot up to 1.3e-10: " + f"{log_chi(nums[name]['ALi'][1] + 2 * np.log10(1.29e-10 / 7e-12)):.1f}"
        if name == "Gaia BH1" else "")
# Setup figure (Fig. 1) numbers
from scripts.fig_setup import escaper_directions                     # noqa: E402
d = escaper_directions()
th = eggleton(0.060)
row("Fig 1a: escapers of 2e5 launches / hits within theta", "3230 / 42",
    f"{len(d)} / {int(np.sum(np.arccos(np.clip(d[:, 0], -1, 1)) < th))}")
R_b = (3 * 4e23 / (4 * np.pi * 1.3)) ** (1 / 3)
r_t = R_b * (0.548 * MSUN / 4e23) ** (1 / 3)
row("Fig 1c: moon radius [km] / tidal radius [R_sun]", "0.84 R_sun", f"{R_b / 1e5:.0f} km / {r_t / RSUN:.2f}")
from scripts.fig_benchmark import hot_flow_track, BE_O_OBS as _BEO, SUN, CI as _CI   # noqa: E402
from scripts.bh_spallation_dutycycle import MDOT_A0620_FIT as _MA                  # noqa: E402
_x, _t, _be, _F = hot_flow_track(_MA, 6.6)
row("Fig 1b: radius where A0620 infall reaches GALEX Be/O [r_s]", "33", float(_x[np.argmax(_be >= _BEO)]), "{:.1f}")
_rel = {z: 10 ** ((SUN[z][0] - SUN["Fe"][0]) - (_CI[z] - _CI["Fe"])) for z in ["Li", "Be", "B", "O", "Mg", "Si", "Ca", "Ti", "Cr", "Mn"]}
row("Sun: CI/sun Li/Fe factor", "180", 1 / _rel["Li"], "{:.0f}")
row("Sun: other z/Fe within factor of CI", "1.8", max(max(v, 1 / v) for k, v in _rel.items() if k != "Li"), "{:.2f}")
from scripts.serpens_clouds import ion_cloud                                        # noqa: E402
for _rot, _let in ((None, "60%"), (0.0, "49%"), (0.8, "88%")):
    _p = ion_cloud(False, n_keep=0, rotation=_rot)[0]
    _r = np.linalg.norm(_p, axis=1); _m = (_r > 3) & (_r < 10)
    row(f"Fig 1b: ions within 30 deg of equator, 3-10 r_s, Omega/Omega_K={0.4 if _rot is None else _rot}", _let,
        f"{100 * np.mean(np.abs(_p[_m, 2]) / _r[_m] < 0.5):.1f}%", note="isotropic 50%")
from src.bh_spallation import SpallationConfig as _SC, _launch as _ln, classify_central as _cc  # noqa: E402
_pos, _vel = _ln(_SC(r0=10.0, n_particles=20000, seed=31), np.random.default_rng(31))
_x = np.linalg.norm(_pos, axis=1); _rh = _pos / _x[:, None]
_vt = np.linalg.norm(_vel - np.sum(_vel * _rh, axis=1)[:, None] * _rh, axis=1)
_g = 1 / np.sqrt(1 - np.sum(_vel ** 2, axis=1))
_fate = _cc(_pos, _vel, "schwarzschild")
row("Fig 4b: max L of launched ions [r_s c] / L_ISCO", "<~1.0 / sqrt3", f"{np.max(_g * _x * _vt):.3f} / {np.sqrt(3):.3f}")
row("Fig 4b: escaped / retained (exact, 2e4 ions)", "1.7% / 0", f"{100 * np.mean(_fate == bs.ESCAPED):.2f}% / {np.mean(_fate == bs.RETAINED)}")
from scripts.fig_setup_pair import debris_cloud, a_p_l1, A_P                         # noqa: E402
row("Fig 1c: planet orbit 5.2 au x 1.5/0.548 [au] / factor", "14 / 2.7", f"{A_P:.2f} / {1.5 / 0.548:.2f}")
_q = r_t / AU; _r0 = a_p_l1(A_P); _a0 = 0.5 * (_r0 + _q); _GM = 4 * np.pi ** 2 * 0.548
_tf = np.pi * np.sqrt(_a0 ** 3 / _GM)
_, _deb = debris_cloud(_q, 0.548 * MSUN, R_b, r_t, A_P, _tf)
row("Fig 1c: infall time from L1 [yr]", "11", _tf, "{:.1f}")
row("Fig 1c: debris bound fraction / min return period [yr]", "70% / 3.6", f"{100 * _deb['f_bound']:.1f}% / {_deb['P_min']:.2f}")
_Mcvz = 10 ** -5.29 * 0.548 * MSUN
row("WD CVZ hydrogen mass [g] (H/He=10^-3.5 by number)", "4e23", _Mcvz * 10 ** -3.5 * 1.008 / 4.003, "{:.2e}")
_rtb = R_b * (6.6 * MSUN / 4e23) ** (1 / 3)
row("moon tidal radius at A0620 [R_sun] / [r_s]", "1.9 / 7e4", f"{_rtb / RSUN:.2f} / {_rtb / (2 * G * 6.6 * MSUN / 2.998e10 ** 2):.2e}")
row("(m_e/m_p)^2", "3e-7", (1 / 1836.15) ** 2, "{:.2e}")
row("proton / electron gyrofrequency per G", "1.5 kHz / 2.8 MHz",
    f"{4.803e-10 / (2 * np.pi * 1.6726e-24 * 2.998e10):.0f} Hz / {4.803e-10 / (2 * np.pi * 9.109e-28 * 2.998e10) / 1e6:.2f} MHz")
from scripts.fig_overview import bodies as _bodies                                    # noqa: E402
for _n, _M, _R, _c, _m in _bodies():
    row(f"Fig 0a: G M m_p / R, {_n.splitlines()[0]} [MeV]", {"black hole, $10\\,r_s$": "47", "white dwarf": "0.08",
        "Sun": "<~2e-3", "K-dwarf companion": "<~2e-3"}.get(_n.splitlines()[0], "(fig.)"),
        6.674e-8 * _M * 1.6726e-24 / _R / 1.602176634e-6, "{:.3g}")
row("planet orbit for 1-1.5 Msun progenitor [au]", "9.5-14", f"{5.2 / 0.548:.2f} - {5.2 * 1.5 / 0.548:.2f}")
from scripts.fig_em import B_adaf, B_dipole, r_gyro, R_S as _RS, R_P as _RP            # noqa: E402
row("ADAF B at 10 r_s, A0620 (NMQ98 scaling) [G]", "1e6", B_adaf(10.0), "{:.3g}")
row("10 MeV proton gyroradius at 10 r_s [cm] / over r", "0.5 / 2e-8",
    f"{r_gyro(10.0, B_adaf(10.0)):.2f} / {r_gyro(10.0, B_adaf(10.0)) / (10 * _RS):.2e}")
row("10 MeV proton gyroradius at 5 R_p [km] / over r", "130 / 4e-4",
    f"{r_gyro(10.0, B_dipole(5.0)) / 1e5:.0f} / {r_gyro(10.0, B_dipole(5.0)) / (5 * _RP):.2e}")
row("Li I doublet separation [A]", "0.15", 6707.91 - 6707.76, "{:.2f}")
row("rotational broadening vsini=41/114 km/s [A]", "0.9-2.6", f"{6707.8 * 41 / 2.99792458e5:.2f} / {6707.8 * 114 / 2.99792458e5:.2f}")

# ------------------------------------------------------------------------------------------
w = max(len(r[0]) for r in ROWS)
print(f"{'quantity':{w}s} | {'letter':28s} | reproduced | note")
for lab, let, val, note in ROWS:
    print(f"{lab:{w}s} | {let:28s} | {val:10s} | {note}")
