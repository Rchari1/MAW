"""
Setup figure for the Letter: the two polluted systems.

Top row (black hole, A0620-00, q = 0.060):
  (a) the binary in the co-rotating frame, to scale: field lines of the effective (gravitational +
      centrifugal) acceleration, the five Lagrange points, the Roche lobes, the gas overflowing at L1
      (REBOUND test particles coloured by their SERPENS DTFE density), the accretion disk, and the
      directions of ions that escape the hot flow (exact Schwarzschild classification), with those that
      strike the companion highlighted.
  (b) zoom on the black hole: SERPENS ions evaporated at 10 r_s (Newtonian IAS15, ISCO collision radius),
      sampled for constant launching over 300 r_s/c, coloured by their DTFE projected density, with the
      Delaunay tessellation; radial field lines of the black hole; escaping trajectories; and the radius
      at which gas falling through the flow reaches the Be/O of GALEX J2339-0424 (Fig. Be/O markers).

Bottom row (white dwarf, GALEX J2339-0424; the scenario of Doyle et al. 2021), present day:
  (c) the white dwarf (0.548 Msun, Klein et al. 2021) accreting from its debris disk, a giant planet on
      an illustrative 3 au orbit, and the past orbit of the icy moon (4e23 g, 1.3 g cm^-3; Doyle et al.)
      after it was scattered inward: apocentre at the planet's orbit, pericentre at the tidal radius
      r_t = R_b (M_WD / m_b)^(1/3) = 0.84 Rsun, where it was disrupted. Accretion of the parent body
      lasted 2-4 Myr (Doyle et al.), so the planet's present position is unrelated to the scattering point.
  (d) zoom on the giant planet, meridional plane: dipole |B| for a Jovian equatorial surface field of
      4.3 G, field lines, a ring at 1.24-2.27 R_p (Saturn's main rings, illustrative), and guiding-centre
      bounce paths of trapped protons; paths on field lines that thread the ring end on it.

    PYTHONPATH=. .venv/bin/python scripts/fig_setup_pair.py
"""
import warnings

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.patches import Circle, Rectangle, ConnectionPatch, Arc, FancyArrowPatch
from matplotlib.lines import Line2D
from mpl_toolkits.axes_grid1 import make_axes_locatable
from scipy.optimize import brentq

from src.paperstyle import fullpage_figsize
from scripts.paper_figures import style, trajectory_paths
from scripts.bh_spallation_systems import roche_lobe_over_a
from scripts.fig_setup import (roche_potential, lagrange_L1, escaper_directions, M_BH, M_2, MU,
                               CMAP, C_ESC, C_HIT)
from scripts.fig_benchmark import hot_flow_track, BE_O_OBS
from scripts.bh_spallation_dutycycle import MDOT_A0620_FIT
from scripts.serpens_clouds import stream_cloud, ion_cloud, dtfe_2d

warnings.filterwarnings("ignore")
FIG = "Paper/BlackHole_Paper/Figures/setup_bh_wd.png"
G, MSUN, AU, YR, RSUN = 6.674e-8, 1.989e33, 1.496e13, 3.156e7, 6.957e10
C_DEBRIS, C_PROTON, C_RING, C_FIELD = "#7A4FA0", "#2B6CB0", "#A0896B", "0.62"
LAB = dict(fontsize=6.3, zorder=9, bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.9))
ARR = dict(arrowstyle="-", lw=0.5, color="0.2")
TAG = dict(ha="left", va="top", fontsize=7.2, zorder=10,
           bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85))


def lagrange_points():
    dphi = lambda x: (roche_potential(x + 1e-7, 0) - roche_potential(x - 1e-7, 0)) / 2e-7
    L1 = lagrange_L1()
    L2 = brentq(dphi, 1.02, 2.0)
    L3 = brentq(dphi, -2.0, -0.05)
    return {"L$_1$": (L1, 0.0), "L$_2$": (L2, 0.0), "L$_3$": (L3, 0.0),
            "L$_4$": (0.5, np.sqrt(3) / 2), "L$_5$": (0.5, -np.sqrt(3) / 2)}


def bh_row(ax, bx, cax, fig):
    theta = roche_lobe_over_a(M_2 / M_BH)
    x_l1 = lagrange_L1()
    phi_l1 = roche_potential(x_l1, 0)
    r_disk = 0.7 * roche_lobe_over_a(M_BH / M_2)
    LP = lagrange_points()

    XL, YL = (-1.2, 1.45), (-0.97, 0.97)
    X, Y = np.meshgrid(np.linspace(*XL, 1000), np.linspace(*YL, 740))
    PHI = roche_potential(X, Y)
    R = np.hypot(X, Y)
    x_l2 = LP["L$_2$"][0]
    in_donor = (PHI <= phi_l1) & (X > x_l1) & (X < x_l2) & (np.hypot(X - 1, Y) < 0.45)

    # field lines of the effective acceleration -grad(Phi) in the co-rotating frame
    xs, ys = np.linspace(*XL, 260), np.linspace(*YL, 190)
    SX, SY = np.meshgrid(xs, ys)
    h = 1e-5
    gx = -(roche_potential(SX + h, SY) - roche_potential(SX - h, SY)) / (2 * h)
    gy = -(roche_potential(SX, SY + h) - roche_potential(SX, SY - h)) / (2 * h)
    hide = ((roche_potential(SX, SY) <= phi_l1) & (SX > x_l1) & (SX < x_l2) & (np.hypot(SX - 1, SY) < 0.45)) | \
           (np.hypot(SX, SY) < r_disk)
    gx, gy = np.where(hide, np.nan, gx), np.where(hide, np.nan, gy)
    ax.streamplot(xs, ys, gx, gy, density=0.85, color="0.78", linewidth=0.3, arrowsize=0.35,
                  zorder=0.5, broken_streamlines=True)

    disk = np.where(R < r_disk, (np.maximum(R, 0.01) / r_disk) ** -0.75, np.nan)
    ax.imshow(disk, extent=(*XL, *YL), origin="lower", cmap=CMAP, norm=LogNorm(0.5, 12), zorder=1)
    ax.add_patch(Circle((0, 0), r_disk, fill=False, lw=0.5, ec="#3B6E8F", zorder=1.5))

    # escaping ions: asymptotic directions projected on the orbital plane
    dirs = escaper_directions()
    hits = np.arccos(np.clip(dirs[:, 0], -1, 1)) < theta
    rng = np.random.default_rng(3)
    miss = np.where(~hits)[0]
    for i in rng.choice(miss, size=min(45, len(miss)), replace=False):
        n = np.hypot(dirs[i, 0], dirs[i, 1])
        ax.plot([0, 2.2 * dirs[i, 0] / n], [0, 2.2 * dirs[i, 1] / n], color=C_ESC, lw=0.3, alpha=0.22, zorder=2)
    for i in np.where(hits)[0]:
        ca = dirs[i, 0]
        s_hit = ca - np.sqrt(max(theta ** 2 - (1 - ca ** 2), 0.0))
        ax.plot([0, s_hit * dirs[i, 0]], [0, s_hit * dirs[i, 1]], color=C_HIT, lw=0.55, zorder=6)

    shade = np.where(in_donor, 1 - 0.55 * np.hypot(X - 1, Y) / theta, np.nan)
    ax.imshow(shade, extent=(*XL, *YL), origin="lower", cmap="YlOrBr", vmin=0, vmax=1.4, zorder=4)
    ax.contour(X, Y, np.where((X > x_l1) & (X < x_l2) & (np.hypot(X - 1, Y) < 0.45), PHI, np.nan), levels=[phi_l1],
               colors="0.2", linewidths=0.7, linestyles="solid", zorder=5)
    ax.contour(X, Y, np.where((X < x_l1) & (R < 0.85), PHI, np.nan), levels=[phi_l1], colors="0.3",
               linewidths=0.6, linestyles="--", zorder=3)

    # Roche-lobe overflow: REBOUND test particles from L1, coloured by DTFE density
    xy = stream_cloud(MU, x_l1, phi_l1, roche_potential, r_disk)
    rho, _ = dtfe_2d(xy)
    o = np.argsort(rho)
    ax.scatter(xy[o, 0], xy[o, 1], c=rho[o], s=0.25, lw=0, cmap="YlOrBr",
               norm=LogNorm(np.percentile(rho, 5), np.percentile(rho, 99.5)), zorder=6.5, rasterized=True)

    ax.add_patch(Circle((0, 0), 0.012, color="black", zorder=7))
    for name, (lx, ly) in LP.items():
        ax.plot(lx, ly, "+", color="black", ms=5, mew=0.8, zorder=8)
    off = {"L$_1$": (-0.1, -0.24), "L$_2$": (0.0, 0.12), "L$_3$": (0.0, 0.12),
           "L$_4$": (0.11, 0.0), "L$_5$": (-0.11, 0.0)}
    for name, (lx, ly) in LP.items():
        dxo, dyo = off[name]
        if name == "L$_1$":
            ax.annotate(name, xy=(lx, ly), xytext=(lx + dxo, ly + dyo), ha="center", arrowprops=ARR, **LAB)
        else:
            ax.text(lx + dxo, ly + dyo, name, ha="center", va="center", **LAB)
    for sgn in (1, -1):
        ax.plot([0, np.cos(theta)], [0, sgn * np.sin(theta)], color="0.2", lw=0.5, ls=":", zorder=6)
    ax.add_patch(Arc((0, 0), 0.62, 0.62, theta1=-np.degrees(theta), theta2=np.degrees(theta), lw=0.7,
                     color="0.1", zorder=7))
    ax.text(0.345, 0.0, r"$\theta$", fontsize=7.5, ha="left", va="center", zorder=8,
            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85))
    ax.annotate("", xy=(1.0, 0.66), xytext=(0.0, 0.66), arrowprops=dict(arrowstyle="<->", lw=0.7, color="0.15"),
                zorder=7)
    ax.text(0.5, 0.675, r"$a$", fontsize=7.5, ha="center", va="bottom", zorder=8,
            bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.85))
    ax.annotate("companion\n(fills Roche lobe)", xy=(1.1, 0.12), xytext=(1.2, 0.5), ha="center", arrowprops=ARR, **LAB)
    k = np.argmin(np.abs(xy[:, 0] - 0.6) + np.abs(xy[:, 1] - 0.08))
    ax.annotate("overflow\nstream", xy=(xy[k, 0], xy[k, 1]), xytext=(0.22, 0.44), ha="center", arrowprops=ARR, **LAB)
    ax.annotate("accretion disk", xy=(-0.25, -0.3), xytext=(-0.62, -0.62), ha="center", arrowprops=ARR, **LAB)
    ax.annotate("black hole +\nhot inner flow", xy=(-0.03, 0.03), xytext=(-0.62, 0.44), ha="center",
                arrowprops=ARR, **LAB)
    # sense of the orbit (the binary rotates counter-clockwise; the frame co-rotates with it)
    th = np.radians(np.linspace(118, 150, 20))
    ax.add_patch(FancyArrowPatch((MU + 0.9 * np.cos(th[0]), 0.9 * np.sin(th[0])),
                                 (MU + 0.9 * np.cos(th[-1]), 0.9 * np.sin(th[-1])), connectionstyle="arc3,rad=0.12",
                                 arrowstyle="-|>", mutation_scale=7, lw=0.8, color="0.15", zorder=8))
    ax.text(MU + 0.98 * np.cos(np.radians(134)), 0.98 * np.sin(np.radians(134)), r"$\Omega_{\rm orb}$", fontsize=6.5,
            ha="center", va="center", **{k: v for k, v in LAB.items() if k != "fontsize"})

    # inset: the L1 nozzle, equipotentials and the Delaunay tessellation of the overflow
    IX, IY = (0.6, 0.8), (-0.045, 0.105)
    ia = ax.inset_axes([0.705, 0.025, 0.29, 0.30])
    ia.set_facecolor("black")
    gxi, gyi = np.meshgrid(np.linspace(*IX, 500), np.linspace(*IY, 400))
    pi_ = roche_potential(gxi, gyi)
    lev = phi_l1 + np.linspace(-0.012, 0.006, 10)
    ia.contour(gxi, gyi, pi_, levels=np.sort(lev), colors="0.55", linewidths=0.35, linestyles="solid", zorder=1)
    ia.contour(gxi, gyi, pi_, levels=[phi_l1], colors="white", linewidths=0.7, linestyles="solid", zorder=2)
    sel = (xy[:, 0] > IX[0] - 0.02) & (xy[:, 0] < IX[1] + 0.02) & (xy[:, 1] > IY[0] - 0.02) & (xy[:, 1] < IY[1] + 0.02)
    rho_n, tri_n = dtfe_2d(xy[sel])
    ia.triplot(xy[sel, 0], xy[sel, 1], tri_n.simplices, color="white", lw=0.08, alpha=0.5, zorder=3)
    o2 = np.argsort(rho_n)
    ia.scatter(xy[sel][o2, 0], xy[sel][o2, 1], c=rho_n[o2], s=0.6, lw=0, cmap="inferno",
               norm=LogNorm(np.percentile(rho_n, 3), np.percentile(rho_n, 99.5)), zorder=4, rasterized=True)
    ia.plot(x_l1, 0, "+", color="cyan", ms=6, mew=0.9, zorder=5)
    ia.text(x_l1 + 0.004, -0.012, "L$_1$", color="cyan", fontsize=6, ha="left", va="top", zorder=6)
    ia.text(0.03, 0.95, "L$_1$ zoom", transform=ia.transAxes, color="white", fontsize=5.6, ha="left", va="top",
            zorder=6)
    ia.set_xlim(*IX); ia.set_ylim(*IY); ia.set_aspect("equal"); ia.set_xticks([]); ia.set_yticks([])
    for sp in ia.spines.values():
        sp.set_color("0.2"); sp.set_linewidth(0.7)
    ax.add_patch(Rectangle((IX[0], IY[0]), IX[1] - IX[0], IY[1] - IY[0], fill=False, lw=0.6, ec="0.1", zorder=8))
    ax.indicate_inset_zoom(ia, edgecolor="0.2", lw=0.5)

    zb = 0.035
    ax.add_patch(Rectangle((-zb, -zb), 2 * zb, 2 * zb, fill=False, lw=0.7, ec="black", zorder=8))
    ax.set_xlim(*XL); ax.set_ylim(*YL); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    ax.text(0.015, 0.975, "(a) black hole: A0620$-$00", transform=ax.transAxes, **TAG)

    # ---------------- (b) the hot flow, edge-on: SERPENS ions with the Delaunay tessellation ----------------
    L = 35
    pts, vel, _ = ion_cloud(False)
    xz = pts[:, [0, 2]]
    rho_i, tri = dtfe_2d(xz, vel[:, [0, 2]])
    bx.set_facecolor("black")
    for phi in np.linspace(0, 2 * np.pi, 16, endpoint=False):
        c, s_ = np.cos(phi), np.sin(phi)
        bx.plot([3.2 * c, 60 * c], [3.2 * s_, 60 * s_], color="0.3", lw=0.35, zorder=0.5)
    bx.triplot(xz[:, 0], xz[:, 1], tri.simplices, color="white", lw=0.06, alpha=0.3, zorder=1)
    norm = LogNorm(np.percentile(rho_i, 2), np.percentile(rho_i, 99.8))
    o = np.argsort(rho_i)
    sc = bx.scatter(xz[o, 0], xz[o, 1], c=rho_i[o], s=0.8, lw=0, cmap="inferno", norm=norm, zorder=2,
                    rasterized=True)
    paths, fate = trajectory_paths()
    for i in np.where(fate == 1)[0]:
        bx.plot(paths[i, :, 0], paths[i, :, 2], color=C_ESC, lw=0.7, alpha=0.9, zorder=3)
    x, tt, be, F = hot_flow_track(MDOT_A0620_FIT, 6.6)
    x_be = float(x[np.argmax(be >= BE_O_OBS)])
    bx.add_patch(Circle((0, 0), 1.0, fc="black", ec="white", lw=0.4, zorder=5))
    bx.add_patch(Circle((0, 0), 3.0, fill=False, ls="--", lw=0.7, ec="white", zorder=5))
    bx.add_patch(Circle((0, 0), 10.0, fill=False, ls=":", lw=0.8, ec="white", zorder=5))
    bx.add_patch(Circle((0, 0), x_be, fill=False, ls="-.", lw=0.8, ec="#C9A6E8", zorder=5))
    bx.text(0.0, -x_be + 0.8, "Be/O of GALEX J2339", fontsize=5.6, color="#C9A6E8", ha="center", va="bottom", zorder=6)
    p_all = ion_cloud(False, n_keep=0)[0]                       # all samples, for the statistic
    r_i = np.linalg.norm(p_all, axis=1)
    inner = (r_i > 3) & (r_i < 10)
    f_eq = float(np.mean(np.abs(p_all[inner, 2]) / r_i[inner] < 0.5))
    for sgn in (1, -1):                                         # +-30 deg latitude
        bx.plot([0, 34 * np.cos(np.radians(30))], [0, sgn * 34 * np.sin(np.radians(30))], color="0.55", lw=0.5,
                ls=(0, (2, 2)), zorder=4)
        bx.plot([0, -34 * np.cos(np.radians(30))], [0, sgn * 34 * np.sin(np.radians(30))], color="0.55", lw=0.5,
                ls=(0, (2, 2)), zorder=4)
    bx.text(0.97, 0.97, f"within 30$^\\circ$ of the equator\n(3$-$10 $r_s$): {100 * f_eq:.0f}% (isotropic 50%)",
            transform=bx.transAxes, ha="right", va="top", fontsize=5.4, color="white", zorder=10)
    bx.set_xlim(-L, L); bx.set_ylim(-L, L); bx.set_aspect("equal")
    bx.set_xlabel(r"$x\ [r_s]$", labelpad=1); bx.set_ylabel(r"$z\ [r_s]$ (spin axis)", labelpad=1)
    bx.text(0.03, 0.97, "(b) edge-on", transform=bx.transAxes, ha="left", va="top", fontsize=7, color="white", zorder=10)
    cb = fig.colorbar(sc, cax=cax)
    cb.set_label("ion density (DTFE, relative)", fontsize=6.5); cb.ax.tick_params(labelsize=6)
    for xa, ya in ((zb, zb), (zb, -zb)):
        fig.add_artist(ConnectionPatch(xyA=(xa, ya), coordsA=ax.transData, xyB=(0.0, 1.0 if ya > 0 else 0.0),
                                       coordsB=bx.transAxes, color="0.3", lw=0.5, zorder=10))
    return {"q": M_2 / M_BH, "theta": theta, "escapers": int(len(dirs)), "hits": int(hits.sum()),
            "L": {k: tuple(round(float(c), 4) for c in v) for k, v in LP.items()}, "r_disk": r_disk,
            "stream_samples": int(len(xy)), "ion_samples": int(len(xz)), "x_BeO_GALEX": x_be,
            "f_equatorial_3_10": f_eq}


M_PLANET = 9.546e-4                                # Jupiter mass [Msun]; the planet is illustrative
T_DEB = 5.0                                         # yr after disruption shown in panel (c)
M_PROG = 1.5                                        # Msun, progenitor of GALEX J2339-0424 (Doyle et al., from Cummings 2018)
A_P = 5.2 * M_PROG / 0.548                          # au: a Jupiter analogue after adiabatic mass loss, a ∝ 1/M


def roche_phi(x, y, mu):
    """Co-rotating potential, a = 1, G(M1+M2) = 1, primary at the origin, secondary at (1, 0)."""
    return -(1 - mu) / np.hypot(x, y) - mu / np.hypot(x - 1.0, y) - 0.5 * ((x - mu) ** 2 + y ** 2)


def debris_cloud(q_t, M_wd, R_b, r_t, a_p, t_fall, n=4000, seed=12):
    """
    Fragments of the moon disrupted at pericentre r_t (frozen-in approximation: specific energies spread uniformly
    over eps0 +- G M R_b / r_t^2, all leaving the pericentre point along the local orbital direction). Each fragment
    is placed on its Kepler orbit about the white dwarf T_DEB later with REBOUND's orbital-element setter (bound and
    unbound orbits alike; the planet's pull on debris within a few au of the white dwarf is neglected), and returned
    in the frame co-rotating with the planet [au]. The moon's apocentre is on the planet's side; disruption
    happens t_fall after it leaves L1, when the planet has advanced by Omega t_fall.
    """
    import rebound
    GM = 4 * np.pi ** 2 * 0.548
    rng = np.random.default_rng(seed)
    eps0 = -GM / (2 * 0.5 * (a_p_l1(a_p) + q_t))
    deps = (G * M_wd * R_b / r_t ** 2) * (YR ** 2 / AU ** 2)          # cgs -> au^2 / yr^2
    eps = eps0 + deps * rng.uniform(-1, 1, n)
    Om = 2 * np.pi / np.sqrt(a_p ** 3 / (0.548 + M_PLANET))
    sim = rebound.Simulation()
    sim.G = 4 * np.pi ** 2
    sim.add(m=0.548)
    xy = np.empty((n, 2))
    ang = -Om * (t_fall + T_DEB)                       # rotate inertial -> frame co-rotating with the planet
    c, s = np.cos(ang), np.sin(ang)
    for k in range(n):
        a = -GM / (2 * eps[k])                         # < 0 for unbound fragments
        e = 1 - q_t / a                                # pericentre distance q_t in both cases
        M = np.sqrt(GM / abs(a) ** 3) * T_DEB
        sim.add(primary=sim.particles[0], m=0.0, a=a, e=e, omega=np.pi, M=M)
        p = sim.particles[-1]
        xy[k] = (c * p.x - s * p.y, s * p.x + c * p.y)
        sim.remove(index=1)
    bound = eps < 0
    a_b = -GM / (2 * eps[bound])
    return xy, {"f_bound": float(bound.mean()), "a_min": float(a_b.min()),
                "P_min": float(np.sqrt(a_b.min() ** 3 / 0.548)), "deps_over_eps0": float(deps / abs(eps0))}


def a_p_l1(a_p):
    mu = M_PLANET / (0.548 + M_PLANET)
    dphi = lambda x: (roche_phi(x + 1e-7, 0, mu) - roche_phi(x - 1e-7, 0, mu)) / 2e-7
    return brentq(dphi, 0.5, 0.999) * a_p


def wd_row(cx, dx, dax, fig):
    M_wd = 0.548 * MSUN                            # Klein et al. 2021
    m_b, rho_b = 4e23, 1.3                         # Doyle et al. 2021: parent-body mass and bulk density
    R_b = (3 * m_b / (4 * np.pi * rho_b)) ** (1 / 3)
    r_t = R_b * (M_wd / m_b) ** (1 / 3)            # tidal disruption radius
    a_p = A_P                                      # planet orbit [au]: Jupiter analogue widened by mass loss
    q_t = r_t / AU
    P_p = np.sqrt(a_p ** 3 / (0.548 + M_PLANET))   # yr

    # ---- (c) frame co-rotating with the planet (a = a_p, G(M+m) = 1, Omega = 1), white dwarf at the origin ----
    mu = M_PLANET / (0.548 + M_PLANET)
    phi = lambda x, y: roche_phi(x, y, mu)
    dphi = lambda x: (phi(x + 1e-7, 0) - phi(x - 1e-7, 0)) / 2e-7
    l1, l2, l3 = brentq(dphi, 0.5, 0.999), brentq(dphi, 1.001, 1.5), brentq(dphi, -1.5, -0.5)
    LPw = {"L$_1$": (l1, 0), "L$_2$": (l2, 0), "L$_3$": (l3, 0), "L$_4$": (0.5, np.sqrt(3) / 2),
           "L$_5$": (0.5, -np.sqrt(3) / 2)}
    S = a_p                                            # plot in au; geometry below in units of a_p
    XL, YL = (-1.3, 2.0), (-1.2, 1.2)
    xs, ys = np.linspace(*XL, 300), np.linspace(*YL, 220)
    SX, SY = np.meshgrid(xs, ys)
    h = 1e-6
    gx = -(phi(SX + h, SY) - phi(SX - h, SY)) / (2 * h)
    gy = -(phi(SX, SY + h) - phi(SX, SY - h)) / (2 * h)
    cx.streamplot(xs * S, ys * S, gx, gy, density=0.85, color="0.78", linewidth=0.3, arrowsize=0.35, zorder=0.5)
    X, Y = np.meshgrid(np.linspace(*XL, 1100), np.linspace(*YL, 800))
    P = phi(X, Y)
    near_p = np.hypot(X - 1, Y) < 0.2
    cx.contour(X * S, Y * S, np.where(near_p, P, np.nan), levels=[phi(l1, 0)], colors="0.2", linewidths=0.7,
               linestyles="solid", zorder=3)
    cx.contour(X * S, Y * S, np.where(~near_p & (np.hypot(X, Y) < 0.99), P, np.nan), levels=[phi(l1, 0)],
               colors="0.3", linewidths=0.6, linestyles="dashed", zorder=3)
    for name, (lx, ly) in LPw.items():
        cx.plot(lx * S, ly * S, "+", color="black", ms=5, mew=0.8, zorder=8)
        if name in ("L$_1$", "L$_2$"):
            continue
        cx.text((lx + 0.11) * S, ly * S, name, ha="center", va="center", **LAB)
    cx.annotate("L$_1$, L$_2$", xy=(l1 * S, 0), xytext=(0.88 * S, 0.3 * S), ha="center", arrowprops=ARR, **LAB)
    th = np.radians(np.linspace(28, 52, 20))
    cx.add_patch(FancyArrowPatch((S * np.cos(th[0]), S * np.sin(th[0])), (S * np.cos(th[-1]), S * np.sin(th[-1])),
                                 connectionstyle="arc3,rad=0.12", arrowstyle="-|>", mutation_scale=7, lw=0.8,
                                 color="0.15", zorder=8))
    cx.text(1.07 * S * np.cos(np.radians(40)), 1.07 * S * np.sin(np.radians(40)), r"$\Omega_{\rm orb}$", fontsize=6.5,
            ha="center", va="center", **{k: v for k, v in LAB.items() if k != "fontsize"})

    # the icy moon leaves through L1 on an orbit with pericentre r_t (Kepler about the white dwarf; time-stamped)
    r0 = l1 * a_p
    GM = 4 * np.pi ** 2 * 0.548                        # au^3 / yr^2
    Om = 2 * np.pi / P_p
    a_m = 0.5 * (r0 + q_t)
    e_m = 1 - q_t / a_m
    E = np.linspace(np.pi, 2 * np.pi, 3000)            # inbound leg, apocentre -> pericentre
    t_m = (E - e_m * np.sin(E) - np.pi) * np.sqrt(a_m ** 3 / GM)
    # apocentre on +x (planet side), prograde (counter-clockwise, like the planet): y > 0 on the inbound leg
    xi, yi = -a_m * (np.cos(E) - e_m), -a_m * np.sqrt(1 - e_m ** 2) * np.sin(E)
    t_fall = t_m[-1]
    rot = lambda x, y, t: (x * np.cos(-Om * t) - y * np.sin(-Om * t), x * np.sin(-Om * t) + y * np.cos(-Om * t))
    mx, my = rot(xi, yi, t_m)
    cx.plot(mx, my, color=C_DEBRIS, lw=0.9, ls=(0, (3, 1.6)), zorder=4)
    for frac in (0.35, 0.7):
        k = int(frac * len(E))
        cx.annotate("", xy=(mx[k + 40], my[k + 40]), xytext=(mx[k], my[k]), zorder=4,
                    arrowprops=dict(arrowstyle="-|>", color=C_DEBRIS, lw=0.8, mutation_scale=7))

    # debris: frozen-in energy spread at r_t, propagated with REBOUND (white dwarf + planet) for T_DEB
    xy_d, deb = debris_cloud(q_t, M_wd, R_b, r_t, a_p, t_fall)
    rho_d, tri_d = dtfe_2d(xy_d)
    cx.triplot(xy_d[:, 0], xy_d[:, 1], tri_d.simplices, color=C_DEBRIS, lw=0.06, alpha=0.35, zorder=4.5)
    o = np.argsort(rho_d)
    cx.scatter(xy_d[o, 0], xy_d[o, 1], c=rho_d[o], s=1.6, lw=0, cmap="RdPu",
               norm=LogNorm(np.percentile(rho_d, 3), np.percentile(rho_d, 99.5)), zorder=5, rasterized=True)
    # orbits of a few bound fragments (Kepler about the white dwarf), traced in the co-rotating frame:
    # out from pericentre (inertial angle pi) and back after one period
    for a_f in np.geomspace(deb["a_min"], 4 * deb["a_min"], 5):
        e_f = 1 - q_t / a_f
        Ef = np.linspace(0, 2 * np.pi, 2500)
        tf = (Ef - e_f * np.sin(Ef)) * np.sqrt(a_f ** 3 / GM)
        xf, yf = -a_f * (np.cos(Ef) - e_f), -a_f * np.sqrt(1 - e_f ** 2) * np.sin(Ef)
        rx, ry = rot(xf, yf, t_fall + tf)
        cx.plot(rx, ry, color=C_DEBRIS, lw=0.45, alpha=0.55, zorder=4.2)
        k = int(0.8 * len(Ef))
        cx.annotate("", xy=(rx[k + 20], ry[k + 20]), xytext=(rx[k], ry[k]), zorder=4.3,
                    arrowprops=dict(arrowstyle="-|>", color=C_DEBRIS, lw=0.5, alpha=0.8, mutation_scale=5))

    px, py = 1.0 * S, 0.0
    cx.add_patch(Circle((px, py), 0.04 * S, fc="#D8B98A", ec="0.3", lw=0.5, zorder=7))
    cx.add_patch(Circle((0, 0), 0.02 * S, color="black", zorder=7))
    zb = 0.12 * S
    cx.add_patch(Rectangle((px - zb, py - zb), 2 * zb, 2 * zb, fill=False, lw=0.7, ec="black", zorder=8))
    cx.annotate("giant planet\n+ rings + moons", xy=(px + 0.03 * S, py + 0.04 * S), xytext=(1.58 * S, 0.62 * S),
                ha="center", arrowprops=ARR, **LAB)
    k = int(0.55 * len(E))
    cx.annotate("icy moon leaves the Hill sphere,\nfalls to $r_t=0.84\\,R_\\odot$", xy=(mx[k], my[k]),
                xytext=(1.3 * S, -0.68 * S), ha="center", arrowprops=ARR, **LAB)
    kd = np.argsort(rho_d)[-int(0.3 * len(rho_d))]
    cx.annotate(f"debris {T_DEB:g} yr after disruption:\n{100 * deb['f_bound']:.0f}% bound (back after "
                f"$\\geq${deb['P_min']:.1f} yr)", xy=(xy_d[kd, 0], xy_d[kd, 1]), xytext=(-0.73 * S, -0.87 * S),
                ha="center", arrowprops=ARR, **LAB)
    cx.annotate("white dwarf", xy=(-0.01 * S, 0.015 * S), xytext=(-0.53 * S, 0.42 * S), ha="center", arrowprops=ARR, **LAB)
    cx.set_xlim(XL[0] * S, XL[1] * S); cx.set_ylim(YL[0] * S, YL[1] * S); cx.set_aspect("equal")
    cx.set_xticks([]); cx.set_yticks([])
    cx.annotate("", xy=(1.25 * S + 10.0, -1.1 * S), xytext=(1.25 * S, -1.1 * S),
                arrowprops=dict(arrowstyle="<->", lw=0.7, color="0.15"))
    cx.text(1.25 * S + 5.0, -1.09 * S, "10 au", fontsize=6.5, ha="center", va="bottom",
            bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.85))
    cx.text(0.015, 0.975, "(c) white dwarf: GALEX J2339$-$0424", transform=cx.transAxes, **TAG)
    P_0 = 2 * np.pi * np.sqrt(a_m ** 3 / GM)
    a0, e0 = a_m, e_m

    # (d) giant planet magnetosphere, meridional plane, units of R_p
    B0 = 4.3                                       # G, Jovian equatorial surface field (as in Arras et al. 2022)
    L = 6.0
    gx = np.linspace(-L, L, 700)
    gz = np.linspace(-L * 0.75, L * 0.75, 520)
    GX, GZ = np.meshgrid(gx, gz)
    rr2 = np.hypot(GX, GZ)
    sinlat = GZ / np.maximum(rr2, 1e-9)
    B = np.where(rr2 > 1.0, B0 / rr2 ** 3 * np.sqrt(1 + 3 * sinlat ** 2), np.nan)
    im = dx.imshow(B, extent=(-L, L, -0.75 * L, 0.75 * L), origin="lower", cmap="Greens", norm=LogNorm(0.02, 9), zorder=0)
    lam = np.linspace(-np.pi / 2, np.pi / 2, 400)
    for Lsh in (1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.5, 8.0):
        rr = Lsh * np.cos(lam) ** 2
        ok = rr >= 1.0
        for sgn in (1, -1):
            dx.plot(sgn * rr[ok] * np.cos(lam[ok]), rr[ok] * np.sin(lam[ok]), color="0.35", lw=0.35, zorder=1)
    ring_in, ring_out = 1.24, 2.27
    for sgn in (1, -1):
        dx.plot([sgn * ring_in, sgn * ring_out], [0, 0], color=C_RING, lw=3.2, solid_capstyle="butt", zorder=4)
    L_moon, r_moon = 5.0, 0.22                                  # icy moon on the L = 5 shell (size enlarged)
    dx.add_patch(Circle((L_moon, 0), r_moon, fc="#E8E2D6", ec="0.3", lw=0.5, zorder=5))
    dx.text(L_moon, -0.45, "icy\nmoon", fontsize=5.6, ha="center", va="top", zorder=6,
            bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.8))
    rng = np.random.default_rng(9)
    shells = list(rng.uniform(1.35, 5.6, 46)) + [4.86, 4.95, 5.05, 5.14]
    sides = list(rng.choice([-1, 1], 46)) + [1, 1, 1, 1]
    for Lsh, sgn in zip(shells, sides):
        a_eq = np.radians(rng.uniform(25, 85))                 # equatorial pitch angle
        lam_grid = np.linspace(0, np.radians(80), 4000)
        fm = np.cos(lam_grid) ** 6 / np.sqrt(1 + 3 * np.sin(lam_grid) ** 2) - np.sin(a_eq) ** 2
        lam_m = lam_grid[np.argmax(fm <= 0)] if np.any(fm <= 0) else lam_grid[-1]
        ll = np.linspace(-lam_m, lam_m, 300)
        rr = Lsh * np.cos(ll) ** 2
        xs, zs = sgn * rr * np.cos(ll), rr * np.sin(ll)
        if ring_in <= Lsh <= ring_out or (sgn > 0 and abs(Lsh - L_moon) < r_moon):
            half = ll >= 0                                      # from a mirror point down to the ring
            dx.plot(xs[half], zs[half], color=C_HIT, lw=0.9, zorder=3)
        else:
            dx.plot(xs, zs, color=C_PROTON, lw=0.7, alpha=0.8, zorder=2)
    dx.add_patch(Circle((0, 0), 1.0, fc="#D8B98A", ec="0.3", lw=0.5, zorder=5))
    dx.set_xlim(-L, L); dx.set_ylim(-0.75 * L, 0.75 * L); dx.set_aspect("equal")
    dx.set_xlabel(r"$x\ [R_p]$", labelpad=1); dx.set_ylabel(r"$z\ [R_p]$", labelpad=1)
    dx.text(0.03, 0.97, "(d)", transform=dx.transAxes, ha="left", va="top", fontsize=7.5,
            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85))
    cb = fig.colorbar(im, cax=dax, ticks=[0.03, 0.1, 0.3, 1, 3])
    cb.ax.set_yticklabels(["0.03", "0.1", "0.3", "1", "3"]); cb.ax.minorticks_off()
    cb.set_label(r"magnetic field $|B|$ [G]", fontsize=6.5); cb.ax.tick_params(labelsize=6)
    for xa, ya in ((px + zb, py + zb), (px + zb, py - zb)):
        fig.add_artist(ConnectionPatch(xyA=(xa, ya), coordsA=cx.transData, xyB=(0.0, 1.0 if ya > py else 0.0),
                                       coordsB=dx.transAxes, color="0.3", lw=0.5, zorder=10))
    return {"R_b_km": R_b / 1e5, "r_t_Rsun": r_t / RSUN, "a_p_au": a_p, "r_L1_au": r0, "Hill_au": a_p - r0,
            "a0_au": a0, "e0": e0, "P_planet_yr": P_p, "infall_time_yr": P_0 / 2, **deb}


if __name__ == "__main__":
    style()
    fig = plt.figure(figsize=fullpage_figsize(0.86))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.6, 1.0], height_ratios=[1, 1], wspace=0.2, hspace=0.1,
                          left=0.02, right=0.925, bottom=0.085, top=0.995)
    ax, bx = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    cx, dx = fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])
    cax = make_axes_locatable(bx).append_axes("right", size="4%", pad=0.06)
    dax = make_axes_locatable(dx).append_axes("right", size="4%", pad=0.06)
    top = bh_row(ax, bx, cax, fig)
    bot = wd_row(cx, dx, dax, fig)
    h = [Line2D([], [], color=C_FIELD, lw=0.6), Line2D([], [], color=C_ESC, lw=0.9),
         Line2D([], [], color=C_HIT, lw=1.2), Line2D([], [], color="0.2", lw=0.7),
         Line2D([], [], color="0.3", lw=0.6, ls="--"), Line2D([], [], color="0.4", lw=0.9, ls=":"),
         Line2D([], [], color=C_DEBRIS, lw=0.8, ls="-."), Line2D([], [], color=C_DEBRIS, lw=0.9, ls=(0, (3, 1.6))),
         Line2D([], [], color=C_RING, lw=3), Line2D([], [], color=C_PROTON, lw=0.8),
         Line2D([], [], color="0.35", lw=0.5)]
    l = ["(a,b,c) gravitational field lines", "(a,b) escaping ions",
         "(a) ions striking the companion; (d) protons striking ring or moon",
         "(a) companion's Roche lobe; (c) planet's Hill sphere",
         r"(a,c) Roche lobe of the accretor; (b) ISCO, $3\,r_s$", r"(b) launch sphere, $10\,r_s$",
         "(b) infalling gas reaches GALEX J2339 Be/O", "(c) icy moon's path; debris orbits (thin)",
         "(d) ring", "(d) trapped protons", "(d) magnetic field lines"]
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.0),
               columnspacing=1.2, handletextpad=0.5, fontsize=5.9)
    fig.savefig(FIG, dpi=300)
    print(top); print(bot)
