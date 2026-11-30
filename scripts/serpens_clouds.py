"""
SERPENS particle clouds for the Letter's figures, with densities from the SERPENS Delaunay
Tessellation Field Estimator (src/DTFE.py), as in SERPENS' own planar plots (density scatter +
triplot of the tessellation).

  ion_cloud(gr)   ions evaporated from the hot flow at r0 (SERPENS thermal mode, src.bh_spallation._launch),
                  integrated with REBOUND/IAS15 around a black hole whose collision radius is the ISCO,
                  with or without the REBOUNDx 1PN force (same set-up as src.bh_spallation._run_batch).
  stream_cloud()  ballistic gas leaving the L1 point of A0620-00 (restricted three-body problem in REBOUND),
                  removed when it reaches the outer disk or falls back into the donor's Roche lobe.

Each particle is followed for a time T and sampled at uniformly spaced output times; every
(particle, output time) pair is one equal-weight sample, which is the cloud produced by launching at
a constant rate for a time T (the SERPENS weighted Monte Carlo picture). Results are cached in
output/spallation/.
"""
import os
import warnings

import numpy as np
import rebound
import reboundx

from src import bh_spallation as bs
from src.bh_spallation import SpallationConfig
from src.DTFE import DTFE

warnings.filterwarnings("ignore")
CACHE = "output/spallation"


def ion_cloud(gr=False, n=2000, r0=10.0, T=300.0, dt=1.0, seed=7, n_keep=6000, sample_seed=4, rotation=None):
    """
    Returns (xyz, vxyz) samples [r_s, c] and fate per launched ion (0 crossed the ISCO, 1 unbound
    at T, 2 bound at T), for ions launched at a constant rate over T [r_s/c].
    """
    rot_tag = "" if rotation is None else f"_rot{rotation:g}"
    tag = f"{CACHE}/ioncloud_{'1pn' if gr else 'newt'}_n{n}_r{r0:g}_T{T:g}_s{seed}{rot_tag}.npz"
    if os.path.exists(tag):
        d = np.load(tag)
        xyz, vxyz, fate = d["xyz"], d["vxyz"], d["fate"]
    else:
        cfg = SpallationConfig(r0=r0, n_particles=n, seed=seed)
        rot0 = bs.ROTATION
        if rotation is not None:
            bs.ROTATION = rotation                        # Omega / Omega_K of the launching flow
        try:
            pos, vel = bs._launch(cfg, np.random.default_rng(seed))
        finally:
            bs.ROTATION = rot0
        times = np.arange(dt, T + 0.5 * dt, dt)
        xyz = np.full((n, len(times), 3), np.nan)
        vxyz = np.full((n, len(times), 3), np.nan)
        fate = np.zeros(n, int)
        for start in range(0, n, 250):
            sim = rebound.Simulation()
            sim.G = 0.5                                   # GM = c^2 r_s / 2, c = r_s = 1
            sim.integrator = "ias15"
            sim.ri_ias15.min_dt = 1e-3                    # as in src.bh_spallation._run_batch
            sim.collision = "line"
            sim.collision_resolve = "merge"
            sim.add(m=1.0, r=3.0)                         # collision radius = ISCO
            sim.N_active = 1
            ids = range(start, min(start + 250, n))
            for i in ids:
                sim.add(x=pos[i, 0], y=pos[i, 1], z=pos[i, 2], vx=vel[i, 0], vy=vel[i, 1], vz=vel[i, 2],
                        hash=i + 1)
            if gr:
                rebx = reboundx.Extras(sim)
                f = rebx.load_force("gr")
                rebx.add_force(f)
                f.params["c"] = 1.0
                sim.particles[0].params["gr_source"] = 1
            for k, t in enumerate(times):
                sim.integrate(t, exact_finish_time=1)
                for p in sim.particles[1:]:
                    xyz[p.hash.value - 1, k] = p.xyz
                    vxyz[p.hash.value - 1, k] = p.vxyz
            for p in sim.particles[1:]:
                i = p.hash.value - 1
                r = np.linalg.norm(p.xyz)
                v2 = p.vx ** 2 + p.vy ** 2 + p.vz ** 2
                fate[i] = 1 if 0.5 * v2 - 0.5 / r > 0 else 2
            print(f"  ion cloud ({'1PN' if gr else 'Newtonian'}): {min(start + 250, n)}/{n}", flush=True)
        os.makedirs(CACHE, exist_ok=True)
        np.savez_compressed(tag, xyz=xyz, vxyz=vxyz, fate=fate)
    ok = np.isfinite(xyz[..., 0])
    pts, vel = xyz[ok], vxyz[ok]
    rng = np.random.default_rng(sample_seed)
    keep = rng.choice(len(pts), size=min(n_keep, len(pts)), replace=False) if n_keep else np.arange(len(pts))
    return pts[keep], vel[keep], fate


def stream_cloud(mu, x_l1, phi_l1, roche_potential, r_disk, n=1500, T=2.0, dt=0.004, c_s=0.009,
                 seed=21, n_keep=8000, sample_seed=5):
    """
    Gas overflowing the donor's Roche lobe at L1, in the frame co-rotating with the binary
    (a = 1, G(M1+M2) = 1, Omega = 1, black hole at the origin, donor at (1, 0)).
    Launched at L1 with an isothermal sound speed c_s (units of a Omega) as mean speed toward the black
    hole and as dispersion, from a nozzle of width c_s / Omega. Returns rotating-frame samples (x, y).
    """
    tag = f"{CACHE}/streamcloud_mu{mu:.4f}_n{n}_T{T:g}_s{seed}.npz"
    if os.path.exists(tag):
        d = np.load(tag)
        return _subsample(d["xy"], n_keep, sample_seed)
    rng = np.random.default_rng(seed)
    sim = rebound.Simulation()
    sim.G = 1.0
    sim.integrator = "ias15"
    sim.add(m=1 - mu, hash="bh")
    sim.add(m=mu, a=1.0, e=0.0, hash="donor")
    sim.N_active = 2
    sim.move_to_com()
    # Rotating frame at t = 0 coincides with the inertial frame (donor on +x, black hole at origin
    # shifted by the centre of mass). Positions relative to the CM: r_cm = r_rot - (mu, 0).
    p_rot = np.column_stack([np.full(n, x_l1), rng.normal(0, c_s, n), rng.normal(0, c_s, n)])
    v_rot = rng.normal(0, c_s, (n, 3))
    v_rot[:, 0] -= c_s
    for i in range(n):
        rx, ry, rz = p_rot[i, 0] - mu, p_rot[i, 1], p_rot[i, 2]
        vx, vy, vz = v_rot[i, 0] - ry, v_rot[i, 1] + rx, v_rot[i, 2]       # v_inertial = v_rot + Omega x r
        sim.add(x=rx, y=ry, z=rz, vx=vx, vy=vy, vz=vz, hash=i + 1)
    times = np.arange(dt, T + 0.5 * dt, dt)
    xy = []
    for t in times:
        sim.integrate(t, exact_finish_time=1)
        bh, donor = sim.particles["bh"], sim.particles["donor"]
        ang = np.arctan2(donor.y - bh.y, donor.x - bh.x)
        c, s = np.cos(-ang), np.sin(-ang)
        remove = []
        for j in range(2, sim.N):
            p = sim.particles[j]
            dx, dy = p.x - bh.x, p.y - bh.y
            x, y = c * dx - s * dy, s * dx + c * dy
            if np.hypot(x, y) < r_disk or (x > x_l1 and roche_potential(x, y) < phi_l1):
                remove.append(j)
                continue
            xy.append((x, y))
        for j in reversed(remove):
            sim.remove(index=j)
        if sim.N <= 2:
            break
    xy = np.array(xy)
    os.makedirs(CACHE, exist_ok=True)
    np.savez_compressed(tag, xy=xy)
    return _subsample(xy, n_keep, sample_seed)


def _subsample(a, n_keep, seed):
    rng = np.random.default_rng(seed)
    return a[rng.choice(len(a), size=min(n_keep, len(a)), replace=False)]


def dtfe_2d(xy, v=None):
    """Projected (column) density at each sample from the SERPENS DTFE, equal weights; and the tessellation."""
    v = np.zeros_like(xy) if v is None else v
    est = DTFE(xy, v, 1.0)
    return est.rho / len(xy), est.delaunay
