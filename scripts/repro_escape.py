"""
Regenerate the escape-fraction data behind Fig. 2 of the Letter with independent seeds per radius:
  * analytic classification (exact Schwarzschild and Newtonian) of 50 000 launches per radius;
  * SERPENS Monte Carlo integrations of 12 000 ions per radius (Newtonian at all radii; REBOUNDx 1PN
    at r0 >= 10 r_s, where it converges).
Writes the results into output/spallation/summary.json ("outcomes") and redraws the figure.

    PYTHONPATH=. .venv/bin/python -u scripts/repro_escape.py
"""
import json
import warnings

import numpy as np

from src import bh_spallation as bs
from src.bh_spallation import SpallationConfig, run_spallation, classify_central, ESCAPED

warnings.filterwarnings("ignore")
OUT = "output/spallation/summary.json"
R0S = (4, 5, 6, 8, 10, 15, 20, 30, 50)
MC_NEWT = (4, 6, 10, 20, 50)
MC_1PN = (10, 20, 50)
N_ANA, N_MC = 50000, 12000


def main():
    summ = json.load(open(OUT))
    outcomes = []
    for i, r0 in enumerate(R0S):
        cfg = SpallationConfig(r0=float(r0), n_particles=N_ANA, seed=1000 + i)
        pos, vel = bs._launch(cfg, np.random.default_rng(cfg.seed))
        rec = {"r0": r0}
        for metric in ("schwarzschild", "newtonian"):
            o = classify_central(pos, vel, metric)
            rec[metric] = {"plunge": float(np.mean(o == bs.PLUNGE)), "retained": float(np.mean(o == bs.RETAINED)),
                           "escaped": float(np.mean(o == ESCAPED))}
        e = classify_central(pos, vel, "schwarzschild") == ESCAPED
        s_lat = vel[e, 2] / np.linalg.norm(vel[e], axis=1)
        rec["g_equatorial"] = float(np.mean(np.abs(s_lat) < 0.3) / 0.3)
        rec["n_analytic"] = N_ANA
        for gr, keys in ((False, MC_NEWT), (True, MC_1PN)):
            if r0 not in keys:
                continue
            mc = SpallationConfig(r0=float(r0), gr=gr, n_particles=N_MC, batch_size=200, seed=2000 + 10 * i + gr)
            o = np.asarray(run_spallation(mc, verbose=False).outcome)
            k = int(np.sum(o == ESCAPED))
            tag = "mc_1pn" if gr else "mc_newtonian"
            rec[tag] = {"plunge": float(np.mean(o == bs.PLUNGE)), "retained": float(np.mean(o == bs.RETAINED)),
                        "escaped": k / o.size}
            rec[tag + "_esc_err"] = float(np.sqrt(k) / o.size)
            rec[tag + "_n"] = int(o.size)
        print(r0, {k: (v["escaped"] if isinstance(v, dict) else v) for k, v in rec.items() if k != "r0"}, flush=True)
        outcomes.append(rec)
    summ["outcomes"] = outcomes
    json.dump(summ, open(OUT, "w"), indent=1)
    from scripts.paper_figures import style, fig_escape
    style()
    fig_escape(0.56)


if __name__ == "__main__":
    main()
