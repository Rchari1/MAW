"""
Independent re-run of the SERPENS Monte Carlo numbers quoted in the Letter, with fresh seeds:
  * escape fraction at r0 = 10 r_s with Newtonian gravity and with the REBOUNDx 1PN force (3000 ions each)
  * particle-by-particle agreement of the Newtonian integration with the analytic classification.

    PYTHONPATH=. .venv/bin/python -u scripts/repro_mc.py > output/spallation/repro_mc.log
"""
import json
import time

import numpy as np

from src import bh_spallation as bs
from src.bh_spallation import SpallationConfig, run_spallation, classify_central, ESCAPED


def main():
    out = {}
    for gr in (False, True):
        cfg = SpallationConfig(r0=10.0, gr=gr, n_particles=3000, batch_size=200, seed=101)
        t0 = time.time()
        res = run_spallation(cfg)
        o = np.asarray(res.outcome)
        f = float(np.mean(o == ESCAPED))
        rec = {"n": int(o.size), "escaped": int(np.sum(o == ESCAPED)), "f_esc": f,
               "f_esc_err": float(np.sqrt(np.sum(o == ESCAPED)) / o.size), "runtime_s": time.time() - t0}
        if not gr:
            # Same initial conditions, analytic classification (Newtonian metric) for comparison.
            pos, vel = bs._launch(cfg, np.random.default_rng(cfg.seed))
            ana = classify_central(pos, vel, "newtonian")
            rec["agreement_with_analytic"] = float(np.mean(ana == o))
            rec["f_esc_analytic_same_ions"] = float(np.mean(ana == ESCAPED))
        out["1PN" if gr else "newtonian"] = rec
        print(("1PN" if gr else "newtonian"), rec, flush=True)
    json.dump(out, open("output/spallation/repro_mc.json", "w"), indent=1)


if __name__ == "__main__":
    main()
