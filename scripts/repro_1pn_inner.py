import time, warnings, numpy as np
from src.bh_spallation import SpallationConfig, run_spallation, ESCAPED
if __name__ == "__main__":
    for r0 in (6.0, 8.0):
        t = time.time()
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            res = run_spallation(SpallationConfig(r0=r0, gr=True, n_particles=400, batch_size=100, seed=5), verbose=False)
        o = np.asarray(res.outcome)
        msgs = sorted({str(x.message)[:90] for x in w})
        print(f"r0={r0}: escaped {np.mean(o==ESCAPED)*100:.1f}% in {time.time()-t:.0f}s; warnings: {msgs}", flush=True)
