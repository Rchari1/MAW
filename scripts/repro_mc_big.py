import json, numpy as np, warnings
from src.bh_spallation import SpallationConfig, run_spallation, ESCAPED
warnings.filterwarnings("ignore")
if __name__ == "__main__":
    out = {}
    for r0 in (10.0, 20.0, 50.0):
        for gr in (True, False):
            cfg = SpallationConfig(r0=r0, gr=gr, n_particles=12000, batch_size=200, seed=202)
            o = np.asarray(run_spallation(cfg, verbose=False).outcome)
            k = int(np.sum(o == ESCAPED))
            out[f"{'1PN' if gr else 'newt'}_{r0:.0f}"] = (k, o.size, 100 * k / o.size, 100 * np.sqrt(k) / o.size)
            print(f"{'1PN' if gr else 'newt'} r0={r0}: {k}/{o.size} = {100*k/o.size:.2f} +/- {100*np.sqrt(k)/o.size:.2f} %", flush=True)
    json.dump(out, open("output/spallation/repro_mc_big.json", "w"), indent=1)
