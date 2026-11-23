"""Count REBOUNDx gr.c non-convergence warnings for 1PN runs at several launch radii (400 ions each)."""
import sys
from src.bh_spallation import SpallationConfig, run_spallation
if __name__ == "__main__":
    r0 = float(sys.argv[1])
    run_spallation(SpallationConfig(r0=r0, gr=True, n_particles=400, batch_size=100, seed=5), verbose=False)
