"""newer.py's `score PART` in shares, in case a single job runs out of time."""
import sys, numpy as np, newer
from src.neural import Neural
part, n, of = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
some = newer.held_out().iloc[n::of]; s = Neural("cpu", newer.MODELS / part).score(list(some.text))
np.save(f"{part}-{n}.npy", s); print("done", len(s))
