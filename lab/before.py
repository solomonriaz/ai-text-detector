"""newer.py's `score before` in three shares, in case the single job runs out of time."""
import sys, numpy as np, newer
n = int(sys.argv[1]); d = newer.held_out(); print(len(d), flush=True)
some = d.iloc[n::3]
s = newer.score_before(some.raw.fillna(some.text))
np.save(f"before{n}.npy", s); print("done", len(s))
