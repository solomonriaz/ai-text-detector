"""Put the shares together and run newer.py's test."""
import numpy as np, newer
n = len(newer.held_out())
for part in ("electra", "roberta"):
    s = np.full(n, np.nan)
    for k in range(4): s[k::4] = np.load(f"{part}-{k}.npy")
    assert not np.isnan(s).any()
    np.save(newer.MODELS / f"{part}_scores.npy", s)
newer.test()
