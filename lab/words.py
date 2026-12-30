import sys, time, numpy as np
sys.path[:0] = ["lab", "."]; from common import *; from src.detector import fit_tfidf
hold, n, lo, hi = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]); tr, ev, t = load(hold); rng = np.random.default_rng(0); t0 = time.time()
def crop(x):
    if len(x) < lo + 200: return x
    i = rng.integers(0, len(x) - lo); j = x.find(". ", i); i = j + 2 if 0 < j - i < 400 else i
    return x[i:i + rng.integers(lo, hi)]
idx = rng.choice(len(tr), n, p=weights(tr)); X = [crop(tr.text.values[i]) for i in idx]; y = tr.label.values[idx]; del tr
f = fit_tfidf(X, y); summary(ev, f(list(ev.text)), f"fit_tfidf n={n} {lo}-{hi} {hold} {time.time()-t0:.0f}s")
