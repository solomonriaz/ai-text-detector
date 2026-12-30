import sys, time, numpy as np, scipy.sparse as sp
from joblib import Parallel, delayed
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
from sklearn.linear_model import SGDClassifier
sys.path[:0] = ["lab", "."]; from common import *
hold, n, wn, bits, alpha = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5]); lo, hi = 500, 3000
tr, ev, t = load(hold); rng = np.random.default_rng(0); t0 = time.time(); w = weights(tr); text, lab = tr.text.values, tr.label.values
def crop(x):
    if len(x) < lo + 200: return x
    i = rng.integers(0, len(x) - lo); j = x.find(". ", i); i = j + 2 if 0 < j - i < 400 else i
    return x[i:i + rng.integers(lo, hi)]
V = (HashingVectorizer(ngram_range=(1, wn), n_features=2**bits, alternate_sign=False, norm=None, token_pattern=r"(?u)\b\w+\b|[^\w\s]", dtype=np.float32), HashingVectorizer(analyzer="char_wb", ngram_range=(3, 5), n_features=2**bits, alternate_sign=False, norm=None, dtype=np.float32))
def raw(T):
    def one(v, part): a = v.transform(part); a.data = 1 + np.log(a.data); return a
    ch = np.array_split(np.arange(len(T)), 8); r = Parallel(4)(delayed(one)(v, [T[i] for i in c]) for v in V for c in ch); return sp.vstack(r[:8]), sp.vstack(r[8:])
def draw(k): ix = rng.choice(len(text), k, p=w); return [crop(text[i]) for i in ix], lab[ix]
T, y = draw(40000); R = raw(T); tf = [TfidfTransformer().fit(a) for a in R]; X = lambda R: sp.hstack([f.transform(a) for f, a in zip(tf, R)]).tocsr()
m = SGDClassifier(loss="log_loss", alpha=alpha, average=True); m.partial_fit(X(R), y, classes=[0, 1]); seen = 40000; E = X(raw(list(ev.text)))
while seen < n:
    T, y = draw(20000); m.partial_fit(X(raw(T)), y); seen += 20000
    if seen % 1000000 == 0 or seen >= n: summary(ev, m.decision_function(E), f"stream n={seen} words1-{wn} 2^{bits} a={alpha} {hold} {time.time()-t0:.0f}s")
