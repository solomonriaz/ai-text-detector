import sys, time, numpy as np, scipy.sparse as sp
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
from sklearn.linear_model import SGDClassifier, LogisticRegression
sys.path.insert(0, "lab"); from common import *
hold = sys.argv[1]; tr, ev, t = load(hold); rng = np.random.default_rng(0)
idx = rng.choice(len(tr), 120000, p=weights(tr)); 
def crop(x):
    if len(x) < 900: return x
    i = rng.integers(0, len(x) - 700); j = x.find(". ", i); i = j + 2 if 0 < j - i < 400 else i
    return x[i:i + rng.integers(500, 3000)]
T = [crop(tr.text[i]) for i in idx]; y = tr.label.values[idx]
W = HashingVectorizer(ngram_range=(1, 3), n_features=2**21, alternate_sign=False, norm=None, token_pattern=r"(?u)\b\w+\b|[^\w\s]"); C = HashingVectorizer(analyzer="char_wb", ngram_range=(3, 5), n_features=2**21, alternate_sign=False, norm=None)
def X(T, fit=False):
    out = []
    for i, v in enumerate((W, C)):
        a = v.transform(T); a.data = 1 + np.log(a.data)
        if fit: tf[i].fit(a)
        out.append(tf[i].transform(a))
    return sp.hstack(out).tocsr()
tf = [TfidfTransformer(), TfidfTransformer()]; t0 = time.time(); A = X(T, True); print(A.shape, A.nnz, time.time() - t0, flush=True)
E = X(list(ev.text))
for a in (1e-6, 3e-6):
    m = SGDClassifier(loss="log_loss", alpha=a, max_iter=30, tol=1e-4, average=True).fit(A, y)
    summary(ev, m.decision_function(E), f"linear a={a} {hold} {time.time()-t0:.0f}s")
