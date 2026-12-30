"""Find human web pages that look like AI to a first model, and see whether training on them helps."""
import sys, time, pathlib, numpy as np, pandas as pd, scipy.sparse as sp
from concurrent.futures import ThreadPoolExecutor
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
from sklearn.linear_model import SGDClassifier
sys.path[:0] = ["lab", "."]; from common import *; from data import norm, shingles
hold = sys.argv[1]; tr, ev, t = load(hold); rng = np.random.default_rng(0); t0 = time.time()
def crop(x):
    if len(x) < 900: return x
    i = rng.integers(0, len(x) - 700); j = x.find(". ", i); i = j + 2 if 0 < j - i < 400 else i
    return x[i:i + rng.integers(500, 3000)]
W = HashingVectorizer(ngram_range=(1, 3), n_features=2**21, alternate_sign=False, norm=None, token_pattern=r"(?u)\b\w+\b|[^\w\s]"); C = HashingVectorizer(analyzer="char_wb", ngram_range=(3, 5), n_features=2**21, alternate_sign=False, norm=None)
class Lin:
    def raw(s, T):
        from joblib import Parallel, delayed
        def one(v, part): a = v.transform(part); a.data = 1 + np.log(a.data); return a.astype(np.float32)
        ch = np.array_split(np.arange(len(T)), 16); r = Parallel(4)(delayed(one)(v, [T[i] for i in c]) for v in (W, C) for c in ch)
        return [sp.vstack(r[:16]), sp.vstack(r[16:])]
    def fit(s, T, y, alpha=1e-6):
        R = s.raw(T); s.tf = [TfidfTransformer().fit(a) for a in R]; X = sp.hstack([f.transform(a) for f, a in zip(s.tf, R)]).tocsr()
        s.m = SGDClassifier(loss="log_loss", alpha=alpha, max_iter=40, tol=1e-4, average=True).fit(X, y); return s
    def __call__(s, T):
        T = list(T); return np.concatenate([s.m.decision_function(sp.hstack([f.transform(a) for f, a in zip(s.tf, s.raw(T[i:i + 8000]))]).tocsr()) for i in range(0, len(T), 8000)])
def free(*a):
    import gc; gc.collect()
def sample(tr, w, n): idx = rng.choice(len(tr), n, p=w); return [crop(tr.text.values[i]) for i in idx], tr.label.values[idx]
E = list(ev.text)
T, y = sample(tr, weights(tr), 120000); m0 = Lin().fit(T, y); summary(ev, m0(E), f"base {hold} {time.time()-t0:.0f}s")
T, y = sample(tr, weights(tr), 240000); m1 = Lin().fit(T, y); summary(ev, m1(E), f"twice the samples {hold} {time.time()-t0:.0f}s")
f = pathlib.Path("pool/web2.parquet")
if not f.exists():
    from datasets import load_dataset
    def dump(d):
        out = []
        for r in load_dataset("HuggingFaceFW/fineweb", d, split="train", streaming=True):
            if r["language_score"] > .9 and 800 < len(r["text"]) < 30000: out.append((r["text"], r["url"]))
            if len(out) >= 30000: break
        return out
    with ThreadPoolExecutor(4) as ex: rows = [x for l in ex.map(dump, ["CC-MAIN-2013-48", "CC-MAIN-2016-07", "CC-MAIN-2018-30", "CC-MAIN-2020-16", "CC-MAIN-2021-21"]) for x in l]
    web = pd.DataFrame(rows, columns=["text", "url"]); web["text"] = web.text.map(norm); web.to_parquet(f)
web = pd.read_parquet(f); web['text'] = web.text.str[:6000]; print("web pages", len(web), time.time() - t0, flush=True)
s = m1([x[:3000] for x in web.text]); h = np.sort(ev.assign(s=m1(E)).query("part=='val' and label==0").s); thr = h[int(.99 * len(h))]
print("RATE of web pages over the 1% threshold", (s > thr).mean()); 
o = np.argsort(-s)[:6000]; hard = web.iloc[o].copy(); hard["s"] = s[o]
banned = set().union(*map(shingles, t.text)); hard = hard[[len((q := shingles(x)) & banned) / max(1, len(q)) < .02 for x in hard.text]]
hard.to_parquet("pool/hard.parquet"); print("hard pages kept", len(hard)); print(hard.head(12)[["s", "url"]].to_string()); print([x[:200] for x in hard.text[:4]])
rest = web.iloc[np.argsort(-s)[6000:]].sample(30000, random_state=1).copy(); rest.to_parquet('pool/rest.parquet'); del web, m0; import gc; gc.collect(); T, y = T[:130000], y[:130000]
m = Lin().fit(T, y); summary(ev, m(E), f'before hard pages {hold}'); q = m(E); h = np.sort(ev.assign(s=q).query("part=='val' and label==0").s); hard['s'] = m([x[:3000] for x in hard.text]); thr = h[int(.99 * len(h))]
keep = np.arange(len(hard)) % 5 != 0  # one in five hard pages is held back to check on
for share in (.1, .25):
    k = int(120000 * share); Th = [crop(x) for x in hard.text[keep].sample(k, replace=True, random_state=2)]; Tr = [crop(x) for x in rest.text.sample(k // 2, random_state=3)]
    m = Lin().fit(T + Th + Tr, np.r_[y, np.zeros(len(Th) + len(Tr))]); q = m(E); summary(ev, q, f"hard share={share} {hold} {time.time()-t0:.0f}s")
    h = np.sort(ev.assign(s=q).query("part=='val' and label==0").s); thr2 = h[int(.99 * len(h))]
    print("RATE held-back hard pages over threshold", (m([x[:3000] for x in hard.text[~keep]]) > thr2).mean(), "before", (hard.s[~keep] > thr).mean())
