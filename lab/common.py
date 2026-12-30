import json, re, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

HUMAN = {"paired": .24, "continued": .16, "web": .28, "news": .08, "reddit_stories": .10, "ghostbuster": .14}
HUMAN_X = {"hard": .05, "rest": .07, "hc3": .06}
AI_X = {"hc3": .04, "hc3_para": .06}
AI = {"paired": .24, "continued": .24, "chat": .20, "stories": .16, "ghostbuster": .16}

def load(hold, extra=False, cap=300):
    p = pd.read_parquet("pool/pool.parquet"); t = pd.read_parquet("pool/tests.parquet")
    if extra:
        import zlib
        page = lambda f, src: pd.read_parquet(f).assign(src=src, label=0, dom="web", gen="human").assign(doc=lambda d: d.url, fold=lambda d: d.url.map(lambda u: zlib.crc32(u.encode()) % 100))
        p = pd.concat([p, pd.read_parquet("pool/hc3_train.parquet"), page("pool/hard.parquet", "hard"), page("pool/rest.parquet", "rest")])[list(p.columns)].reset_index(drop=True)
        t = pd.concat([t, pd.read_parquet("pool/hc3_tests.parquet")]).reset_index(drop=True)
    p["part"] = np.where(p.fold < 92, "train", np.where(p.fold < 96, "val", "dev"))
    if hold == "ood":  # an AI family and two kinds of writing the model never sees
        out = p.gen.str.contains("claude") | p.dom.isin(["blog", "news", "personal-blog", "website"])
        p.loc[out & (p.part == "train"), "part"] = "drop"
        p.loc[out & p.part.isin(["val", "dev"]), "part"] = "ood"
    keep = p[p.part == "train"]
    ev = [g.sample(min(len(g), cap), random_state=1) for _, g in p[p.part.isin(["val", "dev", "ood"])].groupby(["part", "src", "label"])]
    return keep.reset_index(drop=True), pd.concat(ev).reset_index(drop=True), t

def weights(df):
    w = np.zeros(len(df))
    for y, mix in ((0, HUMAN | HUMAN_X), (1, AI | AI_X)):
        for s, share in mix.items():
            m = ((df.label == y) & (df.src == s)).values
            if m.any(): w[m] = share / m.sum()
        m = (df.label == y).values; w[m] /= w[m].sum()
    return w / w.sum()

def summary(ev, s, name):
    """Threshold at 1% of each validation source's humans pooled, applied to dev and ood."""
    ev = ev.assign(s=s); out = {}
    h = np.sort(ev[(ev.part == "val") & (ev.label == 0)].s); 
    for fpr in (.01, .003):
        thr = h[int(np.ceil((1 - fpr) * len(h))) - 1]; r = {}
        for part in ("dev", "ood"):
            e = ev[ev.part == part]
            if len(e): 
                for (y, src), g in e.groupby(["label", "src"]): r[f"{part}/{'ai' if y else 'human'}/{src}"] = round(float((g.s > thr).mean()), 3)
                r[f"{part}/auc"] = round(roc_auc_score(e.label, e.s), 4)
                hh = np.sort(e[e.label == 0].s); r[f"{part}/ai_at_own_1pct"] = round(float((e[e.label == 1].s > hh[int(np.ceil(.99 * len(hh))) - 1]).mean()), 3)
        out[fpr] = r
    print("RESULT", name, json.dumps(out)); return out
