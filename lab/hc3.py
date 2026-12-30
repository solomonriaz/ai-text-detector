"""The original HC3 split of experiment.py: its training answers join the pool, its test answers become a test."""
import json, pathlib, sys, numpy as np, pandas as pd
sys.path[:0] = [".", "lab"]; import experiment as e; from data import norm
rows = [json.loads(l) for l in open("data/hc3_all.jsonl")]; order = np.random.default_rng(e.SEED).permutation(len(rows))
def take(n, start):
    H, A, i = [], [], start
    while (len(H) < n or len(A) < n) and i < len(order):
        r = rows[order[i]]; i += 1
        h = [a for a in r["human_answers"] if e.MIN_CHARS <= len(a)]; c = [a for a in r["chatgpt_answers"] if e.MIN_CHARS <= len(a)]
        if h and c:
            if len(H) < n: H.append(h[0][:e.MAX_CHARS])
            if len(A) < n: A.append(c[0][:e.MAX_CHARS])
    return H, A, i
trh, tra, p = take(e.N_TRAIN, 0); vah, vaa, p = take(e.N_VAL, p); teh, tea, p = take(e.N_TEST, p)
para = {k: json.load(open(next(pathlib.Path("hc3cache").rglob(f"{k}.json")))) for k in ("test_ai_paraphrased", "train_ai_paraphrased")}
R = [("hc3", norm(t), y, "qa", g, f"hc3/{i}") for y, g, T in ((0, "human", trh), (1, "gpt-3.5", tra)) for i, t in enumerate(T)] + [("hc3_para", norm(t), 1, "qa", "gpt-3.5-t5", f"hc3p/{i}") for i, t in enumerate(para["train_ai_paraphrased"])]
d = pd.DataFrame(R, columns=["src", "text", "label", "dom", "gen", "doc"]); d["fold"] = 0; d.to_parquet("pool/hc3_train.parquet")
t = [dict(set="hc3", text=norm(x), label=y, kind=k, genre="qa", gen=g, rival=None, rival_p=np.nan) for T, y, k, g in ((teh, 0, "human", "human"), (tea, 1, "ai", "gpt-3.5"), (para["test_ai_paraphrased"], 1, "paraphrased", "gpt-3.5")) for x in T]
pd.DataFrame(t).to_parquet("pool/hc3_tests.parquet"); print(d.groupby(["src", "label"]).size(), len(t))
