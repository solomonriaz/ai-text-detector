"""Which marks, not words, tell people's texts from AI ones in the training pool? Such marks are shortcuts."""
import re, numpy as np, pandas as pd, newer
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
d = pd.read_parquet("data/newer/train.parquet"); d = d[d.part == "train"].reset_index(drop=True)
P = {"[n]": r"\[\d+\]", "<tag>": r"</?[a-zA-Z_]+/?>", "url": r"https?:|www\.", "@/#": r"[@#]\w", "file": r"\w+\.(txt|pdf|jpg|html)\b",
     "&ent;": r"&\w+;", "[word]": r"\[[a-zA-Z ]+\]", "bs": r"\\", "pipe": r"\|", "star": r"\*", "tick": r"`", "tilde": r"~", "underscore": r"_",
     "nonascii": r"[^\x00-\x7f]", "emdash": "\u2014", " -- ": " -- ", " - ": r"\w - \w", "dashnospace": r"[a-z]-- ?[a-z]|[a-z]-[a-z]", "bullet": "[\u2022\u25cf]", "emoji": "[\U0001F300-\U0001FAFF]",
     "lowerstart": r"^[a-z]", "nopunctend": r"[\w,]$", "quote'": r"(?<!\w)'\w", '"': '"', "i lower": r"\bi\b", "ALLCAPS": r"\b[A-Z]{4,}\b", "nospace.": r"[a-z]\.[A-Z]", "colon": r":", "semi": r";", "digits": r"\d", "?": r"\?", "!": "!", "...": r"\.\.\.",
     "wordjoin": r"[a-z][A-Z]", "Copyright": r"(?i)copyright|all rights|subscribe|click here|cookie", "chat": r"(?i)as an ai|language model|certainly!|sure!|sure,|i'm happy|let me know", "newline-left": r"\n"}
rows = {}
for (s, y), g in d.groupby(["source", "label"]):
    t = g.text.sample(min(len(g), 3000), random_state=0)
    rows[f"{s}/{'ai' if y else 'hu'}"] = {k: round(100 * t.str.contains(p, regex=True).mean(), 1) for k, p in P.items()} | {"chars": int(t.str.len().median())}
print(pd.DataFrame(rows).to_string())
rng = np.random.default_rng(0)
i = rng.choice(len(d), 40000, p=newer.draw_weights(d)); x = [newer.excerpt(t, rng) for t in d.text.to_numpy()[i]]; y = d.label.to_numpy()[i]
marks = [re.sub(r"[A-Za-z]+", "a", re.sub(r"\d+", "0", t)) for t in x]
v = TfidfVectorizer(analyzer="char", ngram_range=(1, 5), min_df=20, sublinear_tf=True); m = LogisticRegression(C=10, max_iter=300).fit(v.fit_transform(marks[:30000]), y[:30000])
s = m.decision_function(v.transform(marks[30000:])); from sklearn.metrics import roc_auc_score
print("AUC of marks alone", roc_auc_score(y[30000:], s))
n = v.get_feature_names_out(); o = np.argsort(m.coef_[0]); print("people:", [n[j] for j in o[:70]]); print("AI:", [n[j] for j in o[::-1][:70]])
w = CountVectorizer(token_pattern=r"[^\s]+", lowercase=False, min_df=60, binary=True); c = w.fit_transform(x); n = w.get_feature_names_out()
a = np.asarray(c[y == 1].mean(0)).ravel(); b = np.asarray(c[y == 0].mean(0)).ravel(); r = np.log((a + 1e-3) / (b + 1e-3))
print("AI tokens:", [(n[j], round(100 * a[j], 1), round(100 * b[j], 1)) for j in np.argsort(-r)[:70]]); print("people tokens:", [(n[j], round(100 * a[j], 1), round(100 * b[j], 1)) for j in np.argsort(r)[:70]])
# second look, after the cleaning
