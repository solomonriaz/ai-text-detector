"""The word model again, on twice as many excerpts, with the kinds of writing it gets wrong drawn twice as often."""
import pickle, numpy as np, pandas as pd
import newer
from src.detector import WordStream
from src.text import plain
from lab.dl_lvl import essays_rows
TWICE = {"acad", "arxiv", "arxiv-preprints", "plos", "pmc", "openstax", "blog", "personal-blog", "fic", "wp", "essay", "fiction"}
d = pd.read_parquet(newer.DATA / "train.parquet"); d = d[d.part == "train"].reset_index(drop=True)
p = newer.draw_weights(d) * np.where(d.kind.isin(TWICE) | (d.source == "hc3_para"), 2.0, 1.0)
for y in (0, 1): p[d.label == y] /= 2 * p[d.label == y].sum()
texts, y, rng, model = d.text.to_numpy(), d.label.to_numpy(), np.random.default_rng(77), WordStream()
held = list(newer.held_out().text) + [plain(r["text"]) for r in essays_rows()]
for n in range(400):
    i = rng.choice(len(d), newer.WORD_BATCH, p=p); model.learn([newer.excerpt(t, rng) for t in texts[i]], y[i])
    if n % 20 == 19: print(f"{(n + 1) * newer.WORD_BATCH:,} excerpts", flush=True)
    if n == 199: np.save("words2-4M.npy", model.score(held))
np.save("words2-8M.npy", model.score(held)); open("words2.pkl", "wb").write(pickle.dumps(model))
