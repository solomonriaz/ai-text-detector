"""Go on training one neural model on new excerpts, with the kinds of writing it gets wrong drawn twice as often."""
import sys, numpy as np, pandas as pd, torch
import newer
from src.neural import Neural
part, shard = sys.argv[1], int(sys.argv[2])
TWICE = {"acad", "arxiv", "arxiv-preprints", "plos", "pmc", "openstax", "blog", "personal-blog", "fic", "wp", "essay", "fiction"}
d = pd.read_parquet(newer.DATA / "train.parquet"); d = d[d.part == "train"].reset_index(drop=True)
p = newer.draw_weights(d) * np.where(d.kind.isin(TWICE) | (d.source == "hc3_para"), 2.0, 1.0)
for y in (0, 1): p[d.label == y] /= 2 * p[d.label == y].sum()
rng = np.random.default_rng(1000 + 10 * newer.PARTS.index(part) + shard); torch.manual_seed(1000 + shard)
n = 72_000 if part == "deberta" else 45_000
Neural("cpu", newer.MODELS / part).fit(d.text.to_numpy(), d.label.to_numpy(), rng.choice(len(d), n, p=p), 1.5e-5, rng).save(f"more/{part}-{shard}")
