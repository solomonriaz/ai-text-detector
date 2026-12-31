"""Average the two shards of one model that was trained further, and score a share of every held-out text with it."""
import sys, numpy as np, torch
import newer
from src.neural import Neural
from src.text import plain
from lab.dl_lvl import essays_rows
part, n, of = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
m = Neural("cpu", f"more/{part}-0"); other = Neural("cpu", f"more/{part}-1").model.state_dict()
with torch.no_grad():
    for k, v in m.model.state_dict().items():
        if v.is_floating_point(): v.copy_((v + other[k]) / 2)
if n == 0: m.save(f"averaged/{part}")
held = newer.held_out(); essays = [plain(r["text"]) for r in essays_rows()]
texts = list(held.text) + essays
s = m.score(texts[n::of]); np.save(f"{part}-{n}.npy", s); print("done", len(s), len(held), len(essays))
