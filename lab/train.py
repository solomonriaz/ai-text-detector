import argparse, math, os, sys, time, numpy as np, torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
sys.path.insert(0, "lab"); from common import *
a = argparse.ArgumentParser(); a.add_argument("--model"); a.add_argument("--hold", default="ood"); a.add_argument("--minutes", type=float); a.add_argument("--lr", type=float, default=3e-5)
a.add_argument("--len", type=int, default=256); a.add_argument("--bs", type=int, default=16); a.add_argument("--seed", type=int, default=0); a.add_argument("--amp", type=int, default=0); a.add_argument("--save", default=""); a.add_argument("--extra", type=int, default=0); a.add_argument("--cap", type=int, default=300)
a = a.parse_args(); torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
tr, ev, t = load(a.hold, a.extra, a.cap); w = weights(tr); order = rng.choice(len(tr), 400000, p=w); texts, labels = tr.text.values, tr.label.values
tok = AutoTokenizer.from_pretrained(a.model); net = AutoModelForSequenceClassification.from_pretrained(a.model, num_labels=1, dtype=torch.float32)
amp = lambda: torch.autocast("cpu", torch.bfloat16, enabled=bool(a.amp))
def crop(x):
    n = int(rng.integers(300, 5 * a.len)) if rng.random() < .5 else 6 * a.len
    if len(x) > n:
        i = rng.integers(0, len(x) - n + 1); j = x.find(". ", i)
        i = 0 if rng.random() < .1 else (j + 2 if 0 <= j - i < n // 2 else i); x = x[i:i + n]
    if rng.random() < .05: x = x.lower()
    return x
def batch(ts): return tok(ts, truncation=True, max_length=a.len, padding=True, return_tensors="pt")
def score(T, most=max(5, 1280 // a.len)):
    chunks, owner = [], []
    for i, x in enumerate(T):
        ids = tok(x, add_special_tokens=False).input_ids; n = a.len - 2; k = min(most, max(1, round(len(ids) / n)))
        size = min(n, math.ceil(len(ids) / k)) if k else n
        for c in range(k): chunks.append(ids[c * size:(c + 1) * size]); owner.append(i)
    o = np.argsort([len(c) for c in chunks]); s = np.zeros(len(chunks)); net.eval()
    with torch.no_grad():
        for b in range(0, len(o), 32):
            ix = o[b:b + 32]; e = tok.pad({"input_ids": [tok.build_inputs_with_special_tokens(chunks[i]) if hasattr(tok, "build_inputs_with_special_tokens") else [tok.cls_token_id] + chunks[i] + [tok.sep_token_id] for i in ix]}, return_tensors="pt")
            with amp(): s[ix] = net(**e).logits.float()[:, 0].numpy()
    net.train(); owner = np.array(owner); return np.array([s[owner == i].mean() for i in range(len(T))]) if len(T) < 20 else np.bincount(owner, s) / np.bincount(owner)
dec = [p for n, p in net.named_parameters() if p.ndim > 1]; nod = [p for n, p in net.named_parameters() if p.ndim <= 1]
opt = torch.optim.AdamW([{"params": dec, "weight_decay": .01}, {"params": nod, "weight_decay": 0}], lr=a.lr)
t0 = time.time(); T = a.minutes * 60; k = 0; run = 0; net.train()
while True:
    f = (time.time() - t0) / T
    if f >= 1: break
    for g in opt.param_groups: g["lr"] = a.lr * min(1, f / .05) * (1 - max(0, f - .05) / .95)
    # sort a small buffer by length so that short crops are not padded to the longest
    if k % 8 == 0:
        buf = [(crop(texts[order[(k * a.bs + i) % len(order)]]), labels[order[(k * a.bs + i) % len(order)]]) for i in range(8 * a.bs)]; buf.sort(key=lambda z: len(z[0])); perm = rng.permutation(8)
    b = buf[perm[k % 8] * a.bs:(perm[k % 8] + 1) * a.bs]
    with amp(): out = net(**batch([z[0] for z in b])).logits.float()[:, 0]
    loss = torch.nn.functional.binary_cross_entropy_with_logits(out, torch.tensor([float(z[1]) * .98 + .01 for z in b]))
    loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); opt.zero_grad(); k += 1; run = .98 * run + .02 * loss.item()
    if k % 200 == 0: print(k, round(run / (1 - .98 ** k), 4), f"{k * a.bs / (time.time() - t0):.1f}/s", flush=True)
name = f"{a.model} {a.hold} {a.minutes:g}min seen={k * a.bs} lr={a.lr} len={a.len}"
s = score(list(ev.text)); summary(ev, s, name)
if a.save:
    os.makedirs(a.save, exist_ok=True); net.to(torch.bfloat16).save_pretrained(a.save); tok.save_pretrained(a.save); net.to(torch.float32)
    ev.drop(columns="text").assign(s=s).to_parquet(f"{a.save}/dev_scores.parquet")
    t.drop(columns="text").assign(s=score(list(t.text))).to_parquet(f"{a.save}/test_scores.parquet")
