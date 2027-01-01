"""A small pretrained language model, fine-tuned to tell AI text from human text.

It reads a text in windows of WINDOW tokens and averages what it thinks of each,
so a long text gets as fair a reading as a short one.
"""

import math
import platform
import time

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

WINDOW, MAX_WINDOWS = 256, 5
BATCH, WARMUP = 16, 0.05


def crop(text: str, rng: np.random.Generator, longest: int = 6 * WINDOW) -> str:
    """A random stretch that starts at a sentence, so the model can't lean on how
    whole texts open or how long they are. Half of the stretches are shorter."""
    n = int(rng.integers(300, longest)) if rng.random() < 0.5 else longest
    if len(text) <= n:
        return text
    start = int(rng.integers(0, len(text) - n + 1))
    stop = text.find(". ", start)
    if rng.random() < 0.1:
        start = 0
    elif 0 <= stop - start < n // 2:
        start = stop + 2
    return text[start:start + n]


def windows(ids: list[int], size: int, most: int = MAX_WINDOWS) -> list[list[int]]:
    """Even pieces of at most `size` tokens, the first `most` of them."""
    k = max(1, math.ceil(len(ids) / size))
    step = size if k > most else math.ceil(len(ids) / k)
    k = min(k, most)
    return [ids[i * step:(i + 1) * step] for i in range(k)]


class Neural:
    def __init__(self, device: str, name: str):
        self.tok = AutoTokenizer.from_pretrained(name)
        # PyTorch's own attention is four times slower than "eager" in half precision on Arm processors.
        self.model = AutoModelForSequenceClassification.from_pretrained(name, num_labels=1, dtype=torch.float32,
                                                                        attn_implementation="eager")
        self.model.to(device)
        self.device = device
        # Half precision only where the hardware has it: elsewhere it is far slower.
        self.half = device == "cuda" or (device == "cpu" and platform.machine() == "aarch64")

    def save(self, folder) -> None:
        self.model.save_pretrained(folder)
        self.tok.save_pretrained(folder)

    def _logits(self, batch) -> torch.Tensor:
        with torch.autocast(self.device, torch.bfloat16, enabled=self.half):
            return self.model(**{k: v.to(self.device) for k, v in batch.items()}).logits.float()[:, 0]

    def fit(self, texts, y, order, learning_rate: float, rng: np.random.Generator):
        """One pass over `order`, the indices of the texts to learn from. A text that
        comes up again is cropped differently."""
        decay = [p for p in self.model.parameters() if p.ndim > 1]
        rest = [p for p in self.model.parameters() if p.ndim <= 1]
        opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.01}, {"params": rest, "weight_decay": 0.0}],
                                lr=learning_rate)
        steps, step, start, recent = len(order) // BATCH, 0, time.time(), []
        self.model.train()
        for at in range(0, steps * BATCH, 8 * BATCH):
            # Batches of similar length waste less on padding.
            chunk = sorted(((crop(texts[i], rng), y[i]) for i in order[at:at + 8 * BATCH]), key=lambda z: len(z[0]))
            for b in rng.permutation(len(chunk) // BATCH):
                part = chunk[b * BATCH:(b + 1) * BATCH]
                done = step / steps
                for group in opt.param_groups:
                    group["lr"] = learning_rate * min(done / WARMUP, (1 - done) / (1 - WARMUP), 1.0)
                batch = self.tok([t for t, _ in part], truncation=True, max_length=WINDOW, padding=True, return_tensors="pt")
                target = torch.tensor([0.01 + 0.98 * float(label) for _, label in part], device=self.device)
                loss = torch.nn.functional.binary_cross_entropy_with_logits(self._logits(batch), target)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                opt.step()
                opt.zero_grad()
                step += 1
                recent = [*recent[-199:], loss.item()]
                if step % 200 == 0:
                    print(f"{step}/{steps} loss {np.mean(recent):.3f}, {step * BATCH / (time.time() - start):.0f} texts/s", flush=True)
        return self

    @torch.no_grad()
    def score(self, texts) -> np.ndarray:
        """Log-odds of being AI-written, averaged over each text's windows."""
        self.model.eval()
        room = WINDOW - 2  # the start and end tokens
        pieces, owner = [], []
        for i, t in enumerate(texts):
            for w in windows(self.tok(t, add_special_tokens=False).input_ids, room):
                pieces.append([self.tok.cls_token_id, *w, self.tok.sep_token_id])
                owner.append(i)
        out = np.zeros(len(pieces))
        by_length = np.argsort([len(p) for p in pieces], kind="stable")
        for b in range(0, len(pieces), 32):
            ix = by_length[b:b + 32]
            out[ix] = self._logits(self.tok.pad({"input_ids": [pieces[i] for i in ix]}, return_tensors="pt")).cpu().numpy()
        return np.bincount(owner, out, len(texts)) / np.bincount(owner, minlength=len(texts))
