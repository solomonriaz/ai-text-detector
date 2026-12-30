"""The "humanizer" used as an attack: rewrite text sentence by sentence
with a T5 paraphrase model. This lives inside the evaluation only, to
measure how detectors cope; it is not packaged as a tool."""

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from src.text import sentences

MODEL = "humarin/chatgpt_paraphraser_on_T5_base"
REVISION = "d3ab1136f6c3d3d2f8031d07551d2054a5372a50"


class Paraphraser:
    def __init__(self, device: str):
        self.tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(MODEL, revision=REVISION).to(device).eval()
        self.device = device

    @torch.no_grad()
    def _batch(self, sents: list[str], sample: bool) -> list[str]:
        enc = self.tok(["paraphrase: " + s for s in sents], return_tensors="pt", padding=True,
                       truncation=True, max_length=128).to(self.device)
        out = self.model.generate(**enc, max_length=128, num_beams=1, do_sample=sample,
                                  repetition_penalty=1.2)
        return self.tok.batch_decode(out, skip_special_tokens=True)

    def rewrite(self, texts: list[str], batch: int = 48, sample: bool = False) -> list[str]:
        """Paraphrase every sentence of every text, keeping their order.
        With `sample`, each call gives a different rewrite."""
        flat, owner = [], []
        for i, t in enumerate(texts):
            for s in sentences(t):
                flat.append(s)
                owner.append(i)
        rewritten = []
        for i in range(0, len(flat), batch):
            rewritten += self._batch(flat[i:i + batch], sample)
        out = [[] for _ in texts]
        for i, s in zip(owner, rewritten):
            out[i].append(s.strip())
        return [" ".join(parts) for parts in out]
