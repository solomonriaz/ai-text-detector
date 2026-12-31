"""Paraphrases from a small instruction-following model, which reads a request
where src/paraphrase.py's T5 only knows one way to rewrite. Like the other
attacks it lives inside the evaluation, to train the detector on its rewrites."""

import re

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.text import plain, sentences

MODEL, REVISION = "Qwen/Qwen2.5-1.5B-Instruct", "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
STYLES = ("Rewrite this sentence in plain words.",
          "Rewrite this sentence loosely, as a person might put it in a relaxed blog post.")
RULES = " Keep every fact, name and number, and add no greeting. Reply with the new sentence only.\n\n"


class Rewriter:
    def __init__(self, device: str):
        self.tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, padding_side="left")
        self.model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, dtype=torch.bfloat16)
        self.model.to(device).eval()
        self.device = device

    @torch.no_grad()
    def _batch(self, sents: list[str], style: str) -> list[str]:
        asked = [self.tok.apply_chat_template([{"role": "user", "content": style + RULES + s}],
                                              tokenize=False, add_generation_prompt=True) for s in sents]
        enc = self.tok(asked, return_tensors="pt", padding=True, add_special_tokens=False).to(self.device)
        out = self.model.generate(**enc, max_new_tokens=int(1.5 * max(len(self.tok(s).input_ids) for s in sents)) + 8,
                                  do_sample=True, temperature=0.8, top_p=0.95)
        said = self.tok.batch_decode(out[:, enc.input_ids.size(1):], skip_special_tokens=True)
        return [re.sub(r"\s+", " ", plain(t)).strip(' "') for t in said]

    def alternatives(self, texts: list[str], batch: int = 32) -> list[list[list[str]]]:
        """For each sentence of each text, one rewrite in each of STYLES."""
        flat = [(i, s) for i, t in enumerate(texts) for s in sentences(t)]
        ways = [[""] * len(STYLES) for _ in flat]
        by_length = sorted(range(len(flat)), key=lambda j: len(flat[j][1]))
        for k, style in enumerate(STYLES):
            for at in range(0, len(flat), batch):
                some = by_length[at:at + batch]
                for j, new in zip(some, self._batch([flat[j][1] for j in some], style)):
                    ways[j][k] = new
                print(f"style {k + 1}: {at + len(some)}/{len(flat)} sentences", flush=True)
        out = [[] for _ in texts]
        for (i, _), found in zip(flat, ways):
            out[i].append(found)
        return out
