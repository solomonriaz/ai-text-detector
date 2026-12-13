"""Zero-shot detection from a language model's view of the text: AI text
tends to use tokens the model itself finds likely (high log-probability,
low rank). GPT-2 small is the scoring model."""

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


class Scorer:
    def __init__(self, device: str, name: str = "gpt2"):
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForCausalLM.from_pretrained(name).to(device).eval()
        self.device = device

    @torch.no_grad()
    def features(self, texts: list[str], max_tokens: int = 256) -> np.ndarray:
        """Per text: mean token log-prob, mean log-rank, std of log-prob."""
        rows = []
        for t in texts:
            ids = self.tok(t, return_tensors="pt", truncation=True,
                           max_length=max_tokens).input_ids.to(self.device)
            if ids.size(1) < 2:
                rows.append([0.0, 0.0, 0.0])
                continue
            logits = self.model(ids).logits[0, :-1].float()
            target = ids[0, 1:]
            logp = torch.log_softmax(logits, -1)
            tok_lp = logp.gather(1, target[:, None])[:, 0]
            rank = (logp > tok_lp[:, None]).sum(1).float() + 1
            rows.append([tok_lp.mean().item(), torch.log(rank).mean().item(), tok_lp.std().item()])
        return np.array(rows)
