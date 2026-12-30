"""Zero-shot detection from a language model's view of the text: AI text
tends to use tokens the model itself finds likely (high log-probability,
low rank). GPT-2 small is the scoring model."""

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# The first three are the original detector. The last two compare each token
# with what the model expected at that point, so a text on a hard topic is not
# mistaken for a human one. Curvature is Fast-DetectGPT's score (Bao et al., 2024).
STATS = ("mean log-prob", "mean log-rank", "std of log-prob", "mean entropy", "curvature")


def token_stats(logits: torch.Tensor, target: torch.Tensor) -> list[float]:
    """STATS for one text, from the logits that predict each of its tokens."""
    logp = torch.log_softmax(logits.float(), -1)
    tok_lp = logp.gather(1, target[:, None])[:, 0]
    rank = (logp > tok_lp[:, None]).sum(1).float() + 1
    p = logp.exp()
    expected = (p * logp).sum(1)
    variance = (p * logp.square()).sum(1) - expected.square()
    curvature = (tok_lp - expected).sum() / variance.sum().clamp_min(1e-6).sqrt()
    return [tok_lp.mean().item(), torch.log(rank).mean().item(), tok_lp.std().item(),
            -expected.mean().item(), curvature.item()]


class Scorer:
    def __init__(self, device: str, name: str = "gpt2"):
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForCausalLM.from_pretrained(name).to(device).eval()
        self.device = device

    @torch.no_grad()
    def features(self, texts: list[str], max_tokens: int = 256) -> np.ndarray:
        """One row of STATS per text."""
        rows = []
        for t in texts:
            ids = self.tok(t, return_tensors="pt", truncation=True,
                           max_length=max_tokens).input_ids.to(self.device)
            if ids.size(1) < 3:  # too short for a spread
                rows.append([0.0] * len(STATS))
                continue
            rows.append(token_stats(self.model(ids).logits[0, :-1], ids[0, 1:]))
        return np.array(rows)
