"""The stronger "humanizer": rewrite a text several ways, keep the version that
looks most human, then swap words a detector leans on for close synonyms,
contractions and plainer phrases. Like src/paraphrase.py it lives inside the
evaluation, to find out what the detectors miss and to train them on it.

The attacker cannot see the detector under attack. It trains detectors of its
own on other texts and lets those choose, which carries over because detectors
lean on much the same signs.

Three limits protect the meaning and the flow: a synonym must share one of the
word's main senses in WordNet and be close to it in the counter-fitted word
vectors (Mrkšić et al., 2016), which keep opposites apart; a language model must
find it about as natural in its place; and only some of the words may change.
"""

import pathlib
import re
import zipfile

import numpy as np
import torch
from nltk.corpus import wordnet
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from src.perplexity import Scorer
from src.text import sentences

VECTORS = pathlib.Path(__file__).resolve().parent.parent / "data" / "counter-fitted-vectors.txt.zip"
WORD = re.compile(r"[A-Za-z]+")
ENDINGS = ("ing", "ed", "ly", "s")
# Formal wording and its everyday form. The meaning is the same either way.
PHRASES = {
    "it is": "it's", "that is": "that's", "there is": "there's", "do not": "don't", "does not": "doesn't",
    "did not": "didn't", "is not": "isn't", "are not": "aren't", "was not": "wasn't", "cannot": "can't",
    "could not": "couldn't", "would not": "wouldn't", "should not": "shouldn't", "will not": "won't",
    "have not": "haven't", "has not": "hasn't", "they are": "they're", "we are": "we're", "you are": "you're",
    "in order to": "to", "due to the fact that": "because", "as well as": "and", "a variety of": "many",
    "a wide range of": "many", "numerous": "many", "individuals": "people", "utilize": "use",
    "utilizing": "using", "additionally,": "also,", "furthermore,": "also,", "moreover,": "also,",
    "in addition,": "also,", "however,": "but", "therefore,": "so", "consequently,": "so", "thus,": "so",
    "nevertheless,": "still,", "in conclusion,": "in the end,",
}
PHRASE = re.compile(r"\b(" + "|".join(sorted(map(re.escape, PHRASES), key=len, reverse=True)) + r")(?=\s)", re.I)


def ending(word: str) -> str:
    return next((e for e in ENDINGS if word.endswith(e) and len(word) > len(e) + 2), "")


def interchangeable(word: str, new: str, senses: int = 3) -> bool:
    """Same form, and `new` names one of the commonest senses of `word`."""
    if ending(word) != ending(new):
        return False
    irregular = [wordnet.morphy(w, "v") not in (None, w) and not ending(w) for w in (word, new)]
    if any(irregular):  # "began", "begun" and "begin" cannot be told apart by their endings
        return False
    meanings = [lemma for s in wordnet.synsets(word) for lemma in s.lemmas()
                if lemma.name() == wordnet.morphy(word, s.pos())]
    for lemma in sorted(meanings, key=lambda m: -m.count())[:senses]:
        pos = lemma.synset().pos()
        base = wordnet.morphy(new, pos)
        same_form = (lemma.name() == word) == (base == new)
        near = [lemma.synset(), *lemma.synset().similar_tos()]  # adjectives: "vibrant" and "lively"
        if same_form and any(base in s.lemma_names() for s in near):
            return True
    return False


def most_human(versions: list[list[str]], score) -> list[str]:
    """Of several rewrites of each text, the one the attacker's detector finds most human."""
    flat = score([v for some in versions for v in some])
    out, at = [], 0
    for some in versions:
        out.append(some[int(np.argmin(flat[at:at + len(some)]))])
        at += len(some)
    return out


class Synonyms:
    def __init__(self, path: pathlib.Path = VECTORS, closest: int = 25, min_similarity: float = 0.6):
        self.closest, self.min_similarity, self.cache = closest, min_similarity, {}
        with zipfile.ZipFile(path) as z, z.open(z.namelist()[0]) as f:
            lines = [line.decode("utf-8").split() for line in f]
        self.words = [parts[0] for parts in lines]
        self.index = {w: i for i, w in enumerate(self.words)}
        v = np.array([parts[1:] for parts in lines], dtype=np.float32)
        self.vectors = v / np.linalg.norm(v, axis=1, keepdims=True)

    def __call__(self, word: str) -> list[str]:
        """Synonyms of a lower-case word, in the same form."""
        if word not in self.cache:
            found = []
            if len(word) > 3 and word in self.index and word not in ENGLISH_STOP_WORDS:
                s = self.vectors @ self.vectors[self.index[word]]
                near = [self.words[i] for i in np.argpartition(-s, self.closest)[:self.closest + 1]
                        if s[i] >= self.min_similarity]
                found = [w for w in near if w != word and w.isalpha() and interchangeable(word, w)]
            self.cache[word] = found
        return self.cache[word]


class WordSwapper:
    def __init__(self, synonyms, lm: Scorer, max_share: float = 0.2, max_drop: float = 3.0):
        """max_share: the most words that may change. max_drop: how much less likely
        (in nats) a swap may make the word itself, and then its whole sentence."""
        self.synonyms, self.lm = synonyms, lm
        self.max_share, self.max_drop = max_share, max_drop

    @torch.no_grad()
    def options(self, text: str) -> list[tuple[int, int, str]]:
        """Every swap that keeps the meaning and the flow, as (start, end, new word)."""
        enc = self.lm.tok(text, return_tensors="pt", return_offsets_mapping=True,
                          truncation=True, max_length=512)
        ids = enc.input_ids.to(self.lm.device)
        logp = torch.log_softmax(self.lm.model(ids).logits[0].float(), -1).cpu()
        token_at = {}
        for k, (a, b) in enumerate(enc.offset_mapping[0].tolist()):
            token_at[a + len(text[a:b]) - len(text[a:b].lstrip())] = k  # GPT-2 tokens hold their space
        out = []
        for m in PHRASE.finditer(text):
            new = PHRASES[m.group().lower()]
            starts_sentence = m.start() == 0 or text[:m.start()].rstrip()[-1:] in ".!?\""
            if new in ("but", "so") and not starts_sentence:
                continue  # "We ate, however, late" has no plain "but" form
            out.append((m.start(), m.end(), new[0].upper() + new[1:] if m.group()[0].isupper() else new))
        for m in WORD.finditer(text):
            word, k = m.group(), token_at.get(m.start(), 0)
            starts_sentence = m.start() == 0 or text[:m.start()].rstrip()[-1:] in ".!?\""
            if k == 0 or not (word.islower() or (word.istitle() and starts_sentence)):
                continue  # names, acronyms and the first token stay
            article = re.search(r"\b(a|an)\s+$", text[:m.start()], re.I)
            before = logp[k - 1]
            for new in self.synonyms(word.lower()):
                if article and (new[0] in "aeiou") != (word[0].lower() in "aeiou"):
                    continue  # "a crucial" must not become "a essential"
                new = new.title() if word.istitle() else new
                new_ids = self.lm.tok(" " + new, add_special_tokens=False).input_ids
                if len(new_ids) == 1 and before[new_ids[0]] >= before[ids[0, k]] - self.max_drop:
                    out.append((m.start(), m.end(), new))
        return out

    @torch.no_grad()
    def likelihood(self, sents: list[str]) -> np.ndarray:
        """Total log-probability of each sentence."""
        ids = [self.lm.tok(s, truncation=True, max_length=128).input_ids for s in sents]
        width = max(map(len, ids))
        batch = torch.tensor([i + [0] * (width - len(i)) for i in ids], device=self.lm.device)
        real = torch.tensor([[1] * len(i) + [0] * (width - len(i)) for i in ids], device=self.lm.device)
        logits = self.lm.model(batch, attention_mask=real).logits[:, :-1].float()
        logp = torch.log_softmax(logits, -1).gather(2, batch[:, 1:, None])[:, :, 0]
        return (logp * real[:, 1:]).sum(1).cpu().numpy()

    def rewrite(self, texts: list[str], guide) -> list[str]:
        """Swap words where `guide`, the attacker's own detector, says it helps most."""
        return [self._rewrite(t, guide) for t in texts]

    def _rewrite(self, text: str, guide) -> str:
        spans, at = [], 0
        for s in sentences(text):
            at = text.index(s, at)
            spans.append((at, at + len(s)))
            at += len(s)
        options = [(a, b, new, next(s for s in spans if s[0] <= a < s[1])) for a, b, new in self.options(text)]
        if not options:
            return text
        before = [text[a:b] for a, b in spans]
        after = [text[s:a] + new + text[b:e] for a, b, new, (s, e) in options]
        where = [spans.index(o[3]) for o in options]
        gain = guide(before)[where] - guide(after)
        budget = int(self.max_share * len(text.split()))
        best = [i for i in np.argsort(-gain) if gain[i] > 0][:budget]
        if not best:
            return text
        natural = self.likelihood(before)[where][best] - self.likelihood([after[i] for i in best])
        chosen = {}
        for i, drop in zip(best, natural):
            a, b, new, _ = options[i]
            overlaps = any(a < d and c < b for c, (d, _) in chosen.items())
            if drop <= self.max_drop and not overlaps:
                chosen[a] = (b, new)
        for a in sorted(chosen, reverse=True):
            b, new = chosen[a]
            text = text[:a] + new + text[b:]
        return text
