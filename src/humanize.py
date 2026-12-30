"""The stronger "humanizer": edit a text one step at a time, the most useful
edits first, and stop as soon as it looks human. First whole sentences are
replaced by paraphrases of them, then single words by synonyms, contractions
and plainer phrases. Stopping early keeps the text as close to the original as
it can be. Like src/paraphrase.py this lives inside the evaluation, to find out
what the detectors miss and to train them on it.

What counts as human is up to the attacker's `score`: a detector of its own, or
the very one under attack if the attacker can run it, as anyone can with a
public repository.

Limits protect the meaning and the flow. A paraphrase must keep every name and
number. A synonym must share one of the word's main senses in WordNet and be
close to it in the counter-fitted word vectors (Mrkšić et al., 2016), which
keep opposites apart. A language model must find it about as natural in its
place, and only one word in eight may change.
"""

import pathlib
import re
import zipfile
from collections import Counter

import numpy as np
import torch
from nltk.corpus import wordnet
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from src.perplexity import Scorer
from src.phrases import PHRASES
from src.text import sentences

VECTORS = pathlib.Path(__file__).resolve().parent.parent / "data" / "counter-fitted-vectors.txt.zip"
WORD = re.compile(r"[A-Za-z]+")
TOKEN = re.compile(r"\w+(?:[.,'’-]\w+)*")
ENDINGS = ("ing", "ed", "ly", "s")
PHRASE = re.compile(r"\b(" + "|".join(sorted(map(re.escape, PHRASES), key=len, reverse=True)) + r")(?=\s)", re.I)


def facts(sentence: str) -> set[str]:
    """The numbers in a sentence, and the names, as far as capitals show them."""
    words = TOKEN.findall(sentence)
    return {w for i, w in enumerate(words) if w[0].isdigit() or (i and w[0].isupper() and w != "I")}


def faithful(sentence: str, new: str) -> bool:
    """Whether a paraphrase keeps the facts and about the length, and has no loops."""
    old_words, words = TOKEN.findall(sentence), TOKEN.findall(new)
    runs = Counter(zip(words, words[1:], words[2:]))
    return (facts(sentence) <= set(words) and facts(new) <= set(old_words)
            and 0.6 <= len(words) / max(len(old_words), 1) <= 1.6 and max(runs.values(), default=0) < 3)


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


def wrong_article(before: str, old: str, new: str) -> bool:
    """Whether the swap would turn "a crucial" into "a essential"."""
    return bool(re.search(r"\b(a|an)\s+$", before, re.I)) and (new[0] in "aeiou") != (old[0].lower() in "aeiou")


class WordSwapper:
    def __init__(self, synonyms, lm: Scorer, one_in: int = 8, max_drop: float = 3.0):
        """one_in: at most one word in this many may change. max_drop: how much less
        likely (in nats) a swap may make the word itself, and then its whole sentence."""
        self.synonyms, self.lm = synonyms, lm
        self.one_in, self.max_drop = one_in, max_drop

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
            starts_sentence = m.start() == 0 or text[:m.start()].rstrip()[-1:] in ".!?\""
            if not starts_sentence and (m.group()[0].isupper() or m.group()[-1] == ","):
                continue  # part of a name, or "They ate, however, late"
            for new in PHRASES[m.group().lower()]:
                end = m.end()
                if new and wrong_article(text[:m.start()], m.group(), new):
                    continue
                if not new:  # drop the phrase, and let the next word start the sentence
                    end += 2
                    new = text[end - 1:end]
                if m.group()[0].isupper():
                    new = new[:1].upper() + new[1:]
                out.append((m.start(), end, new))
        for m in WORD.finditer(text):
            word, k = m.group(), token_at.get(m.start(), 0)
            starts_sentence = m.start() == 0 or text[:m.start()].rstrip()[-1:] in ".!?\""
            if k == 0 or not (word.islower() or (word.istitle() and starts_sentence)):
                continue  # names, acronyms and the first token stay
            if re.match(r"['’]| \(?[A-Z]", text[m.end():]) or re.search(r"\w[A-Za-z]*[A-Z]\w* $", text[:m.start()]):
                continue  # and so do words that may be part of a name
            before = logp[k - 1]
            for new in self.synonyms(word.lower()):
                if wrong_article(text[:m.start()], word, new):
                    continue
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

    def swaps(self, text: str, guide) -> list[tuple[int, int, str]]:
        """Swaps that may be made together, the ones `guide` says help most first."""
        spans, at = [], 0
        for s in sentences(text):
            at = text.index(s, at)
            spans.append((at, at + len(s)))
            at += len(s)
        options = [(a, b, new, next(i for i, s in enumerate(spans) if s[0] <= a < s[1]))
                   for a, b, new in self.options(text)]
        if not options:
            return []
        before = [text[a:b] for a, b in spans]
        after = [text[spans[i][0]:a] + new + text[b:spans[i][1]] for a, b, new, i in options]
        where = np.array([i for *_, i in options])
        gain = guide(before)[where] - guide(after)
        room = [max(1, len(s.split()) // self.one_in) for s in before]
        best, tried = [], Counter()
        for j in np.argsort(-gain):
            if gain[j] > 0 and tried[where[j]] < 4 * room[where[j]]:
                best.append(j)
                tried[where[j]] += 1
        if not best:
            return []
        drop = self.likelihood(before)[where[best]] - self.likelihood([after[j] for j in best])
        chosen, used = [], Counter()
        for j, d in sorted(zip(best, drop), key=lambda jd: -gain[jd[0]] / (1 + max(jd[1], 0))):
            a, b, new, i = options[j]
            if d <= self.max_drop and used[i] < room[i] and not any(a < e and c < b for c, e, _ in chosen):
                chosen.append((a, b, new))
                used[i] += 1
        return chosen


def swapped(text: str, swaps: list[tuple[int, int, str]]) -> str:
    for a, b, new in sorted(swaps, reverse=True):
        text = text[:a] + new + text[b:]
    return text


class Humanizer:
    def __init__(self, swapper: WordSwapper, guide, score, target: float):
        """guide: a quick score for single sentences, to choose and order the edits.
        score: the detector to get past. target: stop once a text scores no higher."""
        self.swapper, self.guide, self.score, self.target = swapper, guide, score, target

    def rewrite(self, texts: list[str], alternatives: list[list[list[str]]] | None = None) -> list[str]:
        """alternatives: for each text, the paraphrases of each of its sentences."""
        return [self._rewrite(t, alternatives[i] if alternatives else []) for i, t in enumerate(texts)]

    def _rewrite(self, text: str, alternatives: list[list[str]]) -> str:
        if self.passes(text):
            return text
        kept = sentences(text)
        options = [(i, new) for i, some in enumerate(alternatives) for new in some if faithful(kept[i], new)]
        if options:
            gain = self.guide([kept[i] for i, _ in options]) - self.guide([new for _, new in options])
            best = {}
            for j in np.argsort(-gain):
                if gain[j] > 0:
                    best.setdefault(options[j][0], options[j][1])
            text = self.fewest(list(best.items()), lambda some: " ".join(
                dict(some).get(i, s) for i, s in enumerate(kept)))
            if not self.passes(text):
                text = self.search(kept, options, best)
            if self.passes(text):
                return text
        return self.fewest(self.swapper.swaps(text, self.guide), lambda some: swapped(text, some))

    def search(self, kept: list[str], options: list[tuple[int, str]], best: dict[int, str]) -> str:
        """Go through the sentences once more and let the full detector pick each paraphrase."""
        now = [best.get(i, s) for i, s in enumerate(kept)]
        for i in sorted({i for i, _ in options}):
            tried = [now[:i] + [new] + now[i + 1:] for new in [now[i], kept[i], *(new for j, new in options if j == i)]]
            scores = self.score([" ".join(t) for t in tried])
            now = tried[int(np.argmin(scores))]
            if min(scores) <= self.target:
                break
        return " ".join(now)

    def passes(self, text: str) -> bool:
        return self.score([text])[0] <= self.target

    def fewest(self, edits: list, build) -> str:
        """The text with as few of the edits as get it past, or with all of them if none do."""
        if not self.passes(build(edits)):
            return build(edits)
        short, enough = 0, len(edits)
        while enough - short > 1:
            middle = (short + enough) // 2
            if self.passes(build(edits[:middle])):
                enough = middle
            else:
                short = middle
        return build(edits[:enough])
