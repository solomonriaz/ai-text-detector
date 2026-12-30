"""How often can a stronger "humanizer" get past the detectors, and does
training on it help?

    python scripts/download_ghostbuster.py && python scripts/download_vectors.py
    python redteam.py

The texts are Ghostbuster's stories, student essays and news, one version by a
person and one by GPT-3.5 for each assignment. The assignments are split four
ways, so nobody is tested on text they trained on:
- train and validation belong to the detectors, as in generalize.py
- the third part belongs to the attacker, to train a detector of its own
- the test set is the fourth part

Three groups of AI texts from the test set are rewritten:
- paraphrased: 95 texts that have machine paraphrases published with
  Ghostbuster, 20 versions each. They stand in for the T5 paraphraser in
  experiment.py.
- llm: 48 of those, with attacks/llm_alternatives.json as well: up to three
  rewrites of each sentence by a large language model, which was asked to keep
  the facts and write plainly
- plain: 300 texts with no paraphrases, where only words can be swapped

Attacks:
- first humanizer: the published paraphrase with the most paragraphs rewritten
- best paraphrase: the published one the attacker's own detector finds most human
- one rewrite: every sentence in the language model's third, most relaxed version,
  with no detector involved
- blind: src/humanize.py against the attacker's own detector. It never sees
  the real ones, their training data or their scores.
- open: src/humanize.py against the combined detector itself, which anyone can
  run. It stops as soon as a text gets past.

Then the defender trains on the attack: on swapped versions of its own AI
training texts, and on the language model's versions of half of the 48 texts.
It is tested on the other half, and the halves then trade places. "Open again"
is an attacker who runs this hardened detector.
Writes metrics_redteam.json.
"""

import argparse
import difflib
import json
import pathlib
import re

import numpy as np
from sklearn.linear_model import LogisticRegression

from experiment import device
from generalize import DATA, GPT, MAX_CHARS, TOPICS, load
from src.detector import Combined, fit_tfidf, threshold_at
from src.humanize import Humanizer, Synonyms, WordSwapper, most_human
from src.perplexity import Scorer
from src.text import clean, sentences

ROOT = pathlib.Path(__file__).resolve().parent
SEED = 11
N_TEST, N_VAL, N_ATTACKER = 200, 200, 200  # assignments per topic; the rest train the detectors
N_REWRITTEN = 600  # AI training texts the defender rewrites, about half of them
N_PLAIN = 300  # test texts without a paraphrase that are also attacked
VERSIONS = [(kind, level) for kind in ("para_paraph", "sent_paraph") for level in range(10, 0, -1)]


def paraphrases(data: dict) -> dict:
    """(topic, assignment) -> (AI text, its 20 published paraphrases, the fullest first)."""
    def key(text):
        return re.sub(r"\W+", "", text)[:300]

    folder = DATA / "perturb"
    source = {key(v[0]): (t, i) for t in TOPICS for i, v in data[t, "gpt"].items()}
    out = {}
    for n, label in enumerate((folder / "labels.txt").read_text().split()):
        before, *after = (clean((folder / kind / str(level) / f"{n}.txt").read_text(errors="ignore")[:MAX_CHARS])
                          for kind, level in [("para_paraph", 0), *VERSIONS])
        if label == "1" and key(before) in source:
            out[source[key(before)]] = (before, after)
    return out


def by_sentence(text: str, versions: list[str]) -> list[list[str]]:
    """For each sentence of a text, the ways its versions put that sentence."""
    kept = sentences(text)
    out = [[] for _ in kept]
    for version in versions:
        new = sentences(version)
        for tag, i, i2, j, j2 in difflib.SequenceMatcher(None, kept, new, autojunk=False).get_opcodes():
            if tag != "replace" or i2 - i != j2 - j:
                continue
            for a, b in zip(range(i, i2), range(j, j2)):
                alike = difflib.SequenceMatcher(None, kept[a].lower().split(), new[b].lower().split()).ratio()
                if alike > 0.25 and new[b] not in out[a]:
                    out[a].append(new[b])
    out[-1] = []  # the last sentence is cut off, and not at the same word
    return out


def whole_versions(text: str, alternatives: list[list[str]]) -> list[str]:
    """The text with every sentence in its first, second and third rewrite."""
    kept = sentences(text)
    return [" ".join(some[n] if n < len(some) else s for s, some in zip(kept, alternatives)) for n in range(3)]


def main() -> None:
    args = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    args.add_argument("--lm", default="openai-community/openai-gpt", help="model name or folder")
    lm_name = args.parse_args().lm
    lm = Scorer(device(), lm_name)

    rng = np.random.default_rng(SEED)
    data = {(t, s): load(DATA / t / s) for t in TOPICS for s in ("human", *GPT)}
    published = paraphrases(data)
    human, ai, parts = {}, {}, {"test": [], "val": [], "attacker": [], "train": []}
    for t in TOPICS:
        for i in sorted(data[t, "human"]):
            version = data[t, "gpt" if (t, i) in published else GPT[rng.integers(len(GPT))]]
            if i in version:
                human[t, i], ai[t, i] = data[t, "human"][i][0], version[i][0]
        ids = [k for k in human if k[0] == t]
        ids = [ids[j] for j in rng.permutation(len(ids))]
        ids.sort(key=lambda k: k not in published)  # these must be in the test set
        a, b = N_TEST + N_VAL, N_TEST + N_VAL + N_ATTACKER
        for part, some in (("test", ids[:N_TEST]), ("val", ids[N_TEST:a]), ("attacker", ids[a:b]), ("train", ids[b:])):
            parts[part] += some

    def texts_of(ids):
        return [human[k] for k in ids] + [ai[k] for k in ids], np.repeat([0, 1], len(ids))

    def pair_groups(ids):
        return np.tile(np.arange(len(ids)), 2)

    def fit(ids, extra=(), extra_groups=()):
        """The word model and the combined one, trained on these assignments."""
        texts, y = texts_of(ids)
        texts, y = texts + list(extra), np.r_[y, np.ones(len(extra), int)]
        groups = np.r_[pair_groups(ids), np.array(extra_groups, int)]
        return fit_tfidf(texts, y), Combined().fit(texts, lm.features(texts), y, groups)

    def with_stats(combined):
        return lambda t: combined.score(t, lm.features(t))

    swapper = WordSwapper(Synonyms(), lm)

    def own_attack(ids):
        """A humanizer that knows only detectors trained on these assignments. It aims for
        the middle of the human scores, since it cannot know where the real limit is."""
        some = [ids[j] for j in np.random.default_rng(SEED).permutation(len(ids))]
        trained, held = some[len(some) // 4:], some[:len(some) // 4]
        guide, combined = fit(trained)
        score = with_stats(combined)
        return Humanizer(swapper, guide, score, float(np.median(score([human[k] for k in held]))))

    # The detectors, as in experiment.py: words, the first three LM statistics, combined.
    texts, y = texts_of(parts["train"])
    words, combined = fit(parts["train"])
    stats = lm.features(texts)
    three = LogisticRegression(max_iter=1000).fit(stats[:, :3], y)
    detectors = {"words": lambda t, s: words(t),
                 "lm_statistics": lambda t, s: three.decision_function(s[:, :3]),
                 "combined": combined.score}

    val = [human[k] for k in parts["val"]]
    val_stats = lm.features(val)

    def limit(score):
        return threshold_at(np.zeros(len(val)), score(val, val_stats), 0.01)

    limits = {n: limit(f) for n, f in detectors.items()}

    # The three groups of texts, and the ways to put each of their sentences.
    llm = json.loads((ROOT / "attacks" / "llm_alternatives.json").read_text())
    few = [k for k in parts["test"] if k in published]
    paired = [k for k in few if "/".join(k) in llm]
    plain = [k for k in parts["test"] if k not in published]
    plain = [plain[j] for j in rng.permutation(len(plain))[:N_PLAIN]]
    published_ways = [by_sentence(*published[k]) for k in few]
    llm_ways = [llm["/".join(k)] + [[]] for k in paired]  # the last sentence is cut off
    llm_versions = [whole_versions(published[k][0], ways) for k, ways in zip(paired, llm_ways)]

    # Hardening: half of the training AI texts, attacked with detectors trained on the
    # other half, and the language model's versions of the texts that are not tested on.
    order = [parts["train"][j] for j in rng.permutation(len(parts["train"]))]
    rewritten = own_attack(order[N_REWRITTEN:]).rewrite([ai[k] for k in order[:N_REWRITTEN]])
    position = {k: j for j, k in enumerate(parts["train"])}
    half = {k: j % 2 for j, k in enumerate(paired)}
    hardened = []
    for tested in (0, 1):
        learned = [j for j, k in enumerate(paired) if half[k] != tested]
        extra = rewritten + [v for j in learned for v in llm_versions[j]]
        groups = [position[k] for k in order[:N_REWRITTEN]] + [len(position) + j for j in learned for _ in range(3)]
        words2, combined2 = fit(parts["train"], extra, groups)
        hardened.append((words2, combined2, limit(combined2.score)))

    blind = own_attack(parts["attacker"])
    open_ = Humanizer(swapper, words, with_stats(combined), limits["combined"])
    before, paired_before = [published[k][0] for k in few], [published[k][0] for k in paired]
    plain_before = [ai[k] for k in plain]
    open_again = [None] * len(paired)
    for tested, (words2, combined2, limit2) in enumerate(hardened):
        some = [j for j, k in enumerate(paired) if half[k] == tested]
        attacker = Humanizer(swapper, words2, with_stats(combined2), limit2)
        for j, new in zip(some, attacker.rewrite([paired_before[j] for j in some], [llm_ways[j] for j in some])):
            open_again[j] = new
    attacks = {
        "paraphrased": (few, before, {
            "none": before,
            "first_humanizer": [published[k][1][0] for k in few],
            "best_paraphrase": most_human([published[k][1] for k in few], blind.score),
            "blind": blind.rewrite(before, published_ways),
            "open": open_.rewrite(before, published_ways)}),
        "llm": (paired, paired_before, {
            "none": paired_before,
            "first_humanizer": [published[k][1][0] for k in paired],
            "one_rewrite": [versions[2] for versions in llm_versions],
            "blind": blind.rewrite(paired_before, llm_ways),
            "open": open_.rewrite(paired_before, llm_ways),
            "open_again": open_again}),
        "plain": (plain, plain_before, {
            "none": plain_before,
            "blind": blind.rewrite(plain_before),
            "open": open_.rewrite(plain_before)}),
    }

    people = [human[k] for k in parts["test"]]
    people_stats = lm.features(people)
    results = {"setup": {"lm": lm_name, "seed": SEED, **{part: len(ids) for part, ids in parts.items()},
                         "rewritten_for_training": len(rewritten),
                         **{f"{group}_texts": len(ids) for group, (ids, *_) in attacks.items()}},
               "people_flagged": {
                   **{n: round(float((f(people, people_stats) > limits[n]).mean()), 4) for n, f in detectors.items()},
                   "hardened": round(float(np.mean([(c.score(people, people_stats) > at).mean()
                                                    for _, c, at in hardened])), 4)}}
    for group, (ids, old, rewrites) in attacks.items():
        results[group] = {}
        for attack, new in rewrites.items():
            new_stats = lm.features(new)
            past = {n: float((f(new, new_stats) <= limits[n]).mean()) for n, f in detectors.items()}
            by_half = np.array([c.score(new, new_stats) <= at for _, c, at in hardened])
            past["hardened"] = float(np.mean([by_half[half.get(k, 0), j] for j, k in enumerate(ids)]))
            past["same_words"] = float(np.mean([difflib.SequenceMatcher(None, a.split(), b.split(), autojunk=False).ratio()
                                                for a, b in zip(old, new)]))
            results[group][attack] = {n: round(v, 4) for n, v in past.items()}
    (ROOT / "metrics_redteam.json").write_text(json.dumps(results, indent=2) + "\n")
    (ROOT / "cache").mkdir(exist_ok=True)
    (ROOT / "cache" / "redteam_rewrites.json").write_text(json.dumps(
        {group: rewrites for group, (_, _, rewrites) in attacks.items()}, indent=1))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
