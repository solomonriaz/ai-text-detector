"""How far does a stronger "humanizer" get, and does training on it help?

    python scripts/download_ghostbuster.py && python scripts/download_vectors.py
    python redteam.py

The texts are Ghostbuster's stories, student essays and news, one version by a
person and one by GPT-3.5 for each assignment. The assignments are split four
ways, so nobody is tested on text they trained on:
- train and validation belong to the detectors, as in generalize.py
- the attacker trains detectors of its own on the third part. It never sees
  the real ones, their training data or their scores.
- the test set is the fourth part

Attacks:
- paraphrase: machine paraphrases published with Ghostbuster, which exist for
  95 of the AI texts (all in the test set). They stand in for the T5
  paraphraser in experiment.py, the project's first humanizer. Each text has
  20 versions, with 1 to 10 sentences or paragraphs rewritten; this is the one
  with the most paragraphs rewritten.
- best paraphrase: of those 20, the one the attacker's own detector finds most
  human
- swaps: guided word swaps (src/humanize.py) on the AI text as it was
- best paraphrase + swaps: the stronger humanizer, both steps

Then the defender rewrites its own AI training texts with the same method,
adds them to training and is tested again.
Writes metrics_redteam.json.
"""

import argparse
import json
import pathlib
import re

import numpy as np
from sklearn.linear_model import LogisticRegression

from experiment import device
from generalize import DATA, GPT, MAX_CHARS, TOPICS, load
from src.detector import Combined, fit_tfidf, report, threshold_at
from src.humanize import Synonyms, WordSwapper, most_human
from src.perplexity import Scorer
from src.text import clean

ROOT = pathlib.Path(__file__).resolve().parent
SEED = 11
N_TEST, N_VAL, N_ATTACKER = 200, 200, 200  # assignments per topic; the rest train the detectors
VERSIONS = [(kind, level) for kind in ("para_paraph", "sent_paraph") for level in range(10, 0, -1)]
N_REWRITTEN = 600  # AI training texts the defender rewrites, about half of them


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
        for name, some in (("test", ids[:N_TEST]), ("val", ids[N_TEST:a]), ("attacker", ids[a:b]), ("train", ids[b:])):
            parts[name] += some

    def both(ids):
        return [human[k] for k in ids] + [ai[k] for k in ids], np.repeat([0, 1], len(ids))

    # The detectors, as in experiment.py: words, the first three LM statistics, combined.
    texts, y = both(parts["train"])
    stats = lm.features(texts)
    question = np.tile(np.arange(len(parts["train"])), 2)
    words = fit_tfidf(texts, y)
    three = LogisticRegression(max_iter=1000).fit(stats[:, :3], y)
    detectors = {"words": lambda t, s: words(t),
                 "lm_statistics": lambda t, s: three.decision_function(s[:, :3]),
                 "combined": Combined().fit(texts, stats, y, question).score}

    swapper = WordSwapper(Synonyms(), lm)
    a_texts, a_y = both(parts["attacker"])
    guide = fit_tfidf(a_texts, a_y)
    a_both = Combined().fit(a_texts, lm.features(a_texts), a_y, np.tile(np.arange(len(parts["attacker"])), 2))
    # The defender copies the method with a guide of its own.
    chosen = rng.permutation(len(parts["train"]))[:N_REWRITTEN]
    extra = swapper.rewrite([ai[parts["train"][j]] for j in chosen], words)
    texts2, y2 = texts + extra, np.r_[y, np.ones(len(extra), int)]
    question2 = np.r_[question, chosen]
    stats2 = np.r_[stats, lm.features(extra)]
    words2 = fit_tfidf(texts2, y2)
    detectors["words_hardened"] = lambda t, s: words2(t)
    detectors["combined_hardened"] = Combined().fit(texts2, stats2, y2, question2).score

    val = [human[k] for k in parts["val"]]
    val_stats = lm.features(val)
    limits = {n: threshold_at(np.zeros(len(val)), f(val, val_stats), 0.01) for n, f in detectors.items()}

    people = [human[k] for k in parts["test"]]
    few = [published[k] for k in parts["test"] if k in published]
    before, paraphrase = [b for b, _ in few], [versions[0] for _, versions in few]
    best = most_human([versions for _, versions in few], lambda t: a_both.score(t, lm.features(t)))
    all_ai = [ai[k] for k in parts["test"]]
    attacks = {"none": all_ai, "swaps": swapper.rewrite(all_ai, guide),
               "paraphrased_subset/none": before, "paraphrased_subset/paraphrase": paraphrase,
               "paraphrased_subset/best_paraphrase": best,
               "paraphrased_subset/best_paraphrase+swaps": swapper.rewrite(best, guide)}
    people_stats = lm.features(people)
    results = {"setup": {"lm": lm_name, "seed": SEED, **{part: len(ids) for part, ids in parts.items()},
                         "with_published_paraphrase": len(few)}}
    for attack, rewritten in attacks.items():
        t_stats = np.r_[people_stats, lm.features(rewritten)]
        t_y = np.repeat([0, 1], [len(people), len(rewritten)])
        results[attack] = {n: report(t_y, f(people + rewritten, t_stats), limits[n]) for n, f in detectors.items()}

    def kept(old, new):
        return np.mean([len([w for w in b.split() if w in set(a.split())]) / len(b.split()) for a, b in zip(old, new)])
    results["words_kept"] = {
        name: round(float(kept(attacks["paraphrased_subset/none"] if "subset" in name else all_ai, texts)), 3)
        for name, texts in attacks.items() if not name.endswith("none")}
    (ROOT / "metrics_redteam.json").write_text(json.dumps(results, indent=2) + "\n")
    (ROOT / "cache").mkdir(exist_ok=True)
    (ROOT / "cache" / "redteam_rewrites.json").write_text(json.dumps({"before": all_ai} | attacks, indent=1))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
