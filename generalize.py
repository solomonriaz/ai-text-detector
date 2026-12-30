"""How well do the detectors do on an AI, a topic or a writer they never saw?

    python scripts/download_ghostbuster.py && python generalize.py

HC3 has one AI and one kind of text. Ghostbuster has three (stories, student
essays, news), each written by a person, by GPT-3.5 under five different
prompts, and by Claude, all for the same 1,000 assignments per topic.

Training uses people and GPT-3.5 only. Tests, on assignments not used in
training:
- familiar:  GPT-3.5 on the topics in training
- new AI:    Claude on the topics in training
- new topic: GPT-3.5 on the one topic left out of training (each in turn)
- TOEFL:     91 essays by people whose first language is not English

The language-model statistics come from the token probabilities published
with the data (OpenAI's `ada`), so this needs no GPU and no model download.
Writes metrics_generalize.json.
"""

import json
import pathlib

import numpy as np
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression

from src.detector import Combined, fit_tfidf, report, threshold_at
from src.text import clean

ROOT = pathlib.Path(__file__).resolve().parent
DATA = ROOT / "data" / "ghostbuster"
TOPICS = ("wp", "essay", "reuter")
GPT = ("gpt", "gpt_prompt1", "gpt_prompt2", "gpt_semantic", "gpt_writing")
SEEDS = (11, 12, 13)
N_TRAIN, N_VAL = 600, 200  # assignments per topic; the other 200 are the test set
MIN_CHARS, MAX_CHARS = 200, 1500  # as in experiment.py


def token_logprobs(path: pathlib.Path) -> list[float]:
    """The log-probabilities of the tokens in the first MAX_CHARS characters.
    Each line is "token surprise", and a token can itself hold a line break."""
    out, chars = [], 0
    for line in path.read_text(errors="ignore").split("\n"):
        token, _, surprise = line.rpartition(" ")
        try:
            out.append(-float(surprise))
        except ValueError:
            continue
        chars += len(token)
        if chars >= MAX_CHARS:
            break
    return out


def load(folder: pathlib.Path) -> dict:
    """Assignment -> (text, [mean and spread of its token log-probabilities])."""
    out = {}
    for path in sorted(folder.rglob("*.txt")):
        if any(part.startswith("logprobs") for part in path.relative_to(folder).parts):
            continue
        text = clean(path.read_text(errors="ignore")[:MAX_CHARS])
        if len(text) >= MIN_CHARS:
            lp = token_logprobs(path.parent / "logprobs" / f"{path.stem}-ada.txt")
            out[str(path.relative_to(folder))] = (text, [np.mean(lp), np.std(lp)])
    return out


def run(data: dict, toefl: list, seed: int, left_out: str | None) -> dict:
    rng = np.random.default_rng(seed)
    topics = [t for t in TOPICS if t != left_out]
    split = {}
    for t in TOPICS:
        ids = rng.permutation(sorted(data[t, "human"]))
        split[t] = {"train": ids[:N_TRAIN], "val": ids[N_TRAIN:N_TRAIN + N_VAL],
                    "test": ids[N_TRAIN + N_VAL:]}

    def rows(topics, part, sources, y):
        return [(*data[t, s][i], y, f"{t}/{i}") for t in topics for s in sources
                for i in split[t][part] if i in data[t, s]]

    # One GPT-3.5 answer per human one, its prompt drawn at random.
    train = rows(topics, "train", ["human"], 0)
    for t in topics:
        for i in split[t]["train"]:
            s = GPT[rng.integers(len(GPT))]
            if i in data[t, s]:
                train.append((*data[t, s][i], 1, f"{t}/{i}"))
    val = rows(topics, "val", ["human"], 0)

    def columns(part):
        texts, stats, y, groups = zip(*part)
        return list(texts), np.array(stats), np.array(y), np.array(groups)

    texts, stats, y, groups = columns(train)
    words = fit_tfidf(texts, y)
    lm = LogisticRegression(max_iter=1000).fit(stats, y)
    both = Combined().fit(texts, stats, y, groups)
    detectors = {"words": lambda t, s: words(t), "lm_statistics": lambda t, s: lm.decision_function(s),
                 "combined": both.score}

    seen = [left_out] if left_out else topics
    people = rows(seen, "test", ["human"], 0)
    tests = {f"new_topic/{left_out}": people + rows(seen, "test", GPT, 1)} if left_out else {
        "familiar": people + rows(seen, "test", GPT, 1),
        "new_ai": people + rows(seen, "test", ["claude"], 1)}
    out = {}
    v_texts, v_stats, v_y, _ = columns(val)
    for name, score in detectors.items():
        thr = threshold_at(v_y, score(v_texts, v_stats), 0.01)
        for test, part in tests.items():
            t_texts, t_stats, t_y, _ = columns(part)
            out[test, name] = report(t_y, score(t_texts, t_stats), thr)
        if not left_out:
            flagged = score([t for t, _ in toefl], np.array([s for _, s in toefl])) > thr
            out["toefl", name] = {"human_flagged_at_val_threshold": round(float(flagged.mean()), 4)}
    return out


def main() -> None:
    data = {(t, s): load(DATA / t / s) for t in TOPICS for s in ("human", "claude", *GPT)}
    toefl = list(load(DATA / "other" / "toefl91").values())
    jobs = [(seed, left_out) for seed in SEEDS for left_out in (None, *TOPICS)]
    runs = Parallel(n_jobs=-1)(delayed(run)(data, toefl, *job) for job in jobs)
    results = {"setup": {"train_assignments_per_topic": N_TRAIN, "validation": N_VAL,
                         "seeds": list(SEEDS), "toefl_essays": len(toefl)}}
    for key in dict.fromkeys(k for r in runs for k in r):  # mean over seeds
        found = [r[key] for r in runs if key in r]
        test, name = key
        results.setdefault(test, {})[name] = {
            m: round(float(np.mean([f[m] for f in found])), 4) for m in found[0]}
    (ROOT / "metrics_generalize.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
