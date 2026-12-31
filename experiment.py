"""AI-text detection on HC3, attacked with a paraphrasing "humanizer",
then hardened with adversarial training.

    python scripts/download.py && python scripts/download_vectors.py
    python experiment.py

Steps:
1. Show HC3's spacing shortcut, then remove it from both classes.
2. Train detectors on clean text: a stylometric TF-IDF model and a
   zero-shot GPT-2 log-probability detector.
3. Paraphrase the test set's ChatGPT answers and measure how far
   detection falls.
4. Add paraphrased ChatGPT answers from *other* questions to training
   and measure how much detection recovers, and what it costs on human text.
5. Combine the word model with GPT-2's statistics, with and without those
   paraphrases in training.
6. Strengthen the attack (src/humanize.py): paraphrase each sentence several
   ways and choose among them, and among word swaps, until a detector is
   satisfied. "Blind" uses a detector the attacker trained on questions of its
   own, "open" the combined detector itself.

Paraphrases are cached in cache/. Writes metrics.json.
"""

import json
import pathlib
import random

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from src.detector import Combined, fit_tfidf, report, threshold_at
from src.text import clean

ROOT = pathlib.Path(__file__).resolve().parent
SEED = 11
N_TRAIN, N_VAL, N_TEST, N_ADV, N_ATTACKER = 4000, 1000, 1500, 1500, 1000
N_ATTACKED, N_WAYS = 300, 8  # answers the stronger humanizer rewrites, and paraphrases of each sentence
MIN_CHARS, MAX_CHARS = 200, 1500


def device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    return "cuda" if torch.cuda.is_available() else "cpu"


def cached(name: str, texts: list[str], fn) -> list[str]:
    path = ROOT / "cache" / f"{name}.json"
    if path.exists():
        data = json.loads(path.read_text())
        if len(data) == len(texts):
            return data
    path.parent.mkdir(exist_ok=True)
    out = fn(texts)
    path.write_text(json.dumps(out))
    return out


def split(rows: list[dict]):
    """Train, validation, test, extra and the attacker's (human answers, ChatGPT answers), and
    where the attacker's questions start. Split by question: no question is in two sets."""
    order = np.random.default_rng(SEED).permutation(len(rows))

    def take(n_each, start):
        human, ai, i = [], [], start
        while (len(human) < n_each or len(ai) < n_each) and i < len(order):
            r = rows[order[i]]
            i += 1
            h = [a for a in r["human_answers"] if MIN_CHARS <= len(a)]
            c = [a for a in r["chatgpt_answers"] if MIN_CHARS <= len(a)]
            if h and c:  # one of each per question keeps topics balanced
                if len(human) < n_each:
                    human.append(h[0][:MAX_CHARS])
                if len(ai) < n_each:
                    ai.append(c[0][:MAX_CHARS])
        return human, ai, i

    parts, used, pos = [], 0, 0
    for n_each in (N_TRAIN, N_VAL, N_TEST, N_ADV, N_ATTACKER):  # N_ADV: ChatGPT answers for adversarial training
        used = pos
        human, ai, pos = take(n_each, pos)
        parts.append((human, ai))
    return *parts, used


def main() -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    rows = [json.loads(l) for l in (ROOT / "data" / "hc3_all.jsonl").open()]
    (tr_h, tr_a), (va_h, va_a), (te_h, te_a), (_, adv_a), (at_h, at_a), pos = split(rows)
    y_tr = np.r_[np.zeros(len(tr_h)), np.ones(len(tr_a))]
    y_va = np.r_[np.zeros(len(va_h)), np.ones(len(va_a))]
    y_te = np.r_[np.zeros(len(te_h)), np.ones(len(te_a))]
    results = {"setup": {"train": len(y_tr), "validation": len(y_va), "test": len(y_te),
                         "adversarial_extra_ai": len(adv_a), "questions_used": int(pos),
                         "seed": SEED}}

    # 1. The shortcut: spaces before punctuation.
    def spacing(texts):
        return np.array([[t.count(" ,") + t.count(" .") + t.count(" !") + t.count(" ?"),
                          len(t)] for t in texts], float)
    lr = LogisticRegression(max_iter=1000).fit(spacing(tr_h + tr_a), y_tr)
    raw_s = lr.predict_proba(spacing(te_h + te_a))[:, 1]
    te_clean = [clean(t) for t in te_h + te_a]
    clean_s = lr.predict_proba(spacing(te_clean))[:, 1]
    results["shortcut_spacing_rule"] = {
        "roc_auc_raw_text": round(float(roc_auc_score(y_te, raw_s)), 4),
        "roc_auc_after_clean": round(float(roc_auc_score(y_te, clean_s)), 4)}

    tr = [clean(t) for t in tr_h + tr_a]
    va = [clean(t) for t in va_h + va_a]
    te = te_clean
    te_h_c, te_a_c = te[:len(te_h)], te[len(te_h):]
    results["length_only_baseline_roc_auc"] = round(float(roc_auc_score(
        y_te, LogisticRegression().fit(np.c_[[len(t) for t in tr]], y_tr)
        .predict_proba(np.c_[[len(t) for t in te]])[:, 1])), 4)

    # 2a. Stylometric detector.
    tfidf = fit_tfidf(tr, y_tr)
    thr_tfidf = threshold_at(y_va, tfidf(va), 0.01)

    # 2b. Zero-shot GPT-2 detector (log-prob and log-rank; a tiny logistic
    # layer on 3 numbers, fitted on the training set).
    dev = device()
    from src.perplexity import Scorer
    scorer = Scorer(dev)
    F_tr, F_va, F_te = scorer.features(tr), scorer.features(va), scorer.features(te)
    ppl = LogisticRegression(max_iter=1000).fit(F_tr[:, :3], y_tr)
    ppl_score = lambda F: ppl.predict_proba(F[:, :3])[:, 1]
    thr_ppl = threshold_at(y_va, ppl_score(F_va), 0.01)

    results["clean_test"] = {"tfidf": report(y_te, tfidf(te), thr_tfidf),
                             "gpt2_logprob": report(y_te, ppl_score(F_te), thr_ppl)}
    print(json.dumps(results, indent=2), flush=True)

    # 3. Attack: paraphrase the test set's ChatGPT answers.
    from src.paraphrase import Paraphraser
    para = Paraphraser(dev)
    te_a_para = cached("test_ai_paraphrased", te_a_c, para.rewrite)
    attacked = te_h_c + te_a_para
    F_attacked = np.r_[F_te[:len(te_h_c)], scorer.features(te_a_para)]
    results["paraphrased_test"] = {"tfidf": report(y_te, tfidf(attacked), thr_tfidf),
                                   "gpt2_logprob": report(y_te, ppl_score(F_attacked), thr_ppl)}
    print(json.dumps(results["paraphrased_test"], indent=2), flush=True)

    # 4. Hardening: paraphrased ChatGPT answers from other questions join training.
    adv_para = cached("train_ai_paraphrased", [clean(t) for t in adv_a], para.rewrite)
    tr2 = tr + adv_para
    y_tr2 = np.r_[y_tr, np.ones(len(adv_para))]
    hard = fit_tfidf(tr2, y_tr2)
    thr_hard = threshold_at(y_va, hard(va), 0.01)
    results["hardened_tfidf"] = {"clean_test": report(y_te, hard(te), thr_hard),
                                 "paraphrased_test": report(y_te, hard(attacked), thr_hard)}
    # Equal-size control: the same number of extra *unparaphrased* answers,
    # to separate "more data" from "paraphrase data".
    tr3 = tr + [clean(t) for t in adv_a]
    more = fit_tfidf(tr3, y_tr2)
    thr_more = threshold_at(y_va, more(va), 0.01)
    results["control_more_clean_data_tfidf"] = {
        "clean_test": report(y_te, more(te), thr_more),
        "paraphrased_test": report(y_te, more(attacked), thr_more)}

    # 5. The word model and all of GPT-2's statistics, stacked. Each question's
    # two answers share a group, and so does each extra paraphrase.
    question = np.r_[np.arange(len(tr_h)), np.arange(len(tr_a))]
    F_adv = scorer.features(adv_para)
    detectors = {"tfidf": (lambda t, F: tfidf(t), thr_tfidf),
                 "gpt2_logprob": (lambda t, F: ppl_score(F), thr_ppl),
                 "hardened_tfidf": (lambda t, F: hard(t), thr_hard)}
    for name, texts, stats, y, groups in [
            ("combined", tr, F_tr, y_tr, question),
            ("combined_hardened", tr2, np.r_[F_tr, F_adv], y_tr2,
             np.r_[question, len(tr_h) + np.arange(len(adv_para))])]:
        both = Combined().fit(texts, stats, y, groups)
        thr_both = threshold_at(y_va, both.score(va, F_va), 0.01)
        results[name] = {
            "clean_test": report(y_te, both.score(te, F_te), thr_both),
            "paraphrased_test": report(y_te, both.score(attacked, F_attacked), thr_both)}
        detectors[name] = (both.score, thr_both)

    # 6. The stronger humanizer, on part of the test set because it is slow.
    from src.humanize import Humanizer, Synonyms, WordSwapper
    some = te_a_c[:N_ATTACKED]
    ways = cached("test_ai_alternatives", some, lambda t: para.alternatives(t, N_WAYS))
    held = N_ATTACKER // 4  # the attacker's own human texts, to see where human scores lie
    at, y_at = [clean(t) for t in at_h[held:] + at_a[held:]], np.repeat([0, 1], N_ATTACKER - held)
    own = Combined().fit(at, scorer.features(at), y_at, np.tile(np.arange(N_ATTACKER - held), 2))
    combined, thr_combined = detectors["combined"]
    swapper = WordSwapper(Synonyms(), scorer)
    own_score = lambda t: own.score(t, scorer.features(t))
    blind = Humanizer(swapper, fit_tfidf(at, y_at), own_score,
                      float(np.median(own_score([clean(t) for t in at_h[:held]]))))
    open_ = Humanizer(swapper, tfidf, lambda t: combined(t, scorer.features(t)), thr_combined)
    results["stronger_humanizer_ai_caught"] = {}
    for attack, texts in [("none", some), ("one_paraphrase", te_a_para[:N_ATTACKED]),
                          ("blind", cached("test_ai_blind", some, lambda t: blind.rewrite(t, ways))),
                          ("open", cached("test_ai_open", some, lambda t: open_.rewrite(t, ways)))]:
        F = scorer.features(texts)
        results["stronger_humanizer_ai_caught"][attack] = {
            name: round(float((score(texts, F) > thr).mean()), 4) for name, (score, thr) in detectors.items()}

    # How much did the paraphraser change the text? (word overlap)
    def overlap(a, b):
        wa, wb = set(a.lower().split()), set(b.lower().split())
        return len(wa & wb) / max(len(wa | wb), 1)
    results["paraphrase_word_jaccard_mean"] = round(float(np.mean(
        [overlap(a, b) for a, b in zip(te_a_c, te_a_para)])), 3)
    (ROOT / "metrics.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
