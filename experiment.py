"""AI-text detection on HC3, attacked with a paraphrasing "humanizer",
then hardened with adversarial training.

    python scripts/download.py && python experiment.py

Steps:
1. Show HC3's spacing shortcut, then remove it from both classes.
2. Train detectors on clean text: a stylometric TF-IDF model and a
   zero-shot GPT-2 log-probability detector.
3. Paraphrase the test set's ChatGPT answers and measure how far
   detection falls.
4. Add paraphrased ChatGPT answers from *other* questions to training
   and measure how much detection recovers, and what it costs on human text.

Paraphrases are cached in cache/. Writes metrics.json.
"""

import json
import pathlib
import random

import numpy as np
import torch
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve

from src.text import clean

ROOT = pathlib.Path(__file__).resolve().parent
SEED = 11
N_TRAIN, N_VAL, N_TEST, N_ADV = 4000, 1000, 1500, 1500
MIN_CHARS, MAX_CHARS = 200, 1500


def device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    return "cuda" if torch.cuda.is_available() else "cpu"


def tpr_at(y, s, fpr_target) -> float:
    fpr, tpr, _ = roc_curve(y, s)
    return float(np.interp(fpr_target, fpr, tpr))


def threshold_at(y, s, fpr_target) -> float:
    """Score above which at most fpr_target of human texts fall (from validation)."""
    human = np.sort(s[y == 0])
    return float(human[int(np.ceil((1 - fpr_target) * len(human))) - 1])


def report(y, s, thr) -> dict:
    flagged = s > thr
    return {"roc_auc": round(float(roc_auc_score(y, s)), 4),
            "ai_caught_at_val_threshold": round(float(flagged[y == 1].mean()), 4),
            "human_flagged_at_val_threshold": round(float(flagged[y == 0].mean()), 4)}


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


def main() -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    rows = [json.loads(l) for l in (ROOT / "data" / "hc3_all.jsonl").open()]
    rng = np.random.default_rng(SEED)
    order = rng.permutation(len(rows))  # split by question: no question in two sets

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

    tr_h, tr_a, pos = take(N_TRAIN, 0)
    va_h, va_a, pos = take(N_VAL, pos)
    te_h, te_a, pos = take(N_TEST, pos)
    _, adv_a, pos = take(N_ADV, pos)  # extra ChatGPT answers for adversarial training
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
    def fit_tfidf(texts, y):
        w = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=200_000)
        c = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True,
                            max_features=200_000)
        X = hstack([w.fit_transform(texts), c.fit_transform(texts)]).tocsr()
        m = LogisticRegression(max_iter=4000).fit(X, y)
        return lambda t: m.predict_proba(hstack([w.transform(t), c.transform(t)]).tocsr())[:, 1]

    tfidf = fit_tfidf(tr, y_tr)
    thr_tfidf = threshold_at(y_va, tfidf(va), 0.01)

    # 2b. Zero-shot GPT-2 detector (log-prob and log-rank; a tiny logistic
    # layer on 3 numbers, fitted on the training set).
    dev = device()
    from src.perplexity import Scorer
    scorer = Scorer(dev)
    F_tr, F_va = scorer.features(tr), scorer.features(va)
    ppl = LogisticRegression(max_iter=1000).fit(F_tr, y_tr)
    ppl_score = lambda t: ppl.predict_proba(scorer.features(t))[:, 1]
    thr_ppl = threshold_at(y_va, ppl.predict_proba(F_va)[:, 1], 0.01)

    results["clean_test"] = {"tfidf": report(y_te, tfidf(te), thr_tfidf),
                             "gpt2_logprob": report(y_te, ppl_score(te), thr_ppl)}
    print(json.dumps(results, indent=2), flush=True)

    # 3. Attack: paraphrase the test set's ChatGPT answers.
    from src.paraphrase import Paraphraser
    para = Paraphraser(dev)
    te_a_para = cached("test_ai_paraphrased", te_a_c, para.rewrite)
    attacked = te_h_c + te_a_para
    results["paraphrased_test"] = {"tfidf": report(y_te, tfidf(attacked), thr_tfidf),
                                   "gpt2_logprob": report(y_te, ppl_score(attacked), thr_ppl)}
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
