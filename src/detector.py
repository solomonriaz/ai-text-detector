"""The detectors that learn from labelled text, and how they are scored.

`fit_tfidf` is the word model. `Combined` stacks it with language-model
statistics: the two make different mistakes, so together they catch more.
"""

import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def fit_tfidf(texts, y):
    """Word 1-2-grams and character 3-5-grams into logistic regression.
    Returns a function from texts to log-odds of being AI-written."""
    w = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=200_000)
    c = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True,
                        max_features=200_000)
    X = hstack([w.fit_transform(texts), c.fit_transform(texts)]).tocsr()
    m = LogisticRegression(max_iter=4000).fit(X, y)
    return lambda t: m.decision_function(hstack([w.transform(t), c.transform(t)]).tocsr())


class Combined:
    """Word model and language-model statistics, joined by a small logistic layer.

    The layer is fitted on out-of-fold word scores: a word model scores its
    own training texts far too confidently, and the layer would learn to trust
    it alone. `groups` keeps answers to one question in the same fold.
    """

    def __init__(self, folds: int = 5):
        self.folds = folds

    def fit(self, texts, stats, y, groups):
        texts, y = list(texts), np.asarray(y)
        words = np.zeros(len(texts))
        for tr, held in GroupKFold(self.folds).split(texts, y, groups):
            fold = fit_tfidf([texts[i] for i in tr], y[tr])
            words[held] = fold([texts[i] for i in held])
        self.words = fit_tfidf(texts, y)
        self.layer = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
        self.layer.fit(np.c_[words, stats], y)
        return self

    def score(self, texts, stats):
        return self.layer.decision_function(np.c_[self.words(texts), stats])


def threshold_at(y, s, fpr_target) -> float:
    """Score above which at most fpr_target of human texts fall (from validation)."""
    human = np.sort(s[y == 0])
    return float(human[int(np.ceil((1 - fpr_target) * len(human))) - 1])


def report(y, s, thr) -> dict:
    flagged = s > thr
    return {"roc_auc": round(float(roc_auc_score(y, s)), 4),
            "ai_caught_at_val_threshold": round(float(flagged[y == 1].mean()), 4),
            "human_flagged_at_val_threshold": round(float(flagged[y == 0].mean()), 4)}
