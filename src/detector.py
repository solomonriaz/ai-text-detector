"""The detectors that learn from labelled text, and how they are scored.

`fit_tfidf` is the word model, and `WordStream` a version of it that can learn from
millions of excerpts. `Combined` stacks it with language-model
statistics: the two make different mistakes, so together they catch more.
"""

import numpy as np
from joblib import Parallel, delayed
from scipy.sparse import hstack, vstack
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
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


class WordStream:
    """Word 1-3-grams, punctuation included, and character 3-5-grams, like `fit_tfidf`.
    Hashing replaces its vocabulary, so it learns from a stream of excerpts of any length."""

    BITS, ALPHA = 22, 1e-8

    def __init__(self):
        kw = {"n_features": 2 ** self.BITS, "alternate_sign": False, "norm": None, "dtype": np.float32}
        self.vectorizers = [HashingVectorizer(ngram_range=(1, 3), token_pattern=r"(?u)\b\w+\b|[^\w\s]", **kw),
                            HashingVectorizer(analyzer="char_wb", ngram_range=(3, 5), **kw)]
        self.weights = None
        self.model = SGDClassifier(loss="log_loss", alpha=self.ALPHA, average=True, random_state=0)

    def _counts(self, texts):
        def count(v, part):
            x = v.transform(part)
            x.data = 1 + np.log(x.data)
            return x
        parts = [p for p in np.array_split(np.arange(len(texts)), 8) if len(p)]
        out = Parallel(n_jobs=4 if len(texts) > 200 else 1)(delayed(count)(v, [texts[i] for i in p]) for v in self.vectorizers for p in parts)
        return [vstack(out[:len(parts)]), vstack(out[len(parts):])]

    def learn(self, texts, y) -> None:
        counts = self._counts(texts)
        if self.weights is None:  # how rare each n-gram is, from the first excerpts
            self.weights = [TfidfTransformer().fit(x) for x in counts]
        x = hstack([w.transform(c) for w, c in zip(self.weights, counts)]).tocsr()
        self.model.partial_fit(x, y, classes=[0, 1])

    def score(self, texts) -> np.ndarray:
        texts = list(texts)
        return np.concatenate([
            self.model.decision_function(hstack([w.transform(c) for w, c in zip(
                self.weights, self._counts(texts[i:i + 5000]))]).tocsr()) for i in range(0, len(texts), 5000)])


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
