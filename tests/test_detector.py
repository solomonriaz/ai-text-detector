import numpy as np
import torch

from generalize import token_logprobs
from src import detector
from src.detector import Combined, threshold_at
from src.perplexity import token_stats


def test_threshold_flags_at_most_the_target_share_of_humans():
    y = np.r_[np.zeros(200), np.ones(50)]
    s = np.r_[np.arange(200), np.full(50, 500)].astype(float)
    assert (s[y == 0] > threshold_at(y, s, 0.01)).sum() == 2


def test_token_stats_match_a_worked_example():
    # Two tokens, each predicted at 3/4 against 1/4; the text takes one of each.
    logits = torch.log(torch.tensor([[0.75, 0.25], [0.75, 0.25]]))
    mean_lp, mean_log_rank, _, entropy, curvature = token_stats(logits, torch.tensor([0, 1]))
    a, b = np.log(0.75), np.log(0.25)
    expected = 0.75 * a + 0.25 * b
    variance = 0.75 * a**2 + 0.25 * b**2 - expected**2
    assert np.isclose(mean_lp, (a + b) / 2)
    assert np.isclose(mean_log_rank, np.log(2) / 2)
    assert np.isclose(entropy, -expected)
    assert np.isclose(curvature, (a + b - 2 * expected) / np.sqrt(2 * variance))


def test_combined_scores_training_texts_only_with_folds_that_never_saw_their_question(monkeypatch):
    seen = []

    def spy(texts, y):
        def score(held):
            seen.append((set(texts), set(held)))
            return np.zeros(len(held))
        return score

    monkeypatch.setattr(detector, "fit_tfidf", spy)
    question = np.r_[np.arange(10), np.arange(10)]
    texts = [f"{who} {q}" for who, q in zip(["human"] * 10 + ["ai"] * 10, question)]
    y = np.r_[np.zeros(10), np.ones(10)]
    Combined().fit(texts, y[:, None], y, question)
    assert len(seen) == 5
    for trained_on, held in seen:
        assert not {t.split()[1] for t in trained_on} & {t.split()[1] for t in held}


def test_combined_uses_both_signals():
    # Words separate one half of the questions, the statistic the other half.
    rng = np.random.default_rng(0)
    n = 200
    y = np.r_[np.zeros(n), np.ones(n)]
    by_words = np.tile(np.arange(n) % 2 == 0, 2)
    texts = [("moreover indeed" if a and w else "well anyway" if w else "the same text") for a, w in zip(y, by_words)]
    stats = np.where(by_words, 0, 2 * y - 1)[:, None] + rng.normal(0, 0.1, (2 * n, 1))
    s = Combined().fit(texts, stats, y, np.tile(np.arange(n), 2)).score(texts, stats)
    assert ((s > 0) == (y == 1)).mean() > 0.99


def test_token_logprobs_reads_tokens_that_hold_a_line_break(tmp_path):
    path = tmp_path / "1-ada.txt"
    path.write_text("The 2.5\n\n 1.0\nĠcat 0.5\n")
    assert token_logprobs(path) == [-2.5, -1.0, -0.5]
