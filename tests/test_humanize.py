import re

import numpy as np
import torch

from src.humanize import Humanizer, WordSwapper, faithful, interchangeable, most_human, swapped


class LM:
    """A stand-in language model that finds every word equally likely, except "odd"."""
    device, ids = "cpu", {}

    def tok(self, text, return_tensors=None, **_):
        spans = [m.span() for m in re.finditer(r"\w+|[^\w\s]", text)]
        ids = [self.ids.setdefault(text[a:b].lower(), len(self.ids)) for a, b in spans]
        if return_tensors:
            ids, spans = torch.tensor([ids]), torch.tensor([spans])
        return type("Encoding", (), {"input_ids": ids, "offset_mapping": spans})()

    def model(self, ids, attention_mask=None):
        logits = torch.zeros(*ids.shape, 100)
        if "odd" in self.ids:
            logits[..., self.ids["odd"]] = -50
        return type("Output", (), {"logits": logits})()


def swapper(synonyms, **limits):
    return WordSwapper(lambda w: synonyms.get(w, []), LM(), **limits)


def guide(texts):
    """An attacker's detector that dislikes three words."""
    return np.array([sum(w in t.lower() for w in ("splendid", "merry", "do not")) for t in texts], float)


def rewrite(w, text):
    return swapped(text, w.swaps(text, guide))


def test_swaps_the_words_the_guide_dislikes_and_nothing_else():
    w = swapper({"splendid": ["vital", "key"], "city": ["town"]})
    assert rewrite(w, "We think this is a splendid part of the city.") in (
        "We think this is a vital part of the city.", "We think this is a key part of the city.")


def test_keeps_names_and_the_right_article():
    w = swapper({"splendid": ["excellent"], "merry": ["lively"]})
    for text in ("This is a splendid day for the Merry team in the park.", "They read about merry Miami today."):
        assert rewrite(w, text) == text


def test_uses_contractions_and_keeps_capitals():
    text = "Here we go now, friends. Do not worry about it."
    assert rewrite(swapper({}, max_drop=10), text) == "Here we go now, friends. Don't worry about it."


def test_uses_plain_phrases_where_they_fit():
    w = swapper({}, max_drop=30)
    dislike = lambda some: np.array([len(t) for t in some], float)
    for text, plain in (("It is worth noting that cats sleep a lot.", "Cats sleep a lot."),
                        ("They ate, however, late.", "They ate, however, late."),
                        ("This is an essential step.", "This is an essential step.")):
        assert swapped(text, w.swaps(text, dislike)) == plain


def test_skips_a_swap_the_language_model_finds_unnatural():
    text = "We think this is a splendid part of the city."
    assert rewrite(swapper({"splendid": ["odd"]}), text) == text


def test_changes_no_more_than_one_word_in_eight():
    text = " ".join(["The splendid thing and the merry thing."] * 5)
    out = rewrite(swapper({"splendid": ["key"], "merry": ["lively"]}), text)
    assert sum(a != b for a, b in zip(text.split(), out.split())) == 5


def test_stops_at_the_fewest_edits_that_get_past():
    text = " ".join(["The splendid thing is here today."] * 6)
    count = lambda texts: np.array([t.count("splendid") for t in texts], float)
    out = Humanizer(swapper({"splendid": ["key"]}), guide, count, target=2).rewrite([text])[0]
    assert out.count("splendid") == 2 and out.count("key") == 4


def test_paraphrases_come_first_and_must_keep_names_and_numbers():
    text = "The splendid day was 4 May. It rained."
    h = Humanizer(swapper({"splendid": ["key"]}), guide, guide, target=0)
    assert h.rewrite([text], [[["The big day was 4 May."], []]]) == ["The big day was 4 May. It rained."]
    assert h.rewrite([text], [[["The big day was 5 May."], []]]) == ["The key day was 4 May. It rained."]
    assert not faithful("Ann met Bob in the park.", "Ann met someone in the park.")


def test_keeps_the_version_that_looks_most_human():
    versions = [["splendid and merry", "splendid", "merry and splendid"], ["plain", "merry"]]
    assert most_human(versions, guide) == ["splendid", "plain"]


def test_synonyms_share_a_sense_and_a_form():
    assert interchangeable("splendid", "excellent")
    assert not interchangeable("grew", "grow")
    assert not interchangeable("power", "electricity")
