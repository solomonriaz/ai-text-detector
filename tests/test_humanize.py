import re

import numpy as np
import torch

from src.humanize import WordSwapper, interchangeable, most_human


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
    return np.array([sum(w in t.lower() for w in ("crucial", "vibrant", "do not")) for t in texts], float)


def test_swaps_the_words_the_guide_dislikes_and_nothing_else():
    w = swapper({"crucial": ["vital", "key"], "city": ["town"]})
    assert w.rewrite(["We think this is a crucial part of the city."], guide)[0] in (
        "We think this is a vital part of the city.", "We think this is a key part of the city.")


def test_keeps_names_and_the_right_article():
    w = swapper({"crucial": ["essential"], "vibrant": ["lively"]})
    text = "This is a crucial day for the Vibrant team in the park."
    assert w.rewrite([text], guide) == [text]


def test_uses_contractions_and_keeps_capitals():
    text = "Here we go now, friends. Do not worry about it."
    assert swapper({}, max_drop=10).rewrite([text], guide) == ["Here we go now, friends. Don't worry about it."]


def test_skips_a_swap_the_language_model_finds_unnatural():
    text = "We think this is a crucial part of the city."
    assert swapper({"crucial": ["odd"]}).rewrite([text], guide) == [text]


def test_changes_no_more_than_the_allowed_share():
    text = " ".join(["The crucial thing and the vibrant thing."] * 5)
    out = swapper({"crucial": ["key"], "vibrant": ["lively"]}, max_share=0.1).rewrite([text], guide)[0]
    assert sum(a != b for a, b in zip(text.split(), out.split())) == 3


def test_keeps_the_version_that_looks_most_human():
    versions = [["crucial and vibrant", "crucial", "vibrant and crucial"], ["plain", "vibrant"]]
    assert most_human(versions, guide) == ["crucial", "plain"]


def test_synonyms_share_a_sense_and_a_form():
    assert interchangeable("crucial", "essential")
    assert not interchangeable("grew", "grow")
    assert not interchangeable("power", "electricity")
