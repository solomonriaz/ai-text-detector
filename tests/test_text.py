from src.text import clean, sentences


def test_clean_removes_tokenisation_spacing():
    raw = "Melanin ! It was hot , and it does n't matter ( mostly ) ."
    assert clean(raw) == "Melanin! It was hot, and it doesn't matter (mostly)."


def test_clean_leaves_normal_text_alone():
    s = "The iris contains two pigments: melanin and lipochrome. It's simple."
    assert clean(s) == s


def test_sentences():
    assert sentences("One. Two? Three! four") == ["One.", "Two?", "Three! four"]
