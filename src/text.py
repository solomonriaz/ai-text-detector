"""Undo HC3's tokenisation artefacts so a detector cannot use them.

Many human answers in HC3 were stored tokenised ("today , and it was
hot ."), while ChatGPT answers were not. A detector trained on raw text
can tell them apart by spacing alone. `clean` applies the same
normalisation to both classes.
"""

import re

_RULES = [
    (re.compile(r"\s+([.,!?;:%)\]}])"), r"\1"),        # "word ." -> "word."
    (re.compile(r"([(\[{$])\s+"), r"\1"),              # "( word" -> "(word"
    (re.compile(r"\s+(n't|'s|'re|'ve|'m|'ll|'d)\b", re.I), r"\1"),  # "do n't" -> "don't"
    (re.compile(r"\s+'\s+"), "'"),                     # "it ' s" -> "it's"
    (re.compile(r"\s*-\s*-\s*"), " -- "),
    (re.compile(r"\s+"), " "),
]


def clean(text: str) -> str:
    text = text.replace(" ", " ")
    for pattern, repl in _RULES:
        text = pattern.sub(repl, text)
    return text.strip()


def sentences(text: str) -> list[str]:
    """Split on sentence-ending punctuation followed by a space."""
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])", text.strip())
    return [p for p in parts if p]
