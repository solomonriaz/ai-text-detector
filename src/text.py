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


# Marks that show how a text was typed or exported, not who wrote it.
_TYPOGRAPHY = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u2013": "-",
                             "\u2026": "...", "\u200b": ""})
_MARKDOWN = [
    (re.compile(r"```.*?```", re.S), " "),                                  # code blocks
    (re.compile(r"^\s{0,3}#{1,6}\s+.*$", re.M), " "),                       # headings
    (re.compile(r"\*\*(.+?)\*\*", re.S), r"\1"),                           # **bold**
    (re.compile(r"(?<!\w)[*_](\S.*?\S|\S)[*_](?!\w)"), r"\1"),             # *italics*
    (re.compile(r"^\s*([-*+]|\d+[.)])\s+", re.M), ""),                     # list markers
    (re.compile(r"\[([^\]]+)\]\([^)]+\)"), r"\1"),                         # [links](...)
    (re.compile(r"^\s*([-*_]\s*){3,}$", re.M), " "),                       # rules
    (re.compile(r"^\s*>\s?", re.M), ""),                                   # quotes
]


def plain(text: str) -> str:
    """`clean`, after removing Markdown and curly quotes. AIs answer in Markdown
    and people's texts are often plain, which would be another shortcut."""
    text = text.translate(_TYPOGRAPHY)
    for pattern, repl in _MARKDOWN:
        text = pattern.sub(repl, text)
    return clean(text)


def sentences(text: str) -> list[str]:
    """Split on sentence-ending punctuation followed by a space."""
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])", text.strip())
    return [p for p in parts if p]
