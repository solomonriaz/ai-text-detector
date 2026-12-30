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


# Marks that show how a text was typed, tokenised or exported, not who wrote it.
# In newer.py's training texts each of these gave one side away.
_TYPOGRAPHY = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u2013": "-",
                             "\u2014": " -- ", "\u2026": "...", "\u200b": ""})
_MARKDOWN = [
    (re.compile(r"```.*?```", re.S), " "),                                  # code blocks
    (re.compile(r"``\s*(.*?)\s*''", re.S), r'"\1"'),                        # ``old quotes''
    (re.compile(r"``\s*|(?<=\S)\s*''"), '"'),
    (re.compile(r"\\n"), " "),                                              # a line break spelled out
    (re.compile(r"\\([^\w\s])"), r"\1"),                                    # \*escaped marks\*
    (re.compile(r"\[([^\]]+)\]\([^)]+\)"), r"\1"),                         # [links](...)
    (re.compile(r"(https?://|www\.)\S+|\bURL_\d+"), " "),
    (re.compile(r"\[\d+(?:\s?[,-]\s?\d+)*\]"), " "),                       # [12], a reference
    (re.compile("[\u2600-\u27bf\ufe0f\u200d\U0001f000-\U0001faff]"), " "),   # emoji
    (re.compile(r"^\s{0,3}#{1,6}\s+.*$", re.M), " "),                       # headings
    (re.compile(r"\*\*(.+?)\*\*", re.S), r"\1"),                           # **bold**
    (re.compile(r"(?<!\w)[*_](\S.*?\S|\S)[*_](?!\w)"), r"\1"),             # *italics*
    (re.compile(r"`([^`\n]+)`"), r"\1"),                                   # `code`
    (re.compile(r"`"), "'"),
    (re.compile(r"^\s*([-*+\u2022\u25cf]|\d+[.)])\s+", re.M), ""),         # list markers
    (re.compile(r"^\s*([-*_]\s*){3,}$", re.M), " "),                       # rules
    (re.compile(r"^\s*>\s?", re.M), ""),                                   # quotes
    (re.compile(r"(?<!\S)[*_~|#=\\]+(?!\S)"), " "),                        # marks on their own
    (re.compile(r"\*"), ""),
    (re.compile(r"(?<=[a-z]{2}[.!?])(?=[A-Z][a-z])"), " "),                # "one.Two"
]


def _close_up(text: str) -> str:
    """'he said " no " twice' -> 'he said "no" twice'"""
    parts = text.split('"')
    for i in range(1, len(parts) - (len(parts) % 2 == 0), 2):  # inside quotation marks, if they come in pairs
        parts[i] = parts[i].strip() or parts[i]
    return '"'.join(parts)


def plain(text: str) -> str:
    """`clean`, after removing Markdown and all marks that come from the keyboard, the
    website or the data set. AIs answer in Markdown and people's texts are often plain
    or badly converted, which would be more shortcuts."""
    text = text.translate(_TYPOGRAPHY)
    for pattern, repl in _MARKDOWN:
        text = pattern.sub(repl, text)
    return _close_up(clean(text))


def whole(text: str, most: int = 400) -> str:
    """Without the broken sentence a text may start or end with, if that is all it costs."""
    if text[:1].islower():
        first = re.search(r"[.!?][\"')\]]*\s+(?=[A-Z\"'(])", text[:most])
        text = text[first.end():] if first else text
    if not re.search(r"[.!?:][\"')\]]*$", text):
        ends = [m.end() for m in re.finditer(r"[.!?][\"')\]]*(?=\s)", text)]
        text = text[:ends[-1]] if ends and len(text) - ends[-1] < most else text
    return text


def sentences(text: str) -> list[str]:
    """Split on sentence-ending punctuation followed by a space."""
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])", text.strip())
    return [p for p in parts if p]
