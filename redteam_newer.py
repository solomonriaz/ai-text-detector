"""Attack the detector of newer.py with this repository's own humanizer
(src/humanize.py), then train it on what gets through.

    python scripts/download_vectors.py      # and everything in newer.py's list
    for n in 0 1 2 3; do python redteam_newer.py rewrite $n; done
    python redteam_newer.py attack && python redteam_newer.py study
    for part in words electra roberta deberta; do python redteam_newer.py harden $part; done
    python redteam_newer.py join && python redteam_newer.py attack again
    python redteam_newer.py report

Two groups of AI texts are rewritten, none of them trained on:
- stored: 48 texts by GPT-3.5 with attacks/llm_alternatives.json, up to three rewrites of
          each sentence by a large language model. redteam.py uses the same ones
- recent: 100 texts by AIs of 2025 and 2026, with two rewrites of each sentence by a small
          open model (src/rewrite.py)

Attacks:
- one rewrite: every sentence in its last, most relaxed version, with no detector involved
- open:        src/humanize.py against the detector itself, which anyone can run
- open again:  the same, against the detector after it was trained on rewrites

For that training the small open model rewrites 800 other AI texts. The versions the
detector misses are drawn four times as often as the ones it catches. The word model
starts over with them, and the neural models go on from where they were.
Writes metrics_redteam_newer.json, and what the extra training does to newer.py's tests to
metrics_newer_hardened.json.
"""

import difflib
import json
import sys

import numpy as np
import pandas as pd

import newer
from experiment import device
from src.humanize import Humanizer, Synonyms, WordSwapper, faithful
from src.perplexity import Scorer
from src.text import sentences

HARDENED = newer.MODELS / "hardened"
OUT = newer.ROOT / "cache" / "redteam_newer"
RECENT = ["chat", "paired", "stories"]
SEED, SHARDS, N_RECENT, N_LEARNED, MAX_CHARS = 11, 4, 100, 800, 1500
REWRITTEN_SHARE = 0.3  # of the AI excerpts in the extra training
MORE = (12_000, 1e-5)  # excerpts and learning rate for the neural models


def opening(text: str) -> str:
    """Whole sentences from the start of the text, up to MAX_CHARS."""
    kept = ""
    for s in sentences(text):
        if kept and len(kept) + len(s) >= MAX_CHARS:
            break
        kept = f"{kept} {s}".strip()
    return kept[:MAX_CHARS]


def targets() -> pd.DataFrame:
    """The texts to rewrite with the small model: some to test on, then some to learn from."""
    d = pd.read_parquet(newer.DATA / "train.parquet")
    d = d[(d.label == 1) & (d.source != "hc3_para")]
    held = d[(d.part == "check") & d.source.isin(RECENT)]
    held = held.sample(frac=1, random_state=SEED).groupby("source").head(N_RECENT // len(RECENT) + 1).head(N_RECENT)
    learned = d[d.part == "train"].sample(frac=1, random_state=SEED).groupby("source")
    learned = learned.head(N_LEARNED // d.source.nunique() + 1)
    out = pd.concat([held.assign(group="recent"), learned.assign(group="learned")], ignore_index=True)
    out["text"] = out.text.map(opening)
    return out[["group", "source", "model", "doc", "text"]]


def rewrite(shard: int) -> None:
    from src.rewrite import Rewriter
    d = targets().iloc[shard::SHARDS]
    OUT.mkdir(parents=True, exist_ok=True)
    d.assign(ways=[json.dumps(w) for w in Rewriter(device()).alternatives(list(d.text))]).to_parquet(
        OUT / f"rewrites{shard}.parquet")


def rewrites(group: str) -> pd.DataFrame:
    d = pd.concat([pd.read_parquet(OUT / f"rewrites{n}.parquet") for n in range(SHARDS)]).sort_index()
    d = d[d.group == group].reset_index(drop=True)
    d["ways"] = [[[w for w in some if faithful(s, w)] for s, some in zip(sentences(t), json.loads(ways))]
                 for t, ways in zip(d.text, d.ways)]
    return d


def stored() -> pd.DataFrame:
    """The 48 texts with rewrites by a large language model, cut as redteam.py cut them."""
    from generalize import DATA, TOPICS, load
    ways = json.loads((newer.ROOT / "attacks" / "llm_alternatives.json").read_text())
    data = {t: load(DATA / t / "gpt") for t in TOPICS}
    texts = [data[topic][name][0] for topic, name in (k.split("/", 1) for k in ways)]
    return pd.DataFrame({"group": "stored", "source": "ghostbuster", "model": "gpt-3.5-turbo", "doc": list(ways),
                         "text": texts, "ways": [w + [[]] for w in ways.values()]})  # the last sentence is cut off


def version(text: str, ways: list[list[str]], n: int, keep=lambda i: False) -> str:
    """The text with its sentences in their n-th rewrite, or the last one they have."""
    return " ".join(s if keep(i) or not some else some[min(n, len(some) - 1)]
                    for i, (s, some) in enumerate(zip(sentences(text), ways)))


def attack(again: bool) -> None:
    score, words = newer.load(HARDENED if again else newer.MODELS)
    attacker = Humanizer(WordSwapper(Synonyms(), Scorer(device())), words, score, 0.0)
    d = pd.concat([stored(), rewrites("recent")], ignore_index=True)
    name = "open_again" if again else "open"
    new = []
    for i, (text, ways) in enumerate(zip(d.text, d.ways)):
        new += attacker.rewrite([text], [ways])
        print(f"{i + 1}/{len(d)}", flush=True)
    d[name] = new
    if not again:
        d["none"], d["one_rewrite"] = d.text, [version(t, w, 9) for t, w in zip(d.text, d.ways)]
    d.drop(columns=["ways", "text"]).to_parquet(OUT / f"{name}.parquet")


def lessons() -> pd.DataFrame:
    """Rewritten versions of AI texts: each sentence once in both styles, and half of them."""
    rng = np.random.default_rng(SEED)
    rows = []
    for r in rewrites("learned").itertuples():
        for n in range(2):
            half = rng.random(len(r.ways)) < 0.5
            rows += [(version(r.text, r.ways, n), r.doc), (version(r.text, r.ways, n, lambda i: half[i]), r.doc)]
    return pd.DataFrame(rows, columns=["text", "doc"]).drop_duplicates("text")


def study() -> None:
    """Score the lessons, to see which of them get past."""
    d = lessons()
    d["past"] = newer.load()[0](list(d.text)) <= 0
    print(f"{d.past.mean():.1%} of {len(d)} rewrites get past")
    d.to_parquet(OUT / "lessons.parquet")


def harden(part: str) -> None:
    d = pd.read_parquet(newer.DATA / "train.parquet")
    d = d[d.part == "train"].reset_index(drop=True)
    new = pd.read_parquet(OUT / "lessons.parquet")
    p, extra = newer.draw_weights(d), np.where(new.past, 4.0, 1.0)
    p[d.label == 1] *= 1 - REWRITTEN_SHARE
    p = np.r_[p, extra / extra.sum() * REWRITTEN_SHARE / 2]
    both = pd.concat([d[["text", "label"]], new[["text"]].assign(label=1)], ignore_index=True)
    newer.learn(part, both, p, HARDENED, None if part == "words" else MORE)
    newer.score(part, HARDENED)


def report() -> None:
    d = pd.read_parquet(OUT / "open.parquet")
    d["open_again"] = pd.read_parquet(OUT / "open_again.parquet").open_again
    detectors = {"trained": newer.load()[0], "hardened": newer.load(HARDENED)[0]}
    results = {"setup": {"learned_from": int(len(pd.read_parquet(OUT / "lessons.parquet"))),
                         "learned_from_that_got_past": int(pd.read_parquet(OUT / "lessons.parquet").past.sum())}}
    for group, g in d.groupby("group"):
        results[group] = {"texts": len(g)}
        for how in ("none", "one_rewrite", "open", "open_again"):
            alike = [difflib.SequenceMatcher(None, a.split(), b.split(), autojunk=False).ratio()
                     for a, b in zip(g.none, g[how])]
            results[group][how] = {f"past_{n}": round(float((f(list(g[how])) <= 0).mean()), 4)
                                   for n, f in detectors.items()} | {"same_words": round(float(np.mean(alike)), 4)}
    (newer.ROOT / "metrics_redteam_newer.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    match sys.argv[1:]:
        case ["rewrite", n] if n.isdigit() and int(n) < SHARDS:
            rewrite(int(n))
        case ["attack"]:
            attack(again=False)
        case ["study"]:
            study()
        case ["harden", part] if part in newer.PARTS:
            harden(part)
        case ["join"]:
            newer.test(HARDENED, "metrics_newer_hardened.json")
        case ["attack", "again"]:
            attack(again=True)
        case ["report"]:
            report()
        case _:
            sys.exit(__doc__)
