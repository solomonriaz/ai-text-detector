"""Can the detector keep up with the AIs of 2025 and 2026, and with GPTZero?

    python scripts/download.py && python scripts/download_ghostbuster.py
    python experiment.py                    # for the paraphrases it caches
    python scripts/download_newer.py
    python newer.py train words && python newer.py train neural && python newer.py test

HC3 and Ghostbuster hold early ChatGPT, GPT-3.5 and an early Claude. This trains on
about 100 AI models and many kinds of human writing instead (scripts/download_newer.py
says where they come from), and joins two detectors:
- words:  the word model of src/detector.py, on four million excerpts
- neural: a small pretrained language model (src/neural.py), fine-tuned

A two-number logistic layer joins them. It and the threshold, which flags 1% of
people's texts, are set on texts held out of training, never on the tests.

The tests come from other people's studies, and four of the five carry GPTZero's own
verdict on every text, so both are scored on the same texts. Writes metrics_newer.json.
"""

import json
import pathlib
import pickle
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.detector import WordStream, threshold_at

ROOT = pathlib.Path(__file__).resolve().parent
DATA, MODELS = ROOT / "data" / "newer", ROOT / "models" / "newer"
FALSE_POSITIVES = 0.01
DETECTORS = ("words", "neural", "combined")
# How often each source is drawn in training: people first, then AI, half of the excerpts each.
MIX = ({"paired": .24, "continued": .16, "web": .28, "news": .08, "reddit_stories": .10, "ghostbuster": .14, "hc3": .06},
       {"paired": .24, "continued": .24, "chat": .20, "stories": .16, "ghostbuster": .16, "hc3": .04, "hc3_para": .06})
WORD_EXCERPTS, WORD_BATCH = 4_000_000, 20_000
NEURAL_EXCERPTS = 80_000


def draw_weights(d: pd.DataFrame) -> np.ndarray:
    """The chance of drawing each text, so that sources come up as MIX says."""
    w = np.zeros(len(d))
    for label, mix in enumerate(MIX):
        side = (d.label == label).to_numpy()
        for source, share in mix.items():
            rows = side & (d.source == source).to_numpy()
            w[rows] = share / max(rows.sum(), 1)
        w[side] /= 2 * w[side].sum()
    return w


def excerpt(text: str, rng: np.random.Generator) -> str:
    """500 to 3,000 characters from anywhere in the text, starting at a sentence."""
    if len(text) < 700:
        return text
    start = int(rng.integers(0, len(text) - 500))
    stop = text.find(". ", start)
    if 0 < stop - start < 400:
        start = stop + 2
    return text[start:start + int(rng.integers(500, 3000))]


def train(which: str) -> None:
    d = pd.read_parquet(DATA / "train.parquet")
    d = d[d.part == "train"].reset_index(drop=True)
    texts, y, p, rng = d.text.to_numpy(), d.label.to_numpy(), draw_weights(d), np.random.default_rng(0)
    MODELS.mkdir(parents=True, exist_ok=True)
    if which == "words":
        model = WordStream()
        for n in range(WORD_EXCERPTS // WORD_BATCH):
            i = rng.choice(len(d), WORD_BATCH, p=p)
            model.learn([excerpt(t, rng) for t in texts[i]], y[i])
            if n % 20 == 19:
                print(f"{(n + 1) * WORD_BATCH:,} excerpts", flush=True)
        (MODELS / "words.pkl").write_bytes(pickle.dumps(model))
    else:
        from experiment import device
        from src.neural import Neural
        torch.manual_seed(0)
        Neural(device()).fit(texts, y, rng.choice(len(d), NEURAL_EXCERPTS, p=p), rng).save(MODELS / "neural")


def rates(ai_flagged, human_flagged) -> dict:
    out = {}
    for name, flagged in (("ai_caught", ai_flagged), ("human_flagged", human_flagged)):
        if len(flagged):
            out |= {name: round(float(np.mean(flagged)), 4), f"{name}_of": len(flagged)}
    return out


def table(d: pd.DataFrame) -> dict:
    """Shares flagged by each detector, and by GPTZero where the study has its verdict."""
    out = {name: rates(d[name][d.label == 1], d[name][d.label == 0]) for name in DETECTORS}
    known = d[d.gptzero.notna()] if "gptzero" in d else d[:0]
    if len(known):
        verdict = known.gptzero.astype(bool)
        out["gptzero"] = rates(verdict[known.label == 1], verdict[known.label == 0])
        if len(known) < len(d):  # ours again, on just those texts
            out["combined_where_gptzero"] = rates(known.combined[known.label == 1], known.combined[known.label == 0])
    return out


def compare(d: pd.DataFrame) -> dict:
    """One test: overall, and by the way the AI texts were made, the AI and the kind of writing."""
    out = {"all": table(d),
           "roc_auc": {name: round(float(roc_auc_score(d.label, d[f"{name}_score"])), 4) for name in DETECTORS}}
    for by in ("kind", "model", "genre"):
        if d[by].nunique() > 2 or by == "genre" and d[by].nunique() == 2:
            out[f"by_{by}"] = {str(k): table(g) for k, g in d.groupby(by)}
    return out


def test() -> None:
    from experiment import device
    from src.neural import Neural
    words, neural = pickle.loads((MODELS / "words.pkl").read_bytes()), Neural(device(), MODELS / "neural")
    pool = pd.read_parquet(DATA / "train.parquet")
    held = pd.concat([g.sample(min(len(g), 800), random_state=0)
                      for _, g in pool[pool.part != "train"].groupby(["part", "source", "label"])])
    tests = pd.read_parquet(DATA / "tests.parquet")
    for d in (held, tests):
        d["words_score"], d["neural_score"] = words.score(d.text), neural.score(list(d.text))
    val = held[held.part == "validation"]
    columns = ["words_score", "neural_score"]
    layer = make_pipeline(StandardScaler(), LogisticRegression()).fit(val[columns].to_numpy(), val.label)
    thresholds = {}
    for d in (held, tests):
        d["combined_score"] = layer.decision_function(d[columns].to_numpy())
    val = held[held.part == "validation"]
    for name in DETECTORS:
        thresholds[name] = threshold_at(val.label.to_numpy(), val[f"{name}_score"].to_numpy(), FALSE_POSITIVES)
        for d in (held, tests):
            d[name] = d[f"{name}_score"] > thresholds[name]
    results = {"setup": {"training_texts": int((pool.part == "train").sum()), "ai_models": int(pool[pool.label == 1].model.nunique()),
                         "word_excerpts": WORD_EXCERPTS, "neural_excerpts": NEURAL_EXCERPTS,
                         "layer": dict(zip(columns, layer[-1].coef_[0].round(3).tolist())), "false_positives_aimed_at": FALSE_POSITIVES},
               "familiar": {str(k): table(g) for k, g in held[held.part == "check"].groupby("source")},
               "tests": {str(k): compare(g) for k, g in tests.groupby("set")}}
    (ROOT / "metrics_newer.json").write_text(json.dumps(results, indent=2) + "\n")
    tests.drop(columns="text").to_parquet(MODELS / "test_scores.parquet")
    held.drop(columns="text").to_parquet(MODELS / "held_scores.parquet")
    print(json.dumps({k: v["all"] for k, v in results["tests"].items()}, indent=2))


if __name__ == "__main__":
    match sys.argv[1:]:
        case ["train", ("words" | "neural") as which]:
            train(which)
        case ["test"]:
            test()
        case _:
            sys.exit(__doc__)
