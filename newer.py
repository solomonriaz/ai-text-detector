"""Can the detector keep up with the AIs of 2025 and 2026, and with GPTZero?

    python scripts/download.py && python scripts/download_ghostbuster.py
    python experiment.py                    # for the paraphrases it caches
    python scripts/download_newer.py
    for part in words electra roberta deberta; do python newer.py train $part; done
    for part in electra roberta deberta; do
        python newer.py again $part 0 && python newer.py again $part 1 && python newer.py average $part
    done
    for part in words electra roberta deberta; do python newer.py score $part; done
    python newer.py score before
    python newer.py test
    python newer.py check FILE              # what the trained detector says of a text

HC3 and Ghostbuster hold early ChatGPT, GPT-3.5 and an early Claude. This trains on
about 100 AI models and many kinds of human writing instead (scripts/download_newer.py
says where they come from), and joins two kinds of detector:
- words:  the word model of src/detector.py, on four million excerpts
- neural: three small pretrained language models (src/neural.py), fine-tuned on
          different excerpts. Their scores are averaged

"before" is the detector of experiment.py's step 5, trained on HC3 and its paraphrases.

A small logistic layer joins the two. It and the threshold, which flags 0.5% of
people's texts, are set on texts held out of training, never on the tests.

The tests come from other people's studies, and five of the six carry GPTZero's own
verdict on the texts, so both are scored on the same ones. Writes metrics_newer.json.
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
from src.text import plain

ROOT = pathlib.Path(__file__).resolve().parent
DATA, MODELS = ROOT / "data" / "newer", ROOT / "models" / "newer"
FALSE_POSITIVES = 0.005
# The three neural models: which one, how fast it learns, and how many excerpts fit
# in five hours on four processor cores.
NEURAL = {"electra": ("google/electra-base-discriminator", 2e-5, 50_000),
          "roberta": ("FacebookAI/roberta-base", 2e-5, 50_000),
          "deberta": ("microsoft/deberta-v3-small", 4e-5, 80_000)}
# Then a second round. Two copies of each go on from there, on excerpts of their own with the kinds
# of writing it got wrong drawn twice as often, and the weights of the two are averaged.
AGAIN, AGAIN_RATE, COPIES = {"electra": 45_000, "roberta": 45_000, "deberta": 72_000}, 1.5e-5, 2
WEAK = {"acad", "arxiv", "arxiv-preprints", "plos", "pmc", "openstax", "blog", "personal-blog", "fic", "wp", "essay", "fiction"}
PARTS = ("words", *NEURAL)
DETECTORS = ("before", "words", "neural", "combined")
# How often each source is drawn in training: people first, then AI, half of the excerpts each.
MIX = ({"paired": .24, "continued": .16, "web": .28, "news": .08, "reddit_stories": .10, "ghostbuster": .14, "hc3": .06},
       {"paired": .24, "continued": .24, "chat": .20, "stories": .16, "ghostbuster": .16, "hc3": .04, "hc3_para": .06})
WORD_EXCERPTS, WORD_BATCH = 4_000_000, 20_000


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


def train(part: str) -> None:
    d = pd.read_parquet(DATA / "train.parquet")
    d = d[d.part == "train"].reset_index(drop=True)
    learn(part, d, draw_weights(d), MODELS)


def learn(part: str, d: pd.DataFrame, p: np.ndarray, folder: pathlib.Path, more: tuple | None = None) -> None:
    """Train one part on texts drawn with chances `p`, into `folder`. `more` = (excerpts, learning
    rate) goes on training the neural model that is already in MODELS."""
    texts, y, rng = d.text.to_numpy(), d.label.to_numpy(), np.random.default_rng(PARTS.index(part))
    folder.mkdir(parents=True, exist_ok=True)
    if part == "words":
        model = WordStream()
        for n in range(WORD_EXCERPTS // WORD_BATCH):
            i = rng.choice(len(d), WORD_BATCH, p=p)
            model.learn([excerpt(t, rng) for t in texts[i]], y[i])
            if n % 20 == 19:
                print(f"{(n + 1) * WORD_BATCH:,} excerpts", flush=True)
        (folder / "words.pkl").write_bytes(pickle.dumps(model))
    else:
        from experiment import device
        from src.neural import Neural
        torch.manual_seed(PARTS.index(part))
        base, learning_rate, excerpts = NEURAL[part]
        if more:
            base, (excerpts, learning_rate) = MODELS / part, more
        Neural(device(), base).fit(texts, y, rng.choice(len(d), excerpts, p=p), learning_rate, rng).save(folder / part)


def again(part: str, copy: int) -> None:
    """The second round for one copy of a neural model."""
    from experiment import device
    from src.neural import Neural
    d = pd.read_parquet(DATA / "train.parquet")
    d = d[d.part == "train"].reset_index(drop=True)
    p = draw_weights(d) * np.where(d.kind.isin(WEAK) | (d.source == "hc3_para"), 2.0, 1.0)
    for label in (0, 1):
        p[d.label == label] /= 2 * p[d.label == label].sum()
    rng = np.random.default_rng(1000 + 10 * PARTS.index(part) + copy)
    torch.manual_seed(1000 + copy)
    order = rng.choice(len(d), AGAIN[part], p=p)
    Neural(device(), MODELS / part).fit(d.text.to_numpy(), d.label.to_numpy(), order, AGAIN_RATE, rng).save(
        MODELS / "copies" / f"{part}-{copy}")


def average(part: str) -> None:
    """Put the average of the copies in the place of the model they started from."""
    from src.neural import Neural
    first, *others = (Neural("cpu", MODELS / "copies" / f"{part}-{n}") for n in range(COPIES))
    others = [m.model.state_dict() for m in others]
    with torch.no_grad():
        for name, value in first.model.state_dict().items():
            if value.is_floating_point():
                value.copy_((value + sum(o[name] for o in others)) / COPIES)
    first.save(MODELS / part)


def held_out() -> pd.DataFrame:
    """The texts to score: some that were kept out of training, then the tests."""
    d = pd.read_parquet(DATA / "train.parquet")
    d = d[d.part.isin(["validation", "check"])]
    some = [g.sample(min(len(g), 1000 if part == "validation" and label == 0 else 300), random_state=0)
            for (part, _, label), g in d.groupby(["part", "source", "label"])]
    tests = pd.read_parquet(DATA / "tests.parquet").assign(part="test")
    return pd.concat([*some, tests], ignore_index=True)


def score_before(texts) -> np.ndarray:
    """How far each text is over the limit of the detector that experiment.py ends step 5 with."""
    import experiment as e
    from src.detector import Combined
    from src.perplexity import Scorer
    from src.text import clean
    train, (people, ai), *_ = e.split([json.loads(line) for line in (ROOT / "data" / "hc3_all.jsonl").open()])
    learned = [clean(t) for t in train[0] + train[1]]
    learned += json.loads((ROOT / "cache" / "train_ai_paraphrased.json").read_text())
    y = np.r_[np.zeros(len(train[0])), np.ones(len(learned) - len(train[0]))]
    # Each question's two answers go in the same fold, and a paraphrase has a question to itself.
    pairs = np.arange(max(map(len, train)))
    groups = np.r_[pairs[:len(train[0])], pairs[:len(train[1])], len(pairs) + np.arange(len(learned) - 2 * len(pairs))]
    lm = Scorer(e.device())
    model = Combined().fit(learned, lm.features(learned), y, groups)
    val = [clean(t) for t in people]
    limit = threshold_at(np.zeros(len(val)), model.score(val, lm.features(val)), 0.01)  # as experiment.py does
    cut = [t[:e.MAX_CHARS] for t in texts]  # as long as the answers it learned from
    return model.score(cut, lm.features(cut)) - limit


def score(part: str, folder: pathlib.Path = MODELS) -> None:
    d = held_out()
    if part == "before":
        s = score_before(d.raw.fillna(d.text))  # it never knew of `plain`
    elif part == "words":
        s = pickle.loads((folder / "words.pkl").read_bytes()).score(d.text)
    else:
        from experiment import device
        from src.neural import Neural
        s = Neural(device(), folder / part).score(list(d.text))
    np.save(folder / f"{part}_scores.npy", s)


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
    out = {"all": table(d), "roc_auc": {}, "ai_caught_if_1pct_of_these_people_are_flagged": {}}
    y = d.label.to_numpy()
    for name in DETECTORS:  # what the threshold costs, apart from what the detector can tell
        s = d[f"{name}_score"].to_numpy()
        out["roc_auc"][name] = round(float(roc_auc_score(y, s)), 4)
        out["ai_caught_if_1pct_of_these_people_are_flagged"][name] = round(float((s[y == 1] > threshold_at(y, s, 0.01)).mean()), 4)
    for by in ("kind", "model", "genre"):
        if d[by].nunique() > 2 or by == "genre" and d[by].nunique() == 2:
            out[f"by_{by}"] = {str(k): table(g) for k, g in d.groupby(by)}
    return out


def trade_off(d: pd.DataFrame, column: str = "combined_score") -> dict:
    """What other limits than FALSE_POSITIVES would do on the tests."""
    people = d[(d.part == "validation") & (d.label == 0)]
    out = {}
    for rate in (0.01, 0.005, 0.003, 0.001):
        over = d[column] > threshold_at(people.label.to_numpy(), people[column].to_numpy(), rate)
        out[f"{rate:.1%}"] = {str(k): rates(over[g.index][g.label == 1], over[g.index][g.label == 0])
                              for k, g in d[d.part == "test"].groupby("set")}
    return out


def test(folder: pathlib.Path = MODELS, report: str = "metrics_newer.json") -> None:
    d = held_out()
    found = {part: np.load((MODELS if part == "before" else folder) / f"{part}_scores.npy") for part in ("before", *PARTS)}
    d["before_score"] = found["before"]
    d["words_score"] = found["words"]
    d["neural_score"] = np.mean([found[part] for part in NEURAL], axis=0)
    columns = ["words_score", "neural_score"]
    val = d.part == "validation"
    layer = make_pipeline(StandardScaler(), LogisticRegression()).fit(d.loc[val, columns].to_numpy(), d.label[val])
    d["combined_score"] = layer.decision_function(d[columns].to_numpy())
    limits = {"before": 0.0}  # its own limit is already taken off
    for name in DETECTORS:
        s = d[f"{name}_score"]
        if name != "before":
            limits[name] = threshold_at(d.label[val].to_numpy(), s[val].to_numpy(), FALSE_POSITIVES)
        d[name] = s > limits[name]
    (folder / "joined.pkl").write_bytes(pickle.dumps((layer, limits["combined"])))

    pool = pd.read_parquet(DATA / "train.parquet", columns=["part", "label", "model"])
    pool = pool[pool.part == "train"]
    results = {"setup": {"training_texts": len(pool), "ai_models": int(pool[pool.label == 1].model.nunique()),
                         "word_excerpts": WORD_EXCERPTS, "neural_excerpts": {base: n for base, _, n in NEURAL.values()},
                         "second_round_excerpts": {NEURAL[part][0]: COPIES * n for part, n in AGAIN.items()},
                         "layer": dict(zip(columns, layer[-1].coef_[0].round(3).tolist())),
                         "false_positives_aimed_at": FALSE_POSITIVES},
               "familiar": {str(k): table(g) for k, g in d[d.part == "check"].drop(columns="gptzero").groupby("source")},
               "tests": {str(k): compare(g) for k, g in d[d.part == "test"].groupby("set")},
               "other_limits": trade_off(d)}
    (ROOT / report).write_text(json.dumps(results, indent=2) + "\n")
    d.drop(columns="text").to_parquet(folder / "scores.parquet")
    print(json.dumps({k: v["all"] for k, v in results["tests"].items()}, indent=2))


def load(folder: pathlib.Path = MODELS):
    """The trained detector: a score for each text, over 0 if it reads as AI-written.
    Also its word model, which is quick enough to score single sentences with."""
    from experiment import device
    from src.neural import Neural
    words = pickle.loads((folder / "words.pkl").read_bytes())
    neural = [Neural(device(), folder / part) for part in NEURAL]
    layer, limit = pickle.loads((folder / "joined.pkl").read_bytes())
    return lambda texts: layer.decision_function(
        np.c_[words.score(texts), np.mean([n.score(texts) for n in neural], axis=0)]) - limit, words.score


if __name__ == "__main__":
    match sys.argv[1:]:
        case ["train", part] if part in PARTS:
            train(part)
        case ["again", part, copy] if part in NEURAL and copy.isdigit() and int(copy) < COPIES:
            again(part, int(copy))
        case ["average", part] if part in NEURAL:
            average(part)
        case ["score", part] if part in ("before", *PARTS):
            score(part)
        case ["test"]:
            test()
        case ["check", path]:
            over = load()[0]([plain(pathlib.Path(path).read_text())])[0]
            print(f"{'AI-written' if over > 0 else 'no sign of AI'} ({over:+.1f}; it says AI above 0)")
        case _:
            sys.exit(__doc__)
