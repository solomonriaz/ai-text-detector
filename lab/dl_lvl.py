"""Collect the training texts and the held-out tests for newer.py.

    python scripts/download_newer.py      # ~10 min, a few GB, into data/newer/

Training pool (train.parquet), about 240,000 English texts:
- paired:      books, papers, forums, encyclopedias and blogs, and five 2026 AIs on the
               same subjects (rasbt/human-vs-ai-50k; each row carries its own open licence)
- continued:   500 words of a person's blog, paper, novel, news story, talk or script, and
               eight AIs continuing it (HAP-E 2, MIT)
- stories:     short stories by 32 AIs from late 2026 (lechmazur/writing)
- chat:        answers of 50 AIs from 2025 to people's own questions (LMArena, CC BY 4.0)
- web, news, reddit_stories: people only, all written before ChatGPT (FineWeb, ODC-By;
               CC-News; WritingPrompts, MIT)
- ghostbuster: stories, essays and news by people, GPT-3.5 and Claude (CC BY 3.0)
- hc3, hc3_para: the training answers of experiment.py, and paraphrases of others

Tests (tests.parquet), never trained on. The first five come with GPTZero's own verdict:
- epoch:     Epoch AI, July 2026. 99 authors, and three AIs asked plainly or shown the author's style
- articles:  Russell et al., 2025. Magazine and news articles, five ways of making the AI ones
- chicago:   Jabarian and Imas, 2025. Six kinds of writing, four AIs
- september: WasItAIGenerated, September 2026, English part. 46 AIs, and commercial humanizers
- essays:    GEDE, 2025. Students' essays, and two AIs writing, polishing or paraphrasing them
- hc3:       the test answers of experiment.py, and their paraphrases

A training text that shares wording with a test is dropped. The texts are downloaded for
measuring, not included here: some of them have no licence that allows passing them on.
"""

import ast
import csv
import hashlib
import json
import pathlib
import re
import sqlite3
import subprocess
import sys
import zipfile
import zlib
from itertools import islice

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import experiment  # noqa: E402  the HC3 split
from src.text import clean, plain, whole  # noqa: E402

OUT = ROOT / "data" / "newer"
GIT = {
    "epoch": ("jaeholee-brown/ai-text-detectors", "3f5ed200e212ef5ca957b6f5675d99ed29ff3c3c"),
    "articles": ("jenna-russell/human_detectors", "afcf03d14d2da4a038d8d0fafa5ec779dd858181"),
    "chicago": ("brianjabarian/DetectionAI", "5610637e3df52e107e642ed151e7f842b15f79d2"),
    "essays": ("lukasgehring/Assessing-LLM-Text-Detection-in-Educational-Contexts",
               "fc84dfe33619eefbc3a6014c191ad9a43f8543cc"),
    "stories": ("lechmazur/writing", "711b93a0965fd273fe623b3a451b2f28f183d27e"),
}
HUB = {
    "september": ("wasitaigeneratedcom/ai-detector-benchmark-2026-09", "aa4757f4b151606382161fb57f37484a22d8a8a7"),
    "paired": ("rasbt/human-vs-ai-50k", "d458a1676e0be8155c29cab3a550283dd1ef9476"),
    "continued": ("browndw/human-ai-parallel-corpus-2", "6de69a994aeb9aab6249ff4a7f800ea8c929079c"),
    "chat": ("lmarena-ai/arena-human-preference-140k", "6322995ab34d7c2693e3f47dd13fa5caa0789a74"),
    "web": ("HuggingFaceFW/fineweb", "9bb295ddab0e05d785b879661af7260fed5140fc"),
    "news": ("vblagoje/cc_news", "81eb2ce0d2a9dad6ad16b68ef750ec290880fa36"),
    "reddit_stories": ("euclaise/writingprompts", "35f0aa359452ba8147b34d925684fccee26679cc"),
}
WEB_CRAWLS = ("CC-MAIN-2014-10", "CC-MAIN-2017-04", "CC-MAIN-2019-35", "CC-MAIN-2021-04")
GHOSTBUSTER = ("human", "gpt", "gpt_prompt1", "gpt_prompt2", "gpt_semantic", "gpt_writing", "claude")
MIN_CHARS = 200


def repository(name: str) -> pathlib.Path:
    """A shallow copy of one GitHub repository at its pinned commit."""
    repo, rev = GIT[name]
    path = OUT / "repos" / name
    if not (path / ".git").exists():
        path.mkdir(parents=True, exist_ok=True)
        git = ["git", "-C", str(path)]
        subprocess.run([*git, "init", "-q"], check=True)
        subprocess.run([*git, "fetch", "-q", "--depth", "1", f"https://github.com/{repo}", rev], check=True)
        subprocess.run([*git, "checkout", "-q", "FETCH_HEAD"], check=True)
    return path


def hub_table(name: str, file: str) -> pd.DataFrame:
    from huggingface_hub import hf_hub_download
    repo, rev = HUB[name]
    return pd.read_parquet(hf_hub_download(repo, file, repo_type="dataset", revision=rev))


def hub_stream(name: str, config: str | None = None):
    from datasets import load_dataset
    repo, rev = HUB[name]
    return load_dataset(repo, config, split="train", streaming=True, revision=rev)


def hc3_answers():
    """experiment.py's own split: training answers, test answers, and the paraphrases it cached."""
    rows = [json.loads(line) for line in (ROOT / "data" / "hc3_all.jsonl").open()]
    train, _, test, *_ = experiment.split(rows)
    cache = {name: json.loads((ROOT / "cache" / f"{name}.json").read_text())
             for name in ("train_ai_paraphrased", "test_ai_paraphrased")}
    return train, test, cache


# ---------------------------------------------------------------- the tests

def epoch_rows():
    root = repository("epoch")
    for r in csv.DictReader((root / "results" / "all_detectors.csv").open()):
        ai = r["condition"] != "human"
        yield {"text": (root / r["file"]).read_text(), "label": int(ai), "kind": r["condition"],
               "genre": r["genre"], "model": r["unit"] if ai else "human", "gptzero": r["gptzero_pred"] == "ai"}


def articles_rows():
    for r in json.loads((repository("articles") / "human_detectors.json").read_text()).values():
        ai = r["ground_truth"] != "Human-written"
        verdict = ast.literal_eval(r["gptzero"])["documents"][0]["predicted_class"]
        yield {"text": r["article"], "label": int(ai), "kind": r["generation_model"] if ai else "human",
               "genre": "article", "model": r["generation_model"] if ai else "human", "gptzero": verdict == "ai"}


def chicago_rows():
    folder = repository("chicago") / "all_json" / "200_ai_generated_text_detector_and_label_result_files"

    def verdict(scores):  # the study's own rule: more likely AI than not
        p = ((scores or {}).get("gptzero") or {}).get("average_generated_prob")
        return p > 0.5 if isinstance(p, (int, float)) else None

    for n, path in enumerate(sorted(folder.glob("*.json"))):
        model = path.name.removeprefix("generated_output_").split("_all")[0]
        for r in json.loads(path.read_text()):
            if n == 0:  # the human texts are repeated in every file
                yield {"text": r["text"], "label": 0, "kind": "human", "genre": r["genre"], "model": "human",
                       "gptzero": verdict(r.get("human_verdict"))}
            (key, text), = r["ai_generated"].items()
            yield {"text": text, "label": 1, "kind": "ai", "genre": r["genre"], "model": model,
                   "gptzero": verdict((r.get("ai_verdicts") or {}).get(key))}


def september_rows():
    d = hub_table("september", "data/benchmark.parquet")
    # Its "human/jabarian" texts are the Chicago ones again.
    for r in d[d.text_available & (d.lang == "en") & (d.group != "human/jabarian")].itertuples():
        yield {"text": r.text, "label": int(r.label != "human"), "kind": r.group.split("/")[0], "genre": r.group,
               "model": r.generator if pd.notna(r.generator) else "human" if r.label == "human" else "unknown",
               "gptzero": r.gptzero_label == "ai" if pd.notna(r.gptzero_label) else None}


def essays_rows():
    """Every essay by a student, and the ones by AIs that the study put to GPTZero."""
    folder = repository("essays") / "database"
    if not (folder / "database.db").exists():
        zipfile.ZipFile(folder / "database.db.zip").extract("database.db", folder)
    found = sqlite3.connect(folder / "database.db").execute("""
        SELECT answers.answer, answers.is_human, datasets.name, jobs.prompt_mode, jobs.model, verdict.p
        FROM answers JOIN questions ON questions.id = answers.question_id
        JOIN datasets ON datasets.id = questions.dataset_id
        LEFT JOIN jobs ON jobs.id = answers.job_id
        LEFT JOIN (SELECT answer_id, CAST(prediction AS REAL) AS p FROM predictions
                   JOIN experiments ON experiments.id = experiment_id WHERE experiments.model = 'gpt-zero') AS verdict
        ON verdict.answer_id = answers.id
        WHERE answers.answer IS NOT NULL AND (answers.is_human OR verdict.p IS NOT NULL) ORDER BY answers.id""")
    kinds = {"task": "written", "improve-human": "polished", "dipper": "paraphrased"}
    for text, by_person, source, way, model, p in found:
        yield {"text": text, "label": int(not by_person), "genre": source, "model": "human" if by_person else model,
               "kind": "human" if by_person else kinds[re.sub(r"-\d+$", "", way)],
               "gptzero": None if p is None else p > 0.5}


def hc3_rows():
    _, (human, ai), cache = hc3_answers()
    for kind, texts in (("human", human), ("ai", ai), ("paraphrased", cache["test_ai_paraphrased"])):
        for t in texts:
            yield {"text": t, "label": int(kind != "human"), "kind": kind, "genre": "answer",
                   "model": "human" if kind == "human" else "gpt-3.5", "gptzero": None}


def tests() -> pd.DataFrame:
    sets = {"epoch": epoch_rows, "articles": articles_rows, "chicago": chicago_rows,
            "september": september_rows, "essays": essays_rows, "hc3": hc3_rows}
    d = pd.DataFrame([{"set": name, **row} for name, rows in sets.items() for row in rows()])
    d["raw"], d["text"] = d.text.map(clean), d.text.map(plain)
    return d[d.text.str.len() >= 100].reset_index(drop=True)


# ------------------------------------------------------- the training pool

def pool_rows():
    """(source, text, 1 if AI, kind of writing, model, document). Texts that share a
    document stay in the same split."""
    d = pd.concat([hub_table("paired", f"data/{part}-00000-of-00001.parquet")
                   for part in ("train", "validation", "test")])
    kind = dict(zip(d.id, d.text_collection))
    for r in d.itertuples():
        yield ("paired", r.text, int(r.label), kind.get(r.seed_sample_id, r.text_collection) if r.label else r.text_collection,
               r.generator_model if r.label else "human", r.group_id)
    for model in ("chunk_2", "Meta-Llama-3-70B-Instruct", "Meta-Llama-3-8B-Instruct", "claude-haiku-4-5-20251001",
                  "gemma-2-27b-it", "gemma-2-9b-it", "gpt-4o-2024-08-06", "gpt-4o-mini-2024-07-18", "gpt-5-mini-2025-08-07"):
        human = model == "chunk_2"  # what the person really wrote next
        for r in hub_table("continued", f"text_data/hape2-text_{model}.parquet").itertuples():
            doc = r.doc_id.split("@")[0]
            yield "continued", r.text, int(not human), doc.split("_")[0], "human" if human else model, doc
    for folder in sorted((repository("stories") / "stories_wc").iterdir()):
        for path in sorted(folder.glob("*.txt")):
            # Half of these files name themselves, tag the story and count its words.
            text = re.sub(r"\A\S+\.txt\s|</?story>", "", path.read_text())
            yield "stories", text, 1, "fiction", folder.name, path.stem
    for i, r in enumerate(islice(hub_stream("reddit_stories"), 0, 60_000, 6)):
        yield "reddit_stories", r["story"], 0, "fiction", "human", f"story{i}"
    for crawl in WEB_CRAWLS:
        pages = (r for r in hub_stream("web", crawl) if r["language_score"] > 0.9 and 800 < len(r["text"]) < 30_000)
        for r in islice(pages, 6_000):
            yield "web", r["text"], 0, "web", "human", r["url"].split("/")[2]
    for i, r in enumerate(islice((r for r in hub_stream("news") if len(r["text"]) > 800), 6_000)):
        yield "news", r["text"], 0, "news", "human", f"{r['domain']}{i // 20}"
    yield from islice(chat_rows(), 40_000)
    for topic in ("wp", "essay", "reuter"):
        for writer in GHOSTBUSTER:
            folder = ROOT / "data" / "ghostbuster" / topic / writer
            for path in sorted(p for p in folder.rglob("*.txt") if "logprobs" not in str(p)):
                yield ("ghostbuster", path.read_text(errors="ignore"), int(writer != "human"), topic,
                       "gpt-3.5" if writer.startswith("gpt") else writer, f"{topic}/{path.relative_to(folder)}")
    (human, ai), _, cache = hc3_answers()
    for texts, y, model in ((human, 0, "human"), (ai, 1, "gpt-3.5")):
        for i, t in enumerate(texts):
            yield "hc3", t, y, "answer", model, f"hc3/{i}"
    for i, t in enumerate(cache["train_ai_paraphrased"]):
        yield "hc3_para", t, 1, "answer", "gpt-3.5", f"hc3/para{i}"


def chat_rows():
    """First answers in English that are mostly prose: no code, tables, formulas or long lists."""
    for r in hub_stream("chat"):
        if r["language"] != "en" or r["is_code"]:
            continue
        for side in "ab":
            answer = next((m["content"] for m in r[f"conversation_{side}"] if m["role"] == "assistant"), "")
            if not isinstance(answer, str):
                answer = " ".join(part.get("text") or "" for part in answer)
            marks = len(re.findall(r"\n(?:[-*] |#)", answer))
            if len(answer) > 700 and marks < 12 and not any(m in answer for m in ("```", "|---", "\\(")):
                yield "chat", answer, 1, "chat", r[f"model_{side}"], f"chat{r['id']}"


def wordings(text: str, n: int = 8) -> set[int]:
    """Every run of n words, hashed: two texts that share many are copies."""
    w = re.findall(r"[a-z0-9']+", text.lower())
    return {zlib.crc32(" ".join(w[i:i + n]).encode()) for i in range(len(w) - n + 1)}


def shared(text: str, known: set[int]) -> float:
    w = wordings(text)
    return len(w & known) / len(w) if w else 0.0


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    test = tests()
    d = pd.DataFrame(pool_rows(), columns=["source", "text", "label", "kind", "model", "doc"]).dropna(subset="text")
    d["text"] = d.text.map(plain).map(whole)  # many of the people's texts were cut in mid-sentence
    d = d[d.text.str.len() >= MIN_CHARS].drop_duplicates("text")
    known = set().union(*map(wordings, test.text))
    copied = np.array([shared(t, known) > 0.02 for t in d.text])
    print(f"dropped {copied.sum()} training texts that share wording with a test")
    d = d[~copied]
    # 92% to train on, 4% to set the threshold, 4% to check on, split by document. HC3 keeps its own
    # split, and the assignments that redteam.py attacks stay out of all three.
    fold = d.doc.map(lambda s: int(hashlib.md5(s.encode()).hexdigest(), 16) % 100)
    attacked = d.doc.isin(json.loads((ROOT / "attacks" / "llm_alternatives.json").read_text()))
    d["part"] = np.select([attacked, d.source.str.startswith("hc3") | (fold < 92), fold < 96],
                          ["attacked", "train", "validation"], "check")
    d.reset_index(drop=True).to_parquet(OUT / "train.parquet")
    test.to_parquet(OUT / "tests.parquet")
    print(d.part.value_counts())
    print(d.groupby(["source", "label"]).agg(texts=("text", "size"), models=("model", "nunique")))
    print(test.groupby(["set", "label"]).agg(texts=("text", "size"), gptzero=("gptzero", "count")))


if __name__ == "__main__":
    main()
