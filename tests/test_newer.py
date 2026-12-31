import sqlite3

import numpy as np
import pandas as pd
import torch
from transformers import BertConfig, BertForSequenceClassification, BertTokenizerFast

import experiment
import newer
import redteam_newer
from scripts import download_newer
from scripts.download_newer import shared, wordings
from src.detector import WordStream
from src.neural import WINDOW, Neural, crop, windows
from src.text import plain, whole

STORY = "The boat left at dawn. Nobody on the quay waved, because nobody had been told. " * 60


def test_plain_drops_markdown_and_curly_quotes_but_keeps_the_words():
    text = "# Title\n\n**Bold** claim, _really_.\n\n- first \u201cpoint\u201d\n- see [this](http://x.y)\n\n---\nsnake_case stays"
    assert plain(text) == 'Bold claim, really. first "point" see this snake_case stays'


def test_plain_drops_marks_that_give_one_side_away():
    assert plain("He said , `` Do n't go , '' and left .") == 'He said, "Don\'t go," and left.'
    assert plain('It is " odd " [12] \u2014 see https://a.b/c now \U0001f60a !') == 'It is "odd" -- see now!'
    assert plain("Run `pip` first.Then *** wait.") == "Run pip first. Then wait."


def test_whole_drops_only_broken_ends():
    assert whole("ending of one. Then a whole one. And a cut") == "Then a whole one."
    assert whole("Title without an end") == "Title without an end"
    assert whole('She said "yes." He left.') == 'She said "yes." He left.'


def test_shared_wording_finds_copies_only():
    known = wordings(STORY)
    assert shared("Intro first. " + STORY[:400], known) > 0.8
    assert shared("A different tale about trains that run late through the rain every single winter evening.", known) == 0
    assert shared("too short", known) == 0


def test_hc3_split_has_no_question_twice():
    rows = [{"human_answers": [f"h{i:06d}" * 40], "chatgpt_answers": [f"c{i:06d}" * 40]} for i in range(9100)]
    *parts, used = experiment.split(rows)
    answers = [a for human, ai in parts for a in human + ai]
    assert used == 8000 and len(set(answers)) == len(answers) == 18000


def test_windows_cover_the_text_evenly():
    ids = list(range(600))
    pieces = windows(ids, WINDOW - 2)
    assert sum(pieces, []) == ids and min(map(len, pieces)) >= 200
    assert windows([], WINDOW) == [[]]
    assert len(windows(list(range(10_000)), WINDOW - 2)) == 5


def test_crops_come_from_the_text():
    rng = np.random.default_rng(0)
    crops = [crop(STORY, rng) for _ in range(50)]
    assert all(c in STORY for c in crops) and len(set(crops)) > 20


def test_draw_weights_balance_people_and_ai():
    d = pd.DataFrame({"source": ["web"] * 90 + ["paired"] * 10 + ["chat"] * 5, "label": [0] * 100 + [1] * 5})
    w = newer.draw_weights(d)
    assert abs(w[:100].sum() - 0.5) < 1e-9 and abs(w[100:].sum() - 0.5) < 1e-9


def test_table_counts_gptzero_only_where_it_has_a_verdict():
    d = pd.DataFrame({"label": [1, 1, 0, 0], "gptzero": [True, None, False, True],
                      **{name: [True, False, False, False] for name in newer.DETECTORS}})
    t = newer.table(d)
    assert t["combined"]["ai_caught"] == 0.5 and t["combined_where_gptzero"]["ai_caught"] == 1.0
    assert t["gptzero"] == {"ai_caught": 1.0, "ai_caught_of": 1, "human_flagged": 0.5, "human_flagged_of": 2}


def test_word_stream_learns_in_batches():
    ai = [f"It is important to note that item {i} plays a crucial role in the wider landscape." for i in range(60)]
    people = [f"honestly no clue why {i} works, my cousin swears by it tho and he fixes boats" for i in range(60)]
    model = WordStream()
    for i in range(0, 60, 20):
        model.learn(ai[i:i + 20] + people[i:i + 20], [1] * 20 + [0] * 20)
    s = model.score(["It is important to note the crucial role of maps.", "no clue honestly, ask my cousin"])
    assert s[0] > 0 > s[1]


def test_opening_keeps_whole_sentences():
    text = redteam_newer.opening(STORY)
    assert STORY.startswith(text) and text.endswith(".") and 1300 < len(text) <= redteam_newer.MAX_CHARS


def test_version_takes_the_asked_rewrite_or_the_last_one():
    ways = [["The ship went at dawn.", "Off it went at dawn."], []]
    text = "The boat left at dawn. Nobody waved."
    assert redteam_newer.version(text, ways, 0) == "The ship went at dawn. Nobody waved."
    assert redteam_newer.version(text, ways, 9) == "Off it went at dawn. Nobody waved."
    assert redteam_newer.version(text, ways, 0, keep=lambda i: True) == text


def test_essays_come_with_who_wrote_them_and_gptzeros_verdict(tmp_path, monkeypatch):
    (tmp_path / "database").mkdir()
    db = sqlite3.connect(tmp_path / "database" / "database.db")
    db.executescript("""
        CREATE TABLE answers (id, question_id, job_id, is_human, answer); CREATE TABLE questions (id, dataset_id);
        CREATE TABLE datasets (id, name); CREATE TABLE jobs (id, prompt_mode, model);
        CREATE TABLE predictions (experiment_id, answer_id, prediction); CREATE TABLE experiments (id, model);
        INSERT INTO datasets VALUES (1, 'BAWE'); INSERT INTO questions VALUES (1, 1);
        INSERT INTO jobs VALUES (1, 'improve-human', 'gpt-4o-mini'), (2, 'dipper-7', 'dipper');
        INSERT INTO answers VALUES (1, 1, NULL, 1, 'mine'), (2, 1, 1, 0, 'polished'), (3, 1, 2, 0, 'reworded'),
                                   (4, 1, 1, 0, 'never put to GPTZero'), (5, 1, NULL, 1, NULL);
        INSERT INTO experiments VALUES (1, 'gpt-zero'), (2, 'roberta');
        INSERT INTO predictions VALUES (1, 2, '0.9'), (1, 3, '0.2'), (2, 4, '0.9');""")
    db.commit()
    monkeypatch.setattr(download_newer, "repository", lambda name: tmp_path)
    rows = [(r["text"], r["label"], r["kind"], r["gptzero"]) for r in download_newer.essays_rows()]
    assert rows == [("mine", 0, "human", None), ("polished", 1, "polished", True), ("reworded", 1, "paraphrased", False)]


def test_average_lies_between_the_two_copies(tmp_path, monkeypatch):
    (tmp_path / "vocab.txt").write_text("\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "a", "ship", "left"]))
    shape = BertConfig(vocab_size=8, hidden_size=8, num_hidden_layers=1, num_attention_heads=1, intermediate_size=8, num_labels=1)
    weights = []
    for n in range(newer.COPIES):
        torch.manual_seed(n)
        copy = BertForSequenceClassification(shape)
        copy.save_pretrained(tmp_path / "copies" / f"electra-{n}")
        BertTokenizerFast(str(tmp_path / "vocab.txt")).save_pretrained(tmp_path / "copies" / f"electra-{n}")
        weights.append(copy.classifier.weight.detach())
    monkeypatch.setattr(newer, "MODELS", tmp_path)
    newer.average("electra")
    model = Neural("cpu", tmp_path / "electra")
    assert torch.allclose(model.model.classifier.weight, sum(weights) / len(weights))
    assert len(model.score(["a ship left", "left"])) == 2
