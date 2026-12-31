# ai-text-detector

[![tests](https://github.com/solomonriaz/ai-text-detector/actions/workflows/tests.yml/badge.svg)](https://github.com/solomonriaz/ai-text-detector/actions/workflows/tests.yml)

Detecting ChatGPT-written answers, attacking the detectors with a
paraphrasing "humanizer", then hardening one with adversarial training.
Then combining both detectors, testing them on an AI, topics and writers
they never saw, and [training a new one on 100 AIs](#newer-ais-next-to-gptzero)
to compare with GPTZero on the same texts. Every result is measured on
texts held out of training.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/results-dark.svg">
  <img src="assets/results-light.svg" alt="Paraphrasing hides AI text, until a detector trains on paraphrases. GPT-2 statistics 95.9% original, 43.7% paraphrased; TF-IDF 92.5% original, 67.7% paraphrased; TF-IDF, trained on both 93.5% original, 93.5% paraphrased">
</picture>

## Setup

- **Data:** HC3 (Guo et al., 2023): questions from Reddit ELI5, finance,
  medicine, open QA and Wikipedia CS/AI, each with human and ChatGPT
  answers. One human and one ChatGPT answer per question, at least 200
  characters, cut at 1,500. Split **by question**, so no question appears
  in two sets: 8,000 answers for training, 2,000 for validation, 3,000
  for testing (half human, half ChatGPT).
- **Detectors:**
  - *Stylometric:* TF-IDF word 1–2-grams plus character 3–5-grams into
    logistic regression.
  - *Zero-shot statistics:* GPT-2's mean token log-probability, mean
    log-rank and log-probability spread, combined by a 3-feature logistic
    layer. AI text tends to use the words a language model expects.
- **Operating point:** each detector's threshold is set on the validation
  set to flag 1% of human answers, then applied unchanged to the test set.
- **Attack ("humanizer"):** every sentence of each ChatGPT test answer is
  rewritten by a T5 paraphrase model
  (`humarin/chatgpt_paraphraser_on_T5_base`). The rewrites keep the
  meaning but change most of the wording: only 41% word overlap
  (Jaccard) with the original. The attacks run only inside
  `experiment.py` and `redteam.py`; they are not packaged as a tool.

## First, a shortcut in the data

Many human answers in HC3 were stored tokenised, with a space before
punctuation ("hot , and it was sunny ."). A rule that just counts those
spaces scores ROC-AUC **0.914**. `src/text.py` normalises both classes
the same way; after that the rule falls to 0.716, the same as a
length-only baseline. All results below use normalised text.

## Results

From `metrics.json`, written by `python experiment.py`. "Caught" is the
share of ChatGPT answers flagged at the threshold set for 1% false
positives on validation.

| Detector | Test set | ROC-AUC | ChatGPT caught | Humans flagged |
|---|---|---:|---:|---:|
| TF-IDF | original | 0.995 | 92.5% | 1.1% |
| GPT-2 statistics | original | 0.995 | **95.9%** | 1.1% |
| TF-IDF | **paraphrased** | 0.979 | 67.7% | 1.1% |
| GPT-2 statistics | **paraphrased** | 0.961 | **43.7%** | 1.1% |
| TF-IDF + more original data (control) | paraphrased | 0.980 | 70.1% | 1.2% |
| **TF-IDF, adversarially trained** | original | 0.993 | 93.5% | 2.0% |
| **TF-IDF, adversarially trained** | **paraphrased** | **0.994** | **93.5%** | 2.0% |
| Combined | original | 0.999 | **99.1%** | 0.9% |
| Combined | paraphrased | 0.994 | 88.1% | 0.9% |
| **Combined, adversarially trained** | original | 0.999 | 98.7% | 1.1% |
| **Combined, adversarially trained** | **paraphrased** | **0.998** | **96.5%** | 1.1% |

- **Paraphrasing defeats the zero-shot detector.** It drops from catching
  95.9% to 43.7%. Rewriting moves the text away from what GPT-2 expects,
  and log-probability features cannot see through that.
- **The stylometric detector holds up better** (92.5% → 67.7%), because
  ChatGPT's structure and phrasing partly survive the rewrite.
- **Adversarial training recovers almost all of it:** 93.5% caught on
  paraphrased answers. The rewrites added to training came from
  different questions than the test set.
- **It is the paraphrases that help, not just more data.** The control
  adds the same 1,500 answers *without* paraphrasing and only reaches
  70.1%.
- **The price is false positives.** At the same validation-set threshold,
  the hardened TF-IDF detector flags 2.0% of human answers instead of 1.1%.
  For a tool that accuses people, that cost matters.
- **Combining the detectors removes most of that price.** One small logistic
  layer over the TF-IDF score and GPT-2's statistics, trained on the same
  paraphrases, catches more of both kinds and flags 1.1% of human answers.
  Without paraphrases in training it is the best on original answers (99.1%)
  but catches only 88.1% of paraphrased ones.

## Two detectors together, on text they never saw

HC3 has one AI and one kind of text. `python generalize.py` uses the
Ghostbuster data (Verma et al., 2024): stories, student essays and news,
each written by a person, by GPT-3.5 and by Claude for the same
assignments. Training sees people and GPT-3.5 only.

`Combined` in `src/detector.py` feeds the TF-IDF score and the
language-model statistics into one small logistic layer, fitted on
out-of-fold TF-IDF scores. From `metrics_generalize.json`, the mean of
three random splits, with each threshold set for 1% false positives on
validation:

| Test | Detector | ROC-AUC | AI caught | Humans flagged |
|---|---|---:|---:|---:|
| GPT-3.5, familiar topics | TF-IDF | 0.996 | 95.1% | 0.5% |
| | LM statistics | 0.911 | 41.6% | 1.1% |
| | **Combined** | **0.999** | **99.2%** | 0.8% |
| Claude, never seen | TF-IDF | 0.918 | 23.1% | 0.5% |
| | LM statistics | 0.886 | 37.2% | 1.1% |
| | **Combined** | **0.974** | **65.5%** | 0.8% |

- **The two make different mistakes.** On familiar text the combined
  detector misses 0.8% of AI answers, where TF-IDF misses 4.9%.
- **A new AI is still hard.** It catches about two in three Claude texts.
  TF-IDF alone catches about one in four, and the LM statistics about one
  in three.
- **A new kind of writing can break the threshold.** Trained on stories and
  news only, the combined detector flags **83%** of real student essays
  (TF-IDF 87%). It still ranks AI above human text there (ROC-AUC 0.992),
  so the threshold is what fails. Include human writing of the kind you
  will test, or do not use it there.
- **Second-language writers:** it flags 2.2% of 91 TOEFL essays, against
  17.6% for the LM statistics alone and none for TF-IDF.

The LM statistics here are the mean and spread of the token
log-probabilities published with the data (OpenAI's `ada`). On HC3,
`experiment.py` computes them with GPT-2 and adds two more: entropy, and
the curvature score from Fast-DetectGPT (Bao et al., 2024). Its results are
in the table above.

## A stronger humanizer

The first humanizer rewrites a text once and hopes for the best.
`src/humanize.py` edits one step at a time instead, the most useful edits
first, and stops as soon as a detector is satisfied:

1. **Sentences:** replace a sentence with one of several paraphrases of it,
   if the paraphrase keeps every name and number and about the length.
2. **Words:** swap telltale words for contractions, plainer phrases
   (`src/phrases.py`) and synonyms. A synonym must share a main sense in
   WordNet, be close in counter-fitted word vectors and fit the sentence to
   a language model, and at most one word in eight may be swapped.

`python redteam.py` tests it on Ghostbuster's texts. The detectors, the
attacker and the test each have their own assignments. The *open* attacker
runs the combined detector itself, as anyone can with a public repository.
The *blind* one only has a detector it trained itself. From
`metrics_redteam.json`, the share of AI texts that get past:

| Sentence paraphrases from | Attack | TF-IDF | Combined | Combined, hardened |
|---|---|---:|---:|---:|
| a language model (48 texts) | none | 18.8% | 10.4% | 8.3% |
| | first humanizer | 35.4% | 16.7% | 8.3% |
| | one relaxed rewrite, no detector used | 97.9% | 89.6% | 77.1% |
| | blind | 97.9% | 91.7% | 85.4% |
| | **open** | 91.7% | **93.8%** | 41.7% |
| | open, against the hardened detector | 95.8% | 89.6% | **87.5%** |
| Ghostbuster (95 texts) | first humanizer | 30.5% | 12.6% | 7.4% |
| | open | 44.2% | 22.1% | 8.4% |
| none, words only (300 texts) | none | 5.0% | 1.7% | 1.3% |
| | open | 12.7% | 7.0% | 1.7% |
| *Humans flagged (600 texts)* | | 0.7% | 1.3% | 1.5% |

- **The paraphrases decide it.** With up to three good rewrites of each
  sentence to choose from, 45 of 48 texts get past the combined detector.
  With one so-so paraphrase for half of the sentences, about one in five
  does. Word swaps alone barely help.
- **A good rewrite needs no detector.** Asking a language model for plain,
  relaxed wording got past 90% of the time by itself. The open attacker's
  gain is that it changes less: about 70% of the text stays as it was.
- **It still reads well.** An AI reader compared 30 texts with their
  originals, in random order and without being told how they were made. The
  open attack kept the meaning in 29 and scored 4.8 of 5 for readability.
  The first humanizer kept it in 2, mostly because it cuts, and scored 4.1.
  The blind attack kept it in 14 and scored 3.9, because it swaps more words
  than it needs to.
- **Why not 100%:** the three texts that are still caught are all fantasy or
  science fiction stories. Most of their sentences had been reworded, so it
  is probably the subject and the imagery that give them away, and those
  can't change without changing the story.
- **Hardening works until the attacker looks.** Training on swapped texts and
  on the rewrites of other texts cuts the open attack from 94% to 42%. Run
  against the hardened detector, the same attack is back at 88%.

The 48 texts make the first group's numbers rough: 94% could be anywhere
from 83% to 99%. The rewrites are in `attacks/llm_alternatives.json`, and
come from an AI model, as does the reader, so its scores may be kind. The LM
statistics are from GPT-1. Step 6 of `experiment.py` runs the same attack
with paraphrases from T5 on HC3, and has no result yet.

## Newer AIs, next to GPTZero

Everything above learned from early ChatGPT, GPT-3.5 and an early Claude,
and it shows: on a 2026 test the last detector of `experiment.py` catches
4%, and the combined one of `generalize.py` 11%. `newer.py` trains a new one
on 224,000 texts by 100 AIs and many kinds of human writers
(`scripts/download_newer.py` lists the sources). One small logistic layer
joins two parts:

- **Words:** a hashed version of the word model above, trained on four
  million excerpts.
- **Neural:** ELECTRA base, RoBERTa base and DeBERTa v3 small, each
  fine-tuned on 50,000 to 80,000 excerpts. In a second round two copies of
  each go on for 45,000 to 72,000 more, with the kinds of writing it got
  wrong drawn twice as often, and the copies' weights are averaged. The three
  models' scores are averaged too.

The tests come from other people's studies. None of their texts is trained
on, and training texts that share wording with them are dropped. All but
HC3 carry GPTZero's own verdicts, so both are measured on the same texts.
"Before" is the last detector in the HC3 table.

The threshold flags 0.5% of people on *validation* texts. The first version
had one round of training and flagged 1%, which came to 34 of 2,695 people
with a GPTZero verdict, against its 16. The stricter threshold and the second
round came after seeing that, so these tests are no longer untouched. The
student essays were first scored once the threshold was fixed, and the
second round was kept because it did better on validation texts. From
`metrics_newer.json`:

| Test | AI caught: before | **new** | GPTZero | People flagged: before | **new** | GPTZero |
|---|---:|---:|---:|---:|---:|---:|
| Epoch AI, July 2026: 495 texts by people, 594 by Claude Opus 4.8, GPT-5.5 and Gemini 3.1 Pro | 4.0% | **89.6%** | 94.3% | 2.8% | **0.6%** | 0.0% |
| Chicago, 2025: 1,977 by people, 7,940 by GPT-4.1, Claude 4 and Gemini 2.0 Flash | 8.3% | **99.0%** | 98.8% | 1.4% | **0.1%** | 0.8% |
| Magazine articles, 2025: 150 by people, 150 by GPT-4o, Claude and o1-pro | 41.3% | **100.0%** | 84.0% | 2.0% | **2.0%** | 0.7% |
| WasItAIGenerated, September 2026: 329 by people, 705 straight from dozens of AIs | 14.8% | **62.8%** | 60.2%* | 5.8% | **1.2%** | 0.0%* |
| The same, 421 AI texts put through commercial humanizers | 11.4% | **24.5%** | 24.1%* | | | |
| Student essays, 2025: 514 by people, 190 written by GPT-4o mini and Llama 3.3 | – | **100.0%** | 87.4% | – | **0.4%** | 0.0%† |
| The same, 190 by students and polished by those AIs | – | **72.6%** | 35.8% | | | |
| The same, 94 paraphrased by a tool | – | **55.3%** | 80.8% | | | |
| HC3, 2022: 1,499 by people, 1,500 by ChatGPT | 98.5% | **97.7%** | – | 1.0% | **2.0%** | – |
| HC3, the 1,500 paraphrased | 96.3% | **98.5%** | – | | | |

\* Its verdict is public for only 196 of the AI texts, 286 of the humanized
ones and 73 of the people's. On those the new detector catches 64.3% and
22.0%, and flags 2.7%. GPTZero called another 23% of the AI texts "mixed",
which counts as not caught here.<br>
† Its verdict is public for 55 of the 514. The detector from before was not
run on the essays.

- **Fewer people flagged in all, but not on every test.** Of the 2,750 texts
  by people with a GPTZero verdict, the new detector flags 10 and GPTZero 16.
  But 15 of GPTZero's are in the Chicago test, where the new detector flags 1.
  On the other four together GPTZero flags 1 of 773, and the new detector 9.
- **Less of the hardest AI text.** It catches as much as GPTZero on the large
  Chicago test and more of the articles, but less from 2026 AIs that were
  shown five texts by a person and asked to copy the style: 79.1%, against
  GPTZero's 89.2%. Every AI text it misses in the Epoch AI test is one of
  them, nearly all science or blogs.
- **GPTZero has moved on.** Its own paper (version 5.0, 2026) reports 98.8%
  of the Epoch AI test caught with 0.2% of people flagged, and all of the
  Chicago texts and the articles with 0% and 0.7%. The verdicts above are
  from when each study ran.
- **More training on the same texts helped a little:** the second round took
  the Epoch AI test from 89.1% caught and 1.0% flagged to 89.6% and 0.6%. The
  rest of the gap probably needs new examples of AI copying a person's style,
  or a larger model.
- **People's articles, stories and manuals** are flagged most: 3 of 150
  magazine articles, 3 of 165 stories in the Epoch AI test and 2 of 50
  software manuals.
- **Paraphrasing tools and humanizers still work.** It catches 55% of the
  paraphrased essays, where GPTZero gets 81%, and 25% of what commercial
  humanizers make, where GPTZero does no better.
- **Got worse:** it flags 2.0% of people's HC3 answers, up from 1.0%, and
  catches 97.7% of ChatGPT's, down from 98.5%.

The threshold trades one for the other. Each cell is AI caught / people
flagged:

| Threshold: people flagged on validation | Epoch AI | Chicago | Articles | Essays | HC3 |
|---|---:|---:|---:|---:|---:|
| 1% | 92.6% / 1.8% | 99.4% / 0.3% | 100.0% / 5.3% | 87.1% / 0.8% | 99.5% / 2.9% |
| **0.5%** | 89.6% / 0.6% | 99.0% / 0.1% | 100.0% / 2.0% | 80.2% / 0.4% | 98.1% / 2.0% |
| 0.3% | 85.9% / 0.2% | 98.5% / 0.1% | 100.0% / 1.3% | 74.5% / 0.4% | 94.4% / 1.2% |
| 0.1% | 79.6% / 0.0% | 96.1% / 0.0% | 98.7% / 0.7% | 60.8% / 0.0% | 79.6% / 0.3% |

By kind of writing, in the Chicago and Epoch AI (2026) tests:

| Kind | AI caught: before | **new** | GPTZero | People flagged: before | **new** | GPTZero |
|---|---:|---:|---:|---:|---:|---:|
| Novels | 1.4% | **100.0%** | 99.1% | 0.0% | **0.0%** | 0.5% |
| News | 23.6% | **99.0%** | 99.2% | 3.7% | **0.0%** | 1.0% |
| Résumés | 36.1% | **100.0%** | 100.0% | 8.3% | **0.0%** | 0.0% |
| Amazon reviews | 4.4% | **96.1%** | 96.6% | 0.0% | **0.0%** | 2.5% |
| Restaurant reviews | 0.8% | **95.7%** | 98.4% | 0.0% | **0.0%** | 1.1% |
| Blogs | 0.9% | **97.6%** | 97.6% | 0.0% | **0.5%** | 0.5% |
| Blogs, 2026 | 4.0% | **86.4%** | 97.0% | 0.0% | **0.0%** | 0.0% |
| Fiction, 2026 | 0.0% | **99.5%** | 98.5% | 0.0% | **1.8%** | 0.0% |
| Science, 2026 | 8.1% | **82.8%** | 87.4% | 8.5% | **0.0%** | 0.0% |

**Turnitin** can't be compared on the same texts: it is only sold to
schools, and the texts of the study that tested it are not public. That
study (Kramer and Javorkova, 2026) has it catching 74% of GPT-4o and 53% of
GPT-5 introductions to papers, with 1 of 100 human ones flagged.

What to keep in mind:

- The models were trained before the essays were added as a test, so 14 of
  their training texts share some wording with an essay.
- Chicago's four AIs also answer questions in the training texts, on other
  subjects. Epoch AI's three do not, though relatives of theirs do.
- The training texts had shortcuts of their own, like HC3's spaces: word
  counts in half of the AI stories, old-style quotation marks in Reddit's,
  people's texts cut in mid-sentence. `plain` and `whole` in `src/text.py`
  remove what an audit found, for both sides.

### Attacked by the humanizer

`python redteam_newer.py` turns the humanizer above against this detector.
Two groups of AI texts are rewritten, none of them trained on: the 48 GPT-3.5
texts from before, with a large language model's rewrites, and 100 texts by
AIs of 2025 and 2026, with rewrites by a small open model
(Qwen2.5-1.5B-Instruct, `src/rewrite.py`). The attacker runs the detector
itself, as anyone can with a public repository. *After* is the detector with
extra training on the small model's rewrites of other AI texts: 2,994 of
them, of which 127 had got past it. The share that gets past, from
`metrics_redteam_newer.json`, for the first version: one round of training and
the threshold at 1%. More would get past the stricter threshold.

| Rewrites from | Attack | Before | After |
|---|---|---:|---:|
| a large model (48 texts) | none | 0% | 0% |
| | one relaxed rewrite, no detector used | 23% | 17% |
| | open | **69%** | 31% |
| | open, against the detector after training | 46% | **75%** |
| a small model (100 texts) | none | 1% | 2% |
| | one relaxed rewrite, no detector used | 2% | 3% |
| | open | **25%** | 3% |
| | open, against the detector after training | 17% | **11%** |

- **Harder to beat than the last one.** The same open attack got 94% of the
  48 texts past the combined detector of `generalize.py`. One relaxed rewrite
  by itself got past that one 90% of the time, and gets past this one 23%.
- **The extra training only holds against weak rewrites.** With the small
  model's, the open attack falls from 25% to 3%, and is back at 11% once the
  attacker adapts. With good ones it falls from 69% to 31%, and is back at
  75%: no better than before.
- **Good rewrites read well, the small model's don't.** An AI reader compared
  60 rewrites from the two open attacks with their originals, in random order
  and without being told which was which. With the large model's rewrites, 23
  of 25 kept the meaning and scored 4.1 of 5 for readability. With the small
  model's, 2 of 35 did, and scored 2.9. It mixes up terms, names and who is
  speaking. The originals scored 4.8.
- **It changes little elsewhere.** Of the 2,695 people with a GPTZero
  verdict, the detector flags 34 before and after:

| Test | AI caught: before | After | People flagged: before | After |
|---|---:|---:|---:|---:|
| Epoch AI, July 2026 | 91.6% | 91.1% | 2.0% | 2.2% |
| Chicago, 2025 | 99.4% | 99.5% | 0.5% | 0.5% |
| Magazine articles, 2025 | 100.0% | 100.0% | 6.7% | 7.3% |
| WasItAIGenerated, straight from AIs | 68.9% | 68.7% | 3.6% | 3.0% |
| The same, commercial humanizers | 28.0% | 27.6% | | |
| HC3, 2022, paraphrases included | 99.5% | 99.2% | 2.9% | 2.7% |

So it is a defence against this humanizer with this small model, and not
against others: commercial ones get past as often as before. The groups are
small and the numbers rough: 69% could be anywhere from 54% to 81%, and 75%
from 60% to 86%. The humanizer is only ever run against this repository's own
detectors.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/download.py   # HC3, pinned revision, into data/
python scripts/download_vectors.py   # word vectors and WordNet, for the synonyms
pytest -q
python experiment.py         # steps 1-4 take ~1 h on an M4; paraphrases cached in cache/

python scripts/download_ghostbuster.py   # ~550 MB, pinned commit, into data/
python generalize.py         # ~4 min on 4 CPU cores, no GPU
python redteam.py            # hours on a CPU: 1,400 texts attacked
```

`newer.py` takes about 50 hours on four processor cores. The "newer AIs"
workflow spreads it over free GitHub runners, and the commands are at the top
of the file. Once trained, `python newer.py check FILE` scores a text.
`redteam_newer.py` takes about 17 more, and has a workflow of its own.

## Limitations

- **The hardened detector has seen this attacker.** Test and training
  paraphrases come from the same paraphrase model. A different humanizer
  (another model, human editing, mixed rewrites) would very likely get
  through more often. This shows that adversarial training works against
  a known attack, not that it works against every attack.
- **2022 and 2023 models only**, for everything but the two newer scripts. HC3 answers
  come from early ChatGPT, and Ghostbuster's from GPT-3.5 and an early
  Claude.
- **English texts of 200–1,500 characters.** Short texts are much harder
  to classify.
- **Do not use this to accuse anyone.** Even at a 1% false-positive rate,
  1 in 100 honest writers is flagged, and the rate is higher for writing
  unlike HC3's (non-native English, formal or technical prose).
- **One run, one seed** for the HC3 results. GPU inference on MPS is not
  bit-for-bit repeatable.

## Data and models

HC3 (Hello-SimpleAI), CC BY-SA 4.0, pinned to revision `4d0ff18`.
Ghostbuster data (Verma et al., 2024), CC BY 3.0, pinned to commit
`86ebd72`.
`attacks/llm_alternatives.json` rewrites sentences from Ghostbuster and is
under the same licence.
Counter-fitted word vectors (Mrkšić et al., 2016), Apache 2.0. WordNet 3.0.
Paraphraser `humarin/chatgpt_paraphraser_on_T5_base` (OpenRAIL), scoring
model GPT-2 (MIT). All are downloaded when run, not included here.

`newer.py` downloads its training texts and tests from the sources listed in
`scripts/download_newer.py`, each pinned to one revision. Most have an open
licence (CC BY, MIT, ODC-By). The Epoch AI test and the 2026 stories come
without one, so nothing from them is included here.

## License

MIT, for the code in this repository.
