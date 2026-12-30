# ai-text-detector

[![tests](https://github.com/solomonriaz/ai-text-detector/actions/workflows/tests.yml/badge.svg)](https://github.com/solomonriaz/ai-text-detector/actions/workflows/tests.yml)

Detecting ChatGPT-written answers, attacking the detectors with a
paraphrasing "humanizer", then hardening one with adversarial training.
Then combining both detectors, and testing them on an AI, topics and
writers they never saw. Every result is measured on held-out questions
from HC3 or held-out assignments from Ghostbuster.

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

## Limitations

- **The hardened detector has seen this attacker.** Test and training
  paraphrases come from the same paraphrase model. A different humanizer
  (another model, human editing, mixed rewrites) would very likely get
  through more often. This shows that adversarial training works against
  a known attack, not that it works against every attack.
- **2022 and 2023 models only.** HC3 answers come from early ChatGPT, and
  Ghostbuster's from GPT-3.5 and an early Claude. Newer models are not
  covered.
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

## License

MIT, for the code in this repository.
