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
  the hardened detector flags 2.0% of human answers instead of 1.1%.
  For a tool that accuses people, that cost matters.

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
the curvature score from Fast-DetectGPT (Bao et al., 2024). It trains the
combined detector too, but `metrics.json` is from before that step, so
there is no HC3 result for it yet.

## A stronger humanizer

The first humanizer rewrites a text once and hopes for the best.
`src/humanize.py` adds an attacker who chooses:

1. **Best of several:** rewrite the text many ways and keep the version
   that looks most human to a detector the attacker trained on other texts.
2. **Word swaps:** replace telltale words with synonyms, contractions and
   plainer phrases. A synonym must share a main sense in WordNet, be close
   in counter-fitted word vectors, and fit the sentence as well to a
   language model.

`python redteam.py` tests both on Ghostbuster's texts, with the detectors,
the attacker and the test each on separate assignments. Machine
paraphrases published with the data stand in for the T5 model. They exist
for 95 of the test texts, so these shares are rough. From
`metrics_redteam.json`, the share of AI texts caught:

| Rewrite | TF-IDF | LM statistics | Combined | Combined, hardened | Readability |
|---|---:|---:|---:|---:|---:|
| none | 82.1% | 24.2% | 93.7% | 94.7% | |
| one paraphrase (the first humanizer) | 69.5% | 16.8% | 87.4% | 92.6% | 3.9 |
| **best of 20 paraphrases** | 62.1% | 13.7% | 78.9% | 84.2% | 4.1 |
| best of 20, then word swaps | 50.5% | 10.5% | 66.3% | 76.8% | 3.0 |
| *Humans flagged (600 texts)* | 0.7% | 2.5% | 1.3% | 2.0% | |

- **Choosing is a free win for the attacker.** The best of 20 gets past the
  combined detector 21% of the time instead of 13%, and reads no worse.
- **Word swaps get further but read worse.** With them, 34% get past the
  combined detector. Readability drops by a point, and more sentences say
  something slightly different ("artificial intelligence" became
  "synthetic intelligence"). Looser limits on the swaps got past far more
  often, but the texts were too garbled to count.
- **Hardening helps, but doesn't close the gap.** Adding 600 swapped
  versions of its own AI training texts lifts the combined detector from
  66.3% to 76.8% on the strongest attack and from 78.9% to 84.2% on the
  best paraphrase. It costs 0.7 points more humans flagged. The attacker
  here did not adapt to the hardened detector.

Readability is the mean of 1 to 5 scores that an AI reader gave to 30 texts,
in random order and without being told how they were made. The LM statistics
are from GPT-1. The T5 version of this attack is step 6 of `experiment.py`,
and has no result yet.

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
python redteam.py            # hours on a CPU: 1,300 rewrites, 9,000 texts scored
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
Counter-fitted word vectors (Mrkšić et al., 2016), Apache 2.0. WordNet 3.0.
Paraphraser `humarin/chatgpt_paraphraser_on_T5_base` (OpenRAIL), scoring
model GPT-2 (MIT). All are downloaded when run, not included here.

## License

MIT, for the code in this repository.
