# ai-text-detector

[![tests](https://github.com/solomonriaz/ai-text-detector/actions/workflows/tests.yml/badge.svg)](https://github.com/solomonriaz/ai-text-detector/actions/workflows/tests.yml)

Detecting ChatGPT-written answers, attacking the detectors with a
paraphrasing "humanizer", then hardening one with adversarial training.
Every result is a measured before-and-after on held-out questions from
HC3.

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
  (Jaccard) with the original. The attack runs only inside
  `experiment.py`; it is not packaged as a tool.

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

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/download.py   # HC3, pinned revision, into data/
pytest -q
python experiment.py         # ~1 h on an M4; paraphrases cached in cache/
```

## Limitations

- **The hardened detector has seen this attacker.** Test and training
  paraphrases come from the same paraphrase model. A different humanizer
  (another model, human editing, mixed rewrites) would very likely get
  through more often. This shows that adversarial training works against
  a known attack, not that it works against every attack.
- **2022-era ChatGPT only.** HC3 answers come from early ChatGPT. Newer
  models, other vendors and prompts asking for a style are not covered.
- **English Q&A answers of 200–1,500 characters.** Short texts are much
  harder to classify.
- **Do not use this to accuse anyone.** Even at a 1% false-positive rate,
  1 in 100 honest writers is flagged, and the rate is higher for writing
  unlike HC3's (non-native English, formal or technical prose).
- **One run, one seed.** GPU inference on MPS is not bit-for-bit
  repeatable.

## Data and models

HC3 (Hello-SimpleAI), CC BY-SA 4.0, pinned to revision `4d0ff18`.
Paraphraser `humarin/chatgpt_paraphraser_on_T5_base` (OpenRAIL), scoring
model GPT-2 (MIT). All are downloaded when run, not included here.

## License

MIT, for the code in this repository.
