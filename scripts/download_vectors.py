"""Fetch what src/humanize.py needs to find synonyms: the counter-fitted word
vectors (Mrkšić et al., 2016, Apache 2.0), pinned to one commit, and WordNet."""

import pathlib
import urllib.request

import nltk

REV = "8cf3cf4db1074f2f80ecf728e6af68347c3b3d02"
URL = f"https://raw.githubusercontent.com/nmrksic/counter-fitting/{REV}/word_vectors/counter-fitted-vectors.txt.zip"
OUT = pathlib.Path(__file__).resolve().parent.parent / "data" / "counter-fitted-vectors.txt.zip"


def main() -> None:
    nltk.download("wordnet", raise_on_error=True)
    OUT.parent.mkdir(exist_ok=True)
    if OUT.exists():
        print(f"already have {OUT}")
        return
    # Download beside OUT and rename, so a broken download is never taken for the data.
    part = OUT.with_name(OUT.name + ".part")
    urllib.request.urlretrieve(URL, part)
    part.replace(OUT)
    print(f"saved {OUT}")


if __name__ == "__main__":
    main()
