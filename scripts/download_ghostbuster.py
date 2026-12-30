"""Fetch the parts of the Ghostbuster data (Verma et al., 2024, CC BY 3.0)
that generalize.py and redteam.py read, pinned to one commit: human, GPT-3.5
and Claude versions of the same stories, essays and news, and TOEFL essays,
each with the token probabilities its authors published for OpenAI's `ada`
model, and machine paraphrases of some of them."""

import pathlib
import subprocess

REV = "86ebd72590556a81622986fab736ab9227a948af"
URL = "https://github.com/vivek3141/ghostbuster-data"
OUT = pathlib.Path(__file__).resolve().parent.parent / "data" / "ghostbuster"
WANTED = ["/wp/", "/essay/", "/reuter/", "/other/toefl91/", "/perturb/labels.txt",
          "/perturb/para_paraph/", "/perturb/sent_paraph/", "/LICENSE", "!*-davinci.txt", "!/*/prompts/"]


def main() -> None:
    def git(*args):
        subprocess.run(["git", *args], check=True)

    if not (OUT / ".git").exists():
        git("clone", "--filter=blob:none", "--no-checkout", "--depth", "1", URL, str(OUT))
    git("-C", str(OUT), "sparse-checkout", "set", "--no-cone", *WANTED)
    git("-C", str(OUT), "fetch", "--filter=blob:none", "--depth", "1", "origin", REV)
    git("-C", str(OUT), "checkout", "--quiet", REV)
    print(f"saved {OUT}")


if __name__ == "__main__":
    main()
