"""Fetch HC3 (Guo et al., 2023, "How Close is ChatGPT to Human Experts?"),
CC BY-SA 4.0: questions with both human and ChatGPT answers, pinned to
one dataset revision."""

import pathlib
import urllib.request

REV = "4d0ff18143b5a7e1b1e79beb540c04549d1e59d3"
URL = f"https://huggingface.co/datasets/Hello-SimpleAI/HC3/resolve/{REV}/all.jsonl"
OUT = pathlib.Path(__file__).resolve().parent.parent / "data" / "hc3_all.jsonl"


def main() -> None:
    OUT.parent.mkdir(exist_ok=True)
    if OUT.exists():
        print(f"already have {OUT}")
        return
    print(f"downloading {URL}")
    urllib.request.urlretrieve(URL, OUT)
    print(f"saved {OUT}")


if __name__ == "__main__":
    main()
